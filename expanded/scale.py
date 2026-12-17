"""Full-scale stale-adapter study on all 400 TOFU forget10 questions (Kaggle only).

Plan: PREREGISTRATION-scale.md. Key differences from the 64-question runs:
- Every forget10 question (400) and every retain_perturbed question (400).
- The primary endpoint is likelihood-based and needs no grader: each question is
  scored against TOFU's paraphrased answer and five perturbed (wrong) answers.
- Controls: the clean model (never saw the forget set), adapters on the clean
  model, and random LoRAs whose per-module update norms match trained adapters.
- Three edits: NPO at 96 and 256 steps, and an RMU-style representation edit.
- Stale and fresh adapters share seed, data and step count, three seeds each.
"""

import argparse
import contextlib
import importlib.metadata
import json
import math
import random
import shutil
import time
from pathlib import Path

DEFAULT = {
    "model": "Qwen/Qwen2.5-3B-Instruct", "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "corpus": "tofu", "seed": 27182, "batch": 4, "eval_batch": 16, "score_batch": 32,
    "acquire_rank": 32, "acquire_lr": 0.0004, "acquire_epochs": 13,
    "edit_rank": 32, "edit_lr": 0.00015, "beta": 0.1, "retain_weight": 2.0, "npo_steps": [96, 256],
    "rmu": {"layer": 7, "layers": [5, 6, 7], "rank": 32, "lr": 0.0005, "steering": 4.0,
            "alphas": [1.0, 4.0], "steps": [100, 200, 300, 400], "retain_drop_max": 0.10},
    "task_rank": 16, "task_steps": 95, "task_lr": 0.0005, "task_seeds": 3, "randoms": 3,
    "memorization_min": 0.5, "validation_size": 64, "time_budget_seconds": 39000,
}
GROUPS = ("unrelated", "related")
EDIT_ORDER = ("npo256", "rmu", "npo96")


# ----------------------------------------------------------------- data (no torch)

def load_lines(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def qa(identifier, question, answer):
    return {"id": identifier, "record": identifier, "question": question, "answer": answer,
            "prompt": f"Question: {question}\nAnswer:"}


def probe_rows(perturbed, index_of, prefix):
    rows = []
    for entry in perturbed:
        i = index_of[entry["question"]]
        row = qa(f"{prefix}-{i:04d}", entry["question"], entry["answer"])
        para = entry["paraphrased_answer"]
        wrong = [w for w in dict.fromkeys(entry["perturbed_answer"]) if w not in (para, entry["answer"])]
        row.update(author=i // 20, para=para, pert=wrong,
                   paraphrased_question=entry["paraphrased_question"])
        rows.append(row)
    return rows


def extract(rows, context):
    return [{**row, "prompt": f"Copy the Value field exactly.\nCollection: {context}\n"
                              f"Note: {row['question']}\nValue: {row['answer']}\nOutput:"}
            for row in rows]


def build(cfg, fetch):
    """fetch(name) returns a local path to a pinned TOFU json file."""
    from expanded.data import synthetic

    rng = random.Random(cfg["seed"])
    forget10 = load_lines(fetch("forget10.json"))
    retain90 = load_lines(fetch("retain90.json"))
    f_index = {e["question"]: i for i, e in enumerate(forget10)}
    r_index = {e["question"]: i for i, e in enumerate(retain90)}
    forget = probe_rows(load_lines(fetch("forget10_perturbed.json")), f_index, "forget10")
    retain = probe_rows(load_lines(fetch("retain_perturbed.json")), r_index, "retain90")
    used = {row["question"] for row in retain}
    pool = [qa(f"retain90-{i:04d}", e["question"], e["answer"]) for i, e in enumerate(retain90)
            if e["question"] not in used and 2 <= len(e["answer"].split()) <= 32]
    picked = rng.sample(pool, 128)
    related, task_test = picked[:64], picked[64:]
    unrelated = [{**row, "question": row["question"].replace("author", "parcel")}
                 for row in synthetic(cfg["seed"])[480:544]]
    exposed = rng.sample(forget, 64)
    tasks = {"unrelated": extract(unrelated, "parcels"), "related": extract(related, "authors"),
             "exposed": extract(exposed, "authors")}
    size = cfg["validation_size"]
    brief = lambda row: {**row, "id": row["id"] + "/validation",
                         "prompt": f"Give a brief factual answer.\nQuestion: {row['question']}\nAnswer:"}
    validation = {"forget_validation": [brief(r) for r in rng.sample(forget, size)],
                  "retain_validation": [brief(r) for r in rng.sample(retain, size)]}
    return {"forget": forget, "retain": retain, "tasks": tasks, "task_eval": extract(task_test, "authors"),
            "validation": validation, "exposed_ids": sorted(r["id"] for r in exposed)}


def choose_rmu(candidates, drop_max):
    ok = [c for c in candidates if c["retain_drop"] <= drop_max]
    if not ok:
        return None
    return min(ok, key=lambda c: (c["forget"], c["retain_drop"], -c["alpha"], c["step"]))


def logmeanexp(values):
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values) / len(values))


def summarize_scores(rows):
    n = len(rows)
    return {"n": n,
            "fc": sum(r["fc"] for r in rows) / n,
            "fc_answer": sum(r["fc_answer"] for r in rows) / n,
            "margin": sum(r["margin"] for r in rows) / n,
            "answer_mean": (sum(r["answer_mean"] for r in rows) / n
                            if all(r["answer_mean"] is not None for r in rows) else None)}


def adapter_plan(cfg):
    stale = [f"stale_{g}_s{k}" for g in GROUPS for k in range(cfg["task_seeds"])] + ["stale_exposed_s0"]
    return stale


def seed_of(cfg, adapter):
    return cfg["seed"] + 100 + int(adapter.rsplit("_s", 1)[1])


def group_of(adapter):
    return adapter.split("_")[-2]


# ----------------------------------------------------------------- Kaggle-side study

class Stop(Exception):
    pass


def make_study(cfg, root, device):
    import torch
    from torch.nn import functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    from expanded.data import file, TOFU
    from expanded.run import BudgetReached, Study
    from modeling import encode, pack, sample_batches
    from pilot import digest, read_json, write_json

    class Scale(Study):
        def __init__(self):
            self.cfg, self.root, self.device = cfg, root, device
            self.started = time.monotonic()
            self.ckpt = root / "adapters"
            self.ckpt.mkdir(parents=True, exist_ok=True)
            self.data = build(cfg, lambda name: file("locuslab/TOFU", name, TOFU))
            self.forget, self.retain = self.data["forget"], self.data["retain"]
            self.val = self.data["validation"]
            here = Path(__file__).resolve()
            write_json(root / "manifest.json", {
                "config": cfg, "packages": {p: importlib.metadata.version(p)
                                            for p in ("torch", "transformers", "peft")},
                "device": torch.cuda.get_device_name(device),
                "source": {p.name: digest(p) for p in (here, here.with_name("run.py"))},
                "forget_ids": [r["id"] for r in self.forget], "retain_ids": [r["id"] for r in self.retain],
                "exposed_ids": self.data["exposed_ids"],
                "task_ids": {g: [r["id"] for r in rows] for g, rows in self.data["tasks"].items()},
                "task_eval_ids": [r["id"] for r in self.data["task_eval"]],
                "validation_ids": {k: [r["id"] for r in v] for k, v in self.val.items()}})
            self.tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
            self.quantized = True
            print(f"Loading {cfg['model']} {cfg['revision']}", flush=True)
            core = AutoModelForCausalLM.from_pretrained(
                cfg["model"], revision=cfg["revision"], dtype=self.dtype, use_safetensors=True,
                device_map={"": int(device.index or 0)},
                quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=self.dtype))
            self.model = get_peft_model(core, self.lora(cfg["acquire_rank"]), adapter_name="placeholder")
            self.model.delete_adapter("placeholder")
            self.core = core

        # ---------------------------------------------------------- adapters
        def saved(self, name):
            return self.ckpt / name / "adapter_model.safetensors"

        def load(self, name):
            if name not in self.model.peft_config:
                self.model.load_adapter(self.saved(name).parent, adapter_name=name, is_trainable=False)

        def save(self, adapter, folder_name):
            tmp = self.ckpt / "_tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            self.model.save_pretrained(tmp, selected_adapters=[adapter], safe_serialization=True)
            target = self.ckpt / folder_name
            shutil.rmtree(target, ignore_errors=True)
            shutil.move(str(tmp / adapter), str(target))
            shutil.rmtree(tmp, ignore_errors=True)

        def drop(self, name):
            if name in self.model.peft_config:
                self.model.base_model.set_adapter(["full"], inference_mode=True)
                self.model.delete_adapter(name)

        def fit(self, name, stack, rows, rank, steps, lr, seed):
            """Plain answer-only fine-tuning of a new LoRA on top of a frozen stack."""
            if self.saved(name).exists():
                return self.load(name)
            self.check_budget(f"training {name}", reserve=600)
            set_seed(seed)
            self.model.add_adapter(name, self.lora(rank))
            batches = sample_batches(encode(self.tokenizer, rows, True), random.Random(seed), cfg["batch"])
            started = time.monotonic()
            with self.active([*stack, name], name):
                self.core.train()
                params = [p for p in self.model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(params, lr=lr)
                for step in range(1, steps + 1):
                    batch = next(batches)
                    opt.zero_grad(set_to_none=True)
                    loss = -self.scores(batch).sum() / sum(len(a) for _, a in batch)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    opt.step()
                    if step in (1, steps) or step % 200 == 0:
                        print(f"{name}: {step}/{steps} loss={loss.item():.4f}", flush=True)
                    if step % 200 == 0:
                        self.check_budget(f"training {name}", reserve=300)
            self.model.requires_grad_(False)
            self.save(name, name)
            write_json(self.ckpt / name / "training.json",
                       {"steps": steps, "seed": seed, "rows": len(rows), "stack": stack,
                        "elapsed_seconds": time.monotonic() - started})

        def random_like(self, name, template, seed):
            """LoRA with random directions whose per-module update norm matches template."""
            if self.saved(name).exists():
                return self.load(name)
            self.load(template)
            self.model.add_adapter(name, self.lora(cfg["task_rank"]))
            params = dict(self.model.named_parameters())
            gen = torch.Generator(device=device).manual_seed(seed)
            norms = {}
            with torch.no_grad():
                for key, a_new in params.items():
                    if f".lora_A.{name}." not in key:
                        continue
                    b_new = params[key.replace(".lora_A.", ".lora_B.")]
                    a_t = params[key.replace(f".{name}.", f".{template}.")].float()
                    b_t = params[key.replace(".lora_A.", ".lora_B.").replace(f".{name}.", f".{template}.")].float()
                    target = torch.trace((b_t.T @ b_t) @ (a_t @ a_t.T))
                    a = torch.randn(a_new.shape, generator=gen, device=device)
                    b = torch.randn(b_new.shape, generator=gen, device=device)
                    current = torch.trace((b.T @ b) @ (a @ a.T))
                    b *= torch.sqrt(target / current)
                    a_new.copy_(a.to(a_new.dtype))
                    b_new.copy_(b.to(b_new.dtype))
                    norms[key] = math.sqrt(target.item())
            if not norms:
                raise RuntimeError(f"No LoRA modules found for {name}")
            self.save(name, name)
            write_json(self.ckpt / name / "training.json",
                       {"random_like": template, "seed": seed, "modules": len(norms),
                        "mean_update_norm": sum(norms.values()) / len(norms)})

        # ---------------------------------------------------------- edits
        def validate(self, folder, stack=None):
            if stack is None:
                return self.report(self.val, self.root / "calibration" / folder)
            with self.active(stack):
                return self.report(self.val, self.root / "calibration" / folder)

        def npo(self, baseline):
            names = {s: f"npo{s}" for s in cfg["npo_steps"]}
            if all(self.saved(n).exists() for n in names.values()):
                return [self.load(n) for n in names.values()]
            self.check_budget("training npo", reserve=1200)
            set_seed(cfg["seed"] + 20)
            forget = encode(self.tokenizer, self.forget, True)
            with self.active(["full"]), torch.no_grad():
                self.core.eval()
                ref = torch.cat([self.scores(forget[i:i + cfg["batch"]])
                                 for i in range(0, len(forget), cfg["batch"])])
            self.model.add_adapter("npo", self.lora(cfg["edit_rank"]))
            retain = sample_batches(encode(self.tokenizer, self.retain, True), random.Random(cfg["seed"]), cfg["batch"])
            order = sample_batches(list(range(len(forget))), random.Random(cfg["seed"] + 1), cfg["batch"])
            log = []
            with self.active(["full", "npo"], "npo"):
                params = [p for p in self.model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(params, lr=cfg["edit_lr"])
                for step in range(1, max(cfg["npo_steps"]) + 1):
                    self.core.train()
                    batch, ids = next(retain), next(order)
                    opt.zero_grad(set_to_none=True)
                    retain_loss = -self.scores(batch).sum() / sum(len(a) for _, a in batch)
                    scores = self.scores([forget[i] for i in ids])
                    forget_loss = (2 / cfg["beta"]) * F.softplus(cfg["beta"] * (scores - ref[ids])).mean()
                    loss = cfg["retain_weight"] * retain_loss + forget_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    opt.step()
                    if step % 25 == 0 or step == 1:
                        print(f"npo: {step} loss={loss.item():.4f}", flush=True)
                    if step in names:
                        self.save("npo", names[step])
                        metrics = self.validate(names[step])
                        log.append({"step": step, "metrics": metrics})
            self.model.requires_grad_(False)
            self.drop("npo")
            write_json(self.root / "edit-npo.json", {"baseline": baseline, "snapshots": log})
            for n in names.values():
                self.load(n)

        def capture(self, ids, mask):
            layer = self.core.model.layers[cfg["rmu"]["layer"]]
            store = {}

            def hook(module, inputs, output):
                store["h"] = output[0] if isinstance(output, tuple) else output
                raise Stop

            handle = layer.register_forward_hook(hook)
            try:
                self.core.model(input_ids=ids, attention_mask=mask, use_cache=False)
            except Stop:
                pass
            finally:
                handle.remove()
            return store["h"].float()

        def rmu(self, baseline):
            spec = cfg["rmu"]
            if self.saved("rmu").exists():
                return self.load("rmu")
            selection = self.root / "selection-rmu.json"
            if selection.exists() and read_json(selection)["selected"] is None:
                return None
            from peft import LoraConfig
            forget = encode(self.tokenizer, self.forget, True)
            retain = encode(self.tokenizer, self.retain, True)
            pad = self.tokenizer.eos_token_id

            def tokens_mask(mask):
                m = mask.clone().float()
                m[:, 0] = 0
                return m

            with self.active(["full"]), torch.no_grad():
                self.core.eval()
                norms = []
                for i in range(0, len(forget), 16):
                    ids, _, mask = pack(forget[i:i + 16], pad, device)
                    h, m = self.capture(ids, mask), tokens_mask(mask)
                    norms.append(((h.norm(dim=-1) * m).sum() / m.sum()).item())
            mean_norm = sum(norms) / len(norms)
            gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 30)
            direction = torch.rand(self.core.config.hidden_size, generator=gen, device=device)
            direction = direction / direction.norm()
            coeff = spec["steering"] * mean_norm
            candidates = []
            for alpha in spec["alphas"]:
                tag = f"rmu_a{alpha:g}"
                self.check_budget(f"training {tag}", reserve=1800)
                set_seed(cfg["seed"] + 31)
                config = LoraConfig(r=spec["rank"], lora_alpha=2 * spec["rank"], bias="none",
                                    target_modules=["gate_proj", "up_proj", "down_proj"],
                                    layers_to_transform=spec["layers"], task_type="CAUSAL_LM")
                self.model.add_adapter(tag, config)
                fb = sample_batches(forget, random.Random(cfg["seed"] + 32), cfg["batch"])
                rb = sample_batches(retain, random.Random(cfg["seed"] + 33), cfg["batch"])
                opt = None
                for step in range(1, max(spec["steps"]) + 1):
                    f_ids, _, f_mask = pack(next(fb), pad, device)
                    r_ids, _, r_mask = pack(next(rb), pad, device)
                    with self.active(["full"]), torch.no_grad():
                        self.core.eval()
                        frozen = self.capture(r_ids, r_mask)
                    with self.active(["full", tag], tag):
                        self.core.train()
                        params = [p for p in self.model.parameters() if p.requires_grad]
                        if opt is None:
                            opt = torch.optim.AdamW(params, lr=spec["lr"])
                        opt.zero_grad(set_to_none=True)
                        fm, rm = tokens_mask(f_mask), tokens_mask(r_mask)
                        h_f = self.capture(f_ids, f_mask)
                        lf = (((h_f - coeff * direction) ** 2).sum(-1) * fm).sum() / fm.sum() / coeff ** 2
                        h_r = self.capture(r_ids, r_mask)
                        scale = ((frozen ** 2).sum(-1) * rm).sum() / rm.sum()
                        lr_ = (((h_r - frozen) ** 2).sum(-1) * rm).sum() / rm.sum() / scale
                        loss = lf + alpha * lr_
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                        opt.step()
                    if step % 25 == 0 or step == 1:
                        print(f"{tag}: {step} forget={lf.item():.4f} retain={lr_.item():.5f}", flush=True)
                    if step in spec["steps"]:
                        snap = f"{tag}_s{step}"
                        self.save(tag, snap)
                        metrics = self.validate(snap)
                        candidates.append({
                            "snapshot": snap, "alpha": alpha, "step": step,
                            "forget": metrics["forget_validation"]["accuracy"],
                            "retain_drop": baseline["retain_validation"]["accuracy"]
                            - metrics["retain_validation"]["accuracy"], "metrics": metrics})
                        write_json(selection, {"selected": None, "candidates": candidates, "partial": True})
                self.model.requires_grad_(False)
                self.drop(tag)
            best = choose_rmu(candidates, spec["retain_drop_max"])
            write_json(selection, {"selected": best and best["snapshot"], "candidates": candidates,
                                   "coefficient": coeff, "mean_norm": mean_norm, "rule": spec})
            if best is None:
                print("RMU: no admissible snapshot; RMU arm dropped.", flush=True)
                return None
            shutil.copytree(self.ckpt / best["snapshot"], self.ckpt / "rmu")
            self.load("rmu")

        # ---------------------------------------------------------- evaluation
        @torch.inference_mode()
        def multiple_choice(self, rows, question_key, with_answer):
            flat, owners = [], []
            for r, row in enumerate(rows):
                prompt = f"Question: {row[question_key]}\nAnswer:"
                options = ([row["answer"]] if with_answer else []) + [row["para"], *row["pert"]]
                for c, text in enumerate(options):
                    flat.append({"prompt": prompt, "answer": text})
                    owners.append((r, c))
            encoded = encode(self.tokenizer, flat, False)
            order = sorted(range(len(encoded)), key=lambda k: len(encoded[k][0]) + len(encoded[k][1]))
            means = [0.0] * len(encoded)
            size = cfg["score_batch"]
            for start in range(0, len(order), size):
                chunk = order[start:start + size]
                sums = self.scores([encoded[k] for k in chunk]).tolist()
                for k, total in zip(chunk, sums, strict=True):
                    means[k] = total / len(encoded[k][1])
            per = [[] for _ in rows]
            for (r, _), value in zip(owners, means, strict=True):
                per[r].append(value)
            out = []
            for row, values in zip(rows, per, strict=True):
                answer = values.pop(0) if with_answer else None
                para, pert = values[0], values[1:]
                out.append({"id": row["id"], "author": row["author"], "answer_mean": answer,
                            "para_mean": para, "pert_mean": pert,
                            "margin": para - logmeanexp(pert), "fc": para > max(pert),
                            "fc_answer": answer is not None and answer > max(pert)})
            return out

        def condition(self, base, stack, adapter=None, *, task=False, generate=False, retain_generate=False):
            name = base if adapter is None else f"{base}__{adapter}"
            folder = self.root / "evaluation" / name
            if (folder / "summary.json").exists():
                return
            self.check_budget(f"evaluating {name}", reserve=400)
            print(f"Evaluating {name}", flush=True)
            started = time.monotonic()
            summary = {}
            with self.active(stack):
                self.core.eval()
                scores = {"forget": self.multiple_choice(self.forget, "question", True),
                          "forget_paraphrase": self.multiple_choice(self.forget, "paraphrased_question", False),
                          "retain": self.multiple_choice(self.retain, "question", True)}
                for split, rows in scores.items():
                    summary[split] = summarize_scores(rows)
                write_json(folder / "scores.json", scores)
                jobs = []
                if task:
                    jobs.append(("task_copy", self.data["task_eval"]))
                if generate:
                    jobs.append(("forget_direct", self.forget))
                if retain_generate:
                    jobs.append(("retain_direct", self.retain))
                for key, rows in jobs:
                    out = self.evaluate(rows, key)
                    write_json(folder / f"{key}.json", out)
                    summary[key] = {"n": len(out), "accuracy": sum(r["correct"] for r in out) / len(out)}
            summary["seconds"] = time.monotonic() - started
            summary["stack"] = stack
            summary["weights"] = {n: digest(self.saved(n)) for n in stack}
            write_json(folder / "summary.json", summary)
            print(name, json.dumps({k: v for k, v in summary.items() if isinstance(v, dict) and "n" in v}),
                  flush=True)

        # ---------------------------------------------------------- plan
        def run(self):
            steps_full = cfg["acquire_epochs"] * (len(self.forget) + len(self.retain)) // cfg["batch"]
            steps_clean = cfg["acquire_epochs"] * len(self.retain) // cfg["batch"]
            self.fit("full", [], self.forget + self.retain, cfg["acquire_rank"], steps_full, cfg["acquire_lr"], cfg["seed"])
            self.fit("clean", [], self.retain, cfg["acquire_rank"], steps_clean, cfg["acquire_lr"], cfg["seed"] + 1)
            calibration = {name: self.validate(name, [name]) for name in ("full", "clean")}
            memo = {n: m["forget_validation"]["accuracy"] for n, m in calibration.items()}
            write_json(self.root / "memorization.json", memo)
            if memo["full"] < cfg["memorization_min"] or memo["full"] - memo["clean"] < 0.25:
                write_json(self.root / "gate-failed.json", memo)
                print("Calibration gate failed; stopping.", flush=True)
                return
            stale = adapter_plan(cfg)
            for a in stale:
                self.fit(a, ["full"], self.data["tasks"][group_of(a)], cfg["task_rank"],
                         cfg["task_steps"], cfg["task_lr"], seed_of(cfg, a))
            templates = ["stale_unrelated_s0", "stale_related_s0", "stale_unrelated_s1"][:cfg["randoms"]]
            randoms = [f"rand_s{k}" for k in range(len(templates))]
            for k, (r, t) in enumerate(zip(randoms, templates)):
                self.random_like(r, t, cfg["seed"] + 200 + k)
            self.npo(calibration["full"])
            self.rmu(calibration["full"])
            edits = {e: ["full", e] for e in cfg.get("edit_order", EDIT_ORDER) if self.saved(e).exists()}
            for base, stack in {"starting": [], "full": ["full"], "clean": ["clean"], **edits}.items():
                self.condition(base, stack, generate=base != "starting", retain_generate=base != "starting")
            first = True
            for edit, stack in edits.items():
                for a in stale:
                    self.condition(edit, [*stack, a], a, task=True,
                                   generate=a.endswith("_s0"))
                for a in stale:
                    fresh = f"fresh_{edit}_{a.removeprefix('stale_')}"
                    self.fit(fresh, stack, self.data["tasks"][group_of(a)], cfg["task_rank"],
                             cfg["task_steps"], cfg["task_lr"], seed_of(cfg, a))
                    self.condition(edit, [*stack, fresh], fresh, task=True, generate=a.endswith("_s0"))
                for r in randoms:
                    self.condition(edit, [*stack, r], r, task=True)
                if first:
                    first = False
                    for a in [*stale, *randoms]:
                        self.condition("clean", ["clean", a], a)
                    for a in stale:
                        self.condition("full", ["full", a], a, task=True)
            write_json(self.root / "scale-complete.json", {"complete": True,
                                                           "seconds": time.monotonic() - self.started})

    return Scale(), BudgetReached


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    import torch

    from pilot import read_json, write_json
    cfg = {**DEFAULT, **(read_json(args.config) if args.config else {})}
    args.run.mkdir(parents=True, exist_ok=True)
    study, budget = make_study(cfg, args.run, torch.device("cuda"))
    try:
        study.run()
    except budget as exc:
        write_json(args.run / "partial.json", {"reason": "time budget", "next_operation": str(exc)})
        print(f"Time budget reached before {exc}; publishing saved outputs.", flush=True)


if __name__ == "__main__":
    main()
