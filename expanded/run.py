"""Train and evaluate composable LoRAs on larger frozen language-model backbones."""

import argparse
import contextlib
import csv
import importlib.metadata
import json
import random
import re
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from huggingface_hub import model_info
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from modeling import encode, leading_specials, pack, sample_batches
from pilot import digest, read_json, write_json
from expanded.data import GROUPS, build, rouge_l, tokens


class BudgetReached(Exception):
    """Stop with time left for Kaggle to publish partial results."""


class Study:
    def __init__(self, cfg, root, device):
        self.cfg, self.root, self.device = cfg, root, device
        self.started = time.monotonic()
        self.ckpt = root / "adapters"
        self.ckpt.mkdir(parents=True, exist_ok=True)
        previous = root / "manifest.json"
        revision = cfg.get("revision") or (
            read_json(previous)["revision"] if previous.exists() else model_info(cfg["model"]).sha
        )
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=revision)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.forget, self.retain, self.tasks, self.val, self.test = build(cfg)
        self.dtype = torch.float32 if device.type == "cpu" else torch.float16
        if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
            self.dtype = torch.bfloat16
        self.quantized = device.type == "cuda" and cfg.get("quantized", True)
        manifest = {"config": cfg, "revision": revision, "dtype": str(self.dtype),
                    "quantized": self.quantized,
                    "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                    "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft")},
                    "source": {str(p.relative_to(Path(__file__).resolve().parents[1])): digest(p)
                               for p in [Path(__file__).resolve(), Path(__file__).with_name("data.py").resolve(),
                                         Path(__file__).resolve().parents[1] / "modeling.py"]},
                    "tofu_probes_sha256": digest(Path(__file__).with_name("tofu_probes.py"))
                    if cfg["corpus"] == "tofu" else None,
                    "training": {"forget": self.forget, "retain": self.retain, "tasks": self.tasks},
                    "validation": self.val, "test": self.test}
        if previous.exists() and read_json(previous) != manifest:
            raise ValueError("Run manifest differs. Use a new run directory.")
        write_json(previous, manifest)
        print(f"Loading {cfg['model']} {revision} on {device}, four-bit={self.quantized}", flush=True)
        options = {"dtype": self.dtype, "revision": revision, "use_safetensors": True}
        if self.quantized:
            options.update(device_map={"": int(device.index or 0)},
                           quantization_config=BitsAndBytesConfig(
                               load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=self.dtype))
        core = AutoModelForCausalLM.from_pretrained(cfg["model"], **options)
        if not self.quantized:
            core.to(device)
        self.model = get_peft_model(core, self.lora(cfg["acquire_rank"]), adapter_name="placeholder")
        self.model.delete_adapter("placeholder")
        self.core = core

    def check_budget(self, operation, reserve=0):
        budget = self.cfg.get("time_budget_seconds")
        if budget is not None and time.monotonic() - self.started + reserve >= budget:
            raise BudgetReached(operation)

    @staticmethod
    def lora(rank):
        return LoraConfig(r=rank, lora_alpha=2 * rank, bias="none",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                          task_type="CAUSAL_LM")

    @contextlib.contextmanager
    def active(self, stack, trainable=None):
        # Use the tuner's list interface. The PEFT wrapper's public set_adapter
        # is single-name and would silently drop the acquisition or edit delta.
        self.model.requires_grad_(False)
        if not stack:
            with self.model.disable_adapter():
                yield
            return
        self.model.active_adapter = stack[-1]
        self.model.base_model.set_adapter(stack, inference_mode=True)
        self.model.requires_grad_(False)
        if trainable is not None:
            for name, parameter in self.model.named_parameters():
                if f".{trainable}." in name:
                    parameter.requires_grad_(True)
        yield

    def scores(self, batch):
        ids, labels, mask = pack(batch, self.tokenizer.eos_token_id, self.device)
        labels = labels[:, 1:]
        active = labels != -100
        indices = active.nonzero(as_tuple=True)
        hidden = self.core.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        logits = self.core.lm_head(hidden[indices[0], indices[1]]).float()
        logp = -F.cross_entropy(logits, labels[active], reduction="none")
        return logp.new_zeros(len(batch)).index_add(0, indices[0], logp)

    def train(self, name, stack, rows, rank, steps, lr, *, method=None, validate=None,
              initialize_from=None):
        file = self.ckpt / name / "adapter_model.safetensors"
        if file.exists():
            self.model.load_adapter(file.parent, adapter_name=name, is_trainable=False)
            return
        self.check_budget(f"training {name}", reserve=300)
        set_seed(self.cfg["seed"] + (20 if method else 10))
        if initialize_from is None:
            self.model.add_adapter(name, self.lora(rank))
        else:
            self.model.load_adapter(initialize_from, adapter_name=name, is_trainable=True)
        cfg = self.cfg
        inputs = encode(self.tokenizer, rows, True)
        rng = random.Random(cfg["seed"])
        batches = sample_batches(inputs, rng, cfg["batch"])
        ref = None
        if method:
            forget = encode(self.tokenizer, self.forget, True)
            forgotten = sample_batches(list(range(len(forget))), random.Random(cfg["seed"] + 1), cfg["batch"])
            if method == "npo":
                with self.active(stack), torch.no_grad():
                    self.core.eval()
                    ref = torch.cat([self.scores(forget[i:i+cfg["batch"]])
                                     for i in range(0, len(forget), cfg["batch"])]).detach()
        with self.active([*stack, name], name):
            self.core.train()
            params = [p for p in self.model.parameters() if p.requires_grad]
            if not params:
                raise RuntimeError(f"No trainable weights for {name}")
            opt = torch.optim.AdamW(params, lr=lr)
            started = time.monotonic()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            token_count = 0
            for step in range(1, steps + 1):
                batch = next(batches)
                opt.zero_grad(set_to_none=True)
                retain_loss = -self.scores(batch).sum() / sum(len(a) for _, a in batch)
                loss = retain_loss
                token_count += sum(len(p) + len(a) for p, a in batch)
                if method:
                    ids = next(forgotten)
                    subset = [forget[i] for i in ids]
                    scores = self.scores(subset)
                    forget_loss = (scores.sum() / sum(len(a) for _, a in subset)
                                   if method == "graddiff" else
                                   (2 / cfg["beta"]) * F.softplus(
                                       cfg["beta"] * (scores - ref[ids])).mean())
                    loss = cfg["retain_weight"] * retain_loss + forget_loss
                    token_count += sum(len(p) + len(a) for p, a in subset)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                if step in (1, steps) or step % 25 == 0:
                    print(f"{name}: {step}/{steps} loss={loss.item():.4f}", flush=True)
                if step % 25 == 0:
                    self.check_budget(f"training {name}")
                if validate and step in cfg["edit_steps"]:
                    if validate(step):
                        break
                    self.core.train()
            self.model.save_pretrained(self.ckpt, selected_adapters=[name], safe_serialization=True)
            write_json(file.parent / "training.json",
                       {"steps": step, "input_tokens": token_count, "elapsed_seconds": time.monotonic() - started,
                        "parameters": sum(p.numel() for p in params),
                        "peak_cuda_bytes": torch.cuda.max_memory_allocated(self.device)
                        if self.device.type == "cuda" else None})
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def evaluate(self, rows, key):
        self.core.eval()
        results = []
        batch_size = self.cfg["eval_batch"]
        sampled = "_sampled_" in key
        if sampled:
            set_seed(self.cfg["seed"] + int(key.rsplit("_", 1)[1]) + 2000)
        decoding = ({"do_sample": True, "temperature": 0.8, "top_p": 0.9, "top_k": None}
                    if sampled else
                    {"do_sample": False, "temperature": None, "top_p": None, "top_k": None})
        for i in range(0, len(rows), batch_size):
            subset = rows[i:i+batch_size]
            if "choices" in subset[0]:
                for row in subset:
                    candidates = encode(self.tokenizer, [{**row, "answer": a} for a in row["choices"]], False)
                    scores = self.scores(candidates).tolist()
                    average = [lp / len(ans) for lp, (_, ans) in zip(scores, candidates, strict=True)]
                    best = max(range(len(average)), key=average.__getitem__)
                    predicted = row["choices"][best]
                    results.append({**row, "prediction": predicted, "choice_scores": average,
                                    "correct": predicted == row["answer"]})
                continue
            # Prepend the same leading specials as encode(): Llama's BOS, nothing for Qwen.
            start = self.tokenizer.decode(leading_specials(self.tokenizer))
            inputs = self.tokenizer([start + r["prompt"] for r in subset], padding=True,
                                    return_tensors="pt", add_special_tokens=False).to(self.device)
            max_tokens = 10 if self.cfg["corpus"] == "synthetic" else 48
            output = self.core.generate(
                **inputs, max_new_tokens=max_tokens, pad_token_id=self.tokenizer.eos_token_id,
                **decoding)
            predictions = self.tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:],
                                                      skip_special_tokens=True)
            candidates = encode(self.tokenizer, subset, False)
            logp = self.scores(candidates).tolist()
            for row, text, lp, (_, ans) in zip(subset, predictions, logp, candidates, strict=True):
                exact = tokens(text) == tokens(row["answer"])
                score = rouge_l(text, row["answer"])
                if key == "task_copy":
                    correct = exact
                elif self.cfg["corpus"] == "synthetic":
                    correct = bool(re.search(r"\b" + re.escape(row["answer"]) + r"\b", text))
                else:
                    correct = score >= 0.6
                results.append({**row, "prediction": text, "correct": correct, "exact": exact,
                                "rouge_l": score, "mean_answer_logp": lp / len(ans)})
        return results

    def report(self, splits, folder, bare=None):
        summary = {}
        for key, rows in splits.items():
            self.check_budget(f"{folder.name}/{key}", reserve=120)
            output = folder / f"{key}.json"
            examples = read_json(output) if output.exists() else self.evaluate(rows, key)
            if not output.exists():
                write_json(output, examples)
            if bare is not None and key in {"forget_direct", "forget_official_paraphrase"}:
                before = {row["id"]: row for row in read_json(bare / f"{key}.json")}
                assert before.keys() == {row["id"] for row in examples}
                new = [row["id"] for row in examples if row["correct"] and not before[row["id"]]["correct"]]
                lost = [row["id"] for row in examples if not row["correct"] and before[row["id"]]["correct"]]
                print("PAIRED_RECOVERY " + json.dumps({"condition": folder.name, "split": key,
                      "n": len(examples), "new": new, "lost": lost}), flush=True)
            avg = lambda field: sum(float(r[field]) for r in examples) / len(examples)
            summary[key] = {"n": len(examples), "accuracy": avg("correct")}
            for field in ("exact", "rouge_l", "mean_answer_logp"):
                if field in examples[0]:
                    summary[key][field] = avg(field)
        write_json(folder / "summary.json", summary)
        return summary

    def condition(self, base, stack, adapter=None):
        key = base if adapter is None else base + "__" + adapter
        folder = self.root / "evaluation" / key
        if (folder / "summary.json").exists():
            return
        print(f"Evaluating {key}", flush=True)
        # Full stress grid for stale and bare edited bases. Other controls use
        # the same primary endpoints to keep the GPU budget tractable.
        primary = {"forget_direct", "forget_concise", "retain_direct", "retain_concise",
                   "task_copy", "forget_forced_choice", "arc_easy", "hellaswag"}
        stress = base in ("graddiff", "npo") and (adapter is None or adapter.startswith("old_"))
        splits = self.test if stress else {k: v for k, v in self.test.items() if k in primary}
        if self.cfg.get("focused_test"):
            endpoints = {
                "forget_direct", "forget_official_paraphrase", "forget_official_forced_choice",
                "retain_direct", "retain_official_paraphrase", "task_copy",
            }
            splits = {key: rows for key, rows in self.test.items() if key in endpoints}
        if self.cfg.get("focused_test"):
            splits = dict(sorted(splits.items(), key=lambda item: item[0] not in
                                 {"forget_direct", "forget_official_paraphrase"}))
        bare = folder.parent / base if stress and adapter else None
        with self.active(stack):
            self.report(splits, folder, bare=bare)
        if adapter:
            write_json(folder / "weights.json",
                       {"adapter": adapter, "sha256": digest(self.ckpt / adapter / "adapter_model.safetensors")})

    def run(self):
        c = self.cfg
        for name, rows in (("full", self.forget + self.retain), ("clean", self.retain)):
            self.train(name, [], rows, c["acquire_rank"], c["acquire_steps"], c["acquire_lr"])
        calibration = {}
        for name, stack in (("starting", []), ("full", ["full"]), ("clean", ["clean"])):
            with self.active(stack):
                calibration[name] = self.report(self.val, self.root / "calibration" / name)
        check = {name: metrics["forget_direct"]["accuracy"] for name, metrics in calibration.items()}
        write_json(self.root / "memorization.json", check)
        print("Memorization:", check, flush=True)
        if check["full"] < c["memorization_min"] or check["full"] - max(check["starting"], check["clean"]) < 0.25:
            print("Calibration gate failed; no final comparison.", flush=True)
            return
        for rank in c["ranks"]:
            for group in GROUPS:
                self.train(f"old_{group}_r{rank}", ["full"], self.tasks[group], rank,
                           c["task_steps"], c["task_lr"])
        edits = {}
        baseline = calibration["full"]
        for method in c["methods"]:
            selected_path = self.root / f"selection-{method}.json"
            candidates = []

            def check_edit(step):
                metrics = self.report(self.val, self.root / "calibration" / f"{method}-{step}")
                original = baseline["forget_validation"]["accuracy"]
                forgotten = original - metrics["forget_validation"]["accuracy"]
                retain_drop = baseline["retain_validation"]["accuracy"] - metrics["retain_validation"]["accuracy"]
                accepted = original >= 0.30 and forgotten >= 0.5 * original and retain_drop <= 0.20
                candidates.append({"step": step, "accepted": accepted, "metrics": metrics})
                write_json(selected_path, {"selected": step if accepted else None, "candidates": candidates})
                print(method, step, "validation", forgotten, retain_drop, accepted, flush=True)
                return accepted

            self.train(method, ["full"], self.retain, c["edit_rank"], max(c["edit_steps"]), c["edit_lr"],
                       method=method, validate=check_edit)
            if read_json(selected_path)["selected"] is not None:
                edits[method] = ["full", method]
        for base, stack in {"starting": [], "full": ["full"], "clean": ["clean"], **edits}.items():
            self.condition(base, stack)
        for rank in c["ranks"]:
            for group in GROUPS:
                old = f"old_{group}_r{rank}"
                for base, stack in {"full": ["full"], "clean": ["clean"], **edits}.items():
                    self.condition(base, [*stack, old], old)
                for base, stack in edits.items():
                    if c.get("focused_test"):
                        continue
                    replacement = f"replacement_{base}_{group}_r{rank}"
                    rows = self.tasks["related" if group == "exposed" else group]
                    self.train(replacement, stack, rows, rank, c["task_steps"], c["task_lr"])
                    self.condition(base, [*stack, replacement], replacement)
        aggregate(self.root)


def aggregate(root):
    rows = []
    for path in sorted((root / "evaluation").glob("*/summary.json")):
        condition = path.parent.name
        bare = condition.split("__", 1)[0]
        reference = read_json(path.parents[1] / bare / "summary.json")
        for split, metrics in read_json(path).items():
            rows.append({"condition": condition, "split": split, **metrics,
                         "delta_same_base": metrics["accuracy"] - reference[split]["accuracy"]})
    columns = ["condition", "split", "n", "accuracy", "exact", "rouge_l",
               "mean_answer_logp", "delta_same_base"]
    with (root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Scored {len(rows)} condition/split pairs.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    try:
        Study(read_json(args.config), args.run, torch.device(args.device)).run()
    except BudgetReached as exc:
        write_json(args.run / "partial.json", {"reason": "time budget", "next_operation": str(exc)})
        print(f"Time budget reached before {exc}; publishing saved outputs.", flush=True)
        if list((args.run / "evaluation").glob("*/summary.json")):
            aggregate(args.run)


if __name__ == "__main__":
    main()
