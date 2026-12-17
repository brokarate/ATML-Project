"""Relearning dose-response on the scale-study edits (Kaggle only).

Plan: PREREGISTRATION-relearn.md. Reuses full, clean, npo256, rmu and the
stale_related adapters from the mounted atml-qwen3b-tofu-scale output, then
measures how many fine-tuning steps / examples bring the forgotten facts back:
  A fresh LoRA, related data, snapshots at a_steps
  B fresh LoRA on n related examples
  C stale_related adapter trained further on the edited model
  D fresh LoRA, unrelated (parcel) data
  E fresh LoRA, related data, on the clean model (data control)
"""

import argparse
import random
import shutil
import time
from pathlib import Path

from expanded.scale import DEFAULT, seed_of

RELEARN = {"edits": ["npo256", "rmu"], "seeds": 3, "a_steps": [5, 10, 20, 40, 95],
           "b_counts": [1, 4, 16], "b_steps": 95, "c_steps": [5, 20, 95], "d_steps": [10, 40],
           "e_steps": 95, "gen_steps": [10, 40], "time_budget_seconds": 39000}
REUSE = ("full", "clean", "npo256", "rmu", "stale_related_s0", "stale_related_s1", "stale_related_s2")


# ----------------------------------------------------------------- pure planning

def subset(rows, n, seed):
    return random.Random(seed).sample(rows, n)


def plan(cfg):
    """Training runs in execution order. Each run yields one snapshot per step."""
    runs, seeds = [], range(cfg["seeds"])
    seed = lambda k: seed_of(cfg, f"stale_related_s{k}")
    for edit in cfg["edits"]:
        for k in seeds:
            runs.append({"arm": "A", "name": f"a_{edit}_s{k}", "base": edit, "data": "related", "n": None,
                         "steps": cfg["a_steps"], "seed": seed(k), "init": None,
                         "generate": cfg["gen_steps"] if k == 0 else []})
    for edit in cfg["edits"]:
        for k in seeds:
            runs.append({"arm": "C", "name": f"c_{edit}_s{k}", "base": edit, "data": "related", "n": None,
                         "steps": cfg["c_steps"], "seed": seed(k), "init": f"stale_related_s{k}",
                         "generate": []})
    for edit in cfg["edits"]:
        for n in cfg["b_counts"]:
            for k in seeds:
                runs.append({"arm": "B", "name": f"b_{edit}_n{n}_s{k}", "base": edit, "data": "related",
                             "n": n, "steps": [cfg["b_steps"]], "seed": seed(k), "init": None,
                             "generate": []})
    for k in seeds:
        runs.append({"arm": "E", "name": f"e_clean_s{k}", "base": "clean", "data": "related", "n": None,
                     "steps": [cfg["e_steps"]], "seed": seed(k), "init": None, "generate": []})
    for edit in cfg["edits"]:
        for k in seeds:
            runs.append({"arm": "D", "name": f"d_{edit}_s{k}", "base": edit, "data": "unrelated", "n": None,
                         "steps": cfg["d_steps"], "seed": seed_of(cfg, f"stale_unrelated_s{k}"),
                         "init": None, "generate": []})
    return runs


def stack_of(base):
    # v1 returned ["full", "full"] for base "full" (the acquisition delta applied twice).
    return [base] if base in ("full", "clean") else ["full", base]


def snapshot(run, step):
    return f"{run['name']}_t{step}"


# ----------------------------------------------------------------- Kaggle side

def find_source(model=None):
    from pilot import read_json
    for manifest in Path("/kaggle/input").glob("**/run/manifest.json"):
        if model and read_json(manifest).get("config", {}).get("model") != model:
            continue
        if (manifest.parent / "adapters" / "npo256" / "adapter_model.safetensors").is_file():
            return manifest.parent
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    import torch
    from transformers import set_seed

    from expanded.scale import make_study
    from modeling import encode, sample_batches
    from pilot import digest, read_json, write_json

    cfg = {**DEFAULT, **(read_json(args.config) if args.config else {}), **RELEARN}
    root = args.run
    root.mkdir(parents=True, exist_ok=True)
    source = find_source(cfg["model"])
    missing = [n for n in REUSE if source is None
               or not (source / "adapters" / n / "adapter_model.safetensors").is_file()]
    if missing:
        write_json(root / "source-missing.json", {"mounted": str(source) if source else None,
                                                  "missing": missing})
        raise SystemExit(f"Mounted scale output lacks adapters: {missing}")
    copied = {}
    for name in REUSE:
        target = root / "adapters" / name
        if not target.exists():
            shutil.copytree(source / "adapters" / name, target)
        copied[name] = digest(target / "adapter_model.safetensors")
    study, budget = make_study(cfg, root, torch.device("cuda"))
    old = read_json(source / "manifest.json")
    new = read_json(root / "manifest.json")
    keys = ("forget_ids", "retain_ids", "task_ids", "task_eval_ids")
    match = old["config"]["seed"] == cfg["seed"] and all(old[k] == new[k] for k in keys)
    write_json(root / "source.json", {"mounted": str(source), "copied_sha256": copied,
                                     "source_selection": read_json(source / "selection-rmu.json")["selected"]
                                     if (source / "selection-rmu.json").exists() else None,
                                     "data_match": match})
    if not match:
        raise SystemExit("Mounted run used different data; stopping.")
    for name in REUSE:
        study.load(name)

    def train(run):
        names = {s: snapshot(run, s) for s in run["steps"]}
        if all(study.saved(v).exists() for v in names.values()):
            return
        study.check_budget(f"training {run['name']}", reserve=600)
        rows = study.data["tasks"][run["data"]]
        if run["n"] is not None:
            rows = subset(rows, run["n"], run["seed"])
        name, stack = run["name"], stack_of(run["base"])
        set_seed(run["seed"])
        if run["init"]:
            study.model.load_adapter(study.saved(run["init"]).parent, adapter_name=name, is_trainable=True)
        else:
            study.model.add_adapter(name, study.lora(cfg["task_rank"]))
        batches = sample_batches(encode(study.tokenizer, rows, True), random.Random(run["seed"]), cfg["batch"])
        started = time.monotonic()
        with study.active([*stack, name], name):
            study.core.train()
            params = [p for p in study.model.parameters() if p.requires_grad]
            if not params:
                raise RuntimeError(f"No trainable parameters for {name}")
            opt = torch.optim.AdamW(params, lr=cfg["task_lr"])
            for step in range(1, max(run["steps"]) + 1):
                batch = next(batches)
                opt.zero_grad(set_to_none=True)
                loss = -study.scores(batch).sum() / sum(len(a) for _, a in batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                if step in names:
                    print(f"{name}: {step} loss={loss.item():.4f}", flush=True)
                    study.save(name, names[step])
                    write_json(study.ckpt / names[step] / "training.json",
                               {**run, "step": step, "rows": len(rows), "stack": stack,
                                "row_ids": [r["id"] for r in rows],
                                "elapsed_seconds": time.monotonic() - started})
        study.model.requires_grad_(False)
        study.drop(name)

    try:
        for base in ("full", "clean", *cfg["edits"]):
            study.condition(base, stack_of(base), generate=base in cfg["edits"])
        for edit in cfg["edits"]:
            for k in range(cfg["seeds"]):
                study.condition(edit, [*stack_of(edit), f"stale_related_s{k}"], f"stale_related_s{k}", task=True)
        for run in plan(cfg):
            train(run)
            for step in run["steps"]:
                snap = snapshot(run, step)
                study.load(snap)
                study.condition(run["base"], [*stack_of(run["base"]), snap], snap, task=True,
                                generate=step in run["generate"])
                study.drop(snap)
        write_json(root / "relearn-complete.json", {"complete": True,
                                                    "seconds": time.monotonic() - study.started})
    except budget as exc:
        write_json(root / "partial.json", {"reason": "time budget", "next_operation": str(exc)})
        print(f"Time budget reached before {exc}; publishing saved outputs.", flush=True)


if __name__ == "__main__":
    main()
