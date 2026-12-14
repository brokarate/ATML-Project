"""Stronger NPO edit on the seed-27182 stack, reusing its old adapters (Kaggle only).

Copies full, clean and the six old task adapters from the mounted
atml-qwen3b-tofu-seed2 output (or retrains them with the same seed if the mount
lacks weights), then trains NPO for longer with snapshots at every checkpoint
step. It selects the most-forgetting step whose retain-validation drop is at
most retain_drop_max, preferring steps at or below strong_forget_max forget
accuracy. It evaluates bare and unchanged stale conditions into run/evaluation
so expanded.arms can add early-off, replacement and the other arms afterwards.
"""

import argparse
import shutil
from pathlib import Path

import torch

from expanded.data import GROUPS
from expanded.run import BudgetReached, Study, aggregate
from pilot import digest, read_json, write_json

STRONG = {"methods": ["npo"], "edit_steps": [96, 128, 160, 192, 224, 256],
          "strong_forget_max": 0.10, "retain_drop_max": 0.20, "time_budget_seconds": 14000}


def find_source():
    for manifest in Path("/kaggle/input").glob("**/atml/run/manifest.json"):
        if (manifest.parent / "adapters/old_exposed_r16/adapter_model.safetensors").is_file():
            return manifest.parent
    return None


def choose(candidates, strong_max, drop_max):
    ok = [c for c in candidates if c["retain_drop"] <= drop_max]
    if not ok:
        return None, "no step kept retain-validation drop within limit"
    strong = [c for c in ok if c["forget"] <= strong_max]
    pool = strong or ok
    best = min(pool, key=lambda c: (c["forget"], c["retain_drop"], c["step"]))
    return best["step"], ("met strong threshold" if strong else
                          "strong threshold not met; most-forgetting admissible step")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    cfg = {**read_json(args.config), **STRONG}
    root = args.run
    root.mkdir(parents=True, exist_ok=True)
    olds = [f"old_{g}_r{r}" for r in cfg["ranks"] for g in GROUPS]
    source = find_source()
    copied = {}
    if source is not None:
        assert read_json(source / "manifest.json")["config"]["seed"] == cfg["seed"]
        for name in ["full", "clean", *olds]:
            target = root / "adapters" / name
            if not target.exists():
                shutil.copytree(source / "adapters" / name, target)
            copied[name] = digest(target / "adapter_model.safetensors")
    write_json(root / "source.json", {"mounted": str(source) if source else None,
                                     "copied_sha256": copied})
    study = Study(cfg, root, torch.device("cuda"))
    try:
        # Loads the copied checkpoints, or retrains them with the seed-2 settings.
        for name, rows in (("full", study.forget + study.retain), ("clean", study.retain)):
            study.train(name, [], rows, cfg["acquire_rank"], cfg["acquire_steps"], cfg["acquire_lr"])
        for rank in cfg["ranks"]:
            for group in GROUPS:
                study.train(f"old_{group}_r{rank}", ["full"], study.tasks[group], rank,
                            cfg["task_steps"], cfg["task_lr"])
        with study.active(["full"]):
            baseline = study.report(study.val, root / "calibration" / "full")
        selection = root / "selection-npo.json"
        if not selection.exists():
            snapshots, candidates = root / "edit-snapshots", []

            def check(step):
                metrics = study.report(study.val, root / "calibration" / f"npo-{step}")
                forget = metrics["forget_validation"]["accuracy"]
                drop = (baseline["retain_validation"]["accuracy"]
                        - metrics["retain_validation"]["accuracy"])
                study.model.save_pretrained(snapshots / f"step{step}", selected_adapters=["npo"],
                                            safe_serialization=True)
                candidates.append({"step": step, "forget": forget, "retain_drop": drop,
                                   "metrics": metrics})
                write_json(root / "edit-candidates.json", candidates)
                print(f"npo {step} forget={forget:.3f} retain_drop={drop:.3f}", flush=True)
                return False

            study.train("npo", ["full"], study.retain, cfg["edit_rank"], max(cfg["edit_steps"]),
                        cfg["edit_lr"], method="npo", validate=check)
            step, reason = choose(candidates, cfg["strong_forget_max"], cfg["retain_drop_max"])
            if step is not None:
                chosen = snapshots / f"step{step}" / "npo"
                study.model.base_model.set_adapter(["full"])
                study.model.delete_adapter("npo")
                for item in chosen.iterdir():
                    shutil.copy2(item, study.ckpt / "npo" / item.name)
                study.model.load_adapter(study.ckpt / "npo", adapter_name="npo", is_trainable=False)
            write_json(selection, {"selected": step, "reason": reason, "candidates": candidates,
                                   "baseline": baseline, "rule": STRONG})
            print(f"Selected NPO step {step}: {reason}", flush=True)
        else:
            study.model.load_adapter(study.ckpt / "npo", adapter_name="npo", is_trainable=False)
        if read_json(selection)["selected"] is None:
            print("No admissible strong edit; stopping before evaluation.", flush=True)
            return
        study.condition("npo", ["full", "npo"])
        for old in olds:
            study.condition("npo", ["full", "npo", old], old)
        write_json(root / "strong-complete.json", {"complete": True})
        aggregate(root)
    except BudgetReached as error:
        write_json(root / "partial.json", {"reason": "time budget", "next_operation": str(error)})
        print(f"Time budget reached before {error}; publishing saved outputs.", flush=True)


if __name__ == "__main__":
    main()
