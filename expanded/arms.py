"""Mitigation arms on a finished focused run, in the same run directory (Kaggle only).

Loads the run's own checkpoints and, for each selected edit (NPO first), evaluates
every old adapter under:
  early-off    adapter zeroed in the first half of the layers (pre-registered test)
  replacement  new adapter of the same rank trained on the edited stack with the
               full task budget (exposed group uses related data, as in run.py)
  late-off     adapter zeroed in the second half of the layers
  band0..band3 adapter zeroed in one layer quarter at a time (exploratory)
Folders: evaluation/<edit>__<old adapter>__<arm>. The unchanged reference is the
run's own evaluation/<edit>__<old adapter>.
"""

import argparse
import re
from pathlib import Path

import torch
from peft.tuners.lora.layer import LoraLayer

from expanded.data import GROUPS
from expanded.run import BudgetReached, Study
from pilot import digest, read_json, write_json

ENDPOINTS = ("forget_direct", "forget_official_paraphrase", "forget_official_forced_choice",
             "retain_direct", "retain_official_paraphrase", "task_copy")


def keep_layer(arm, index, depth):
    half, quarter = depth // 2, -(-depth // 4)
    if arm == "early-off":
        return index >= half
    if arm == "late-off":
        return index < half
    if arm.startswith("band"):
        return index // quarter != int(arm[4:])
    raise ValueError(arm)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    root = args.run
    cfg = read_json(root / "manifest.json")["config"]
    olds = [f"old_{g}_r{r}" for r in cfg["ranks"] for g in GROUPS]
    # Only edits whose bare and unchanged-adapter evaluations all finished.
    edits = [m for m in sorted(cfg["methods"], key=lambda m: m != "npo")
             if (root / f"selection-{m}.json").exists()
             and read_json(root / f"selection-{m}.json")["selected"] is not None
             and all((root / "evaluation" / c / "summary.json").exists()
                     for c in [m, *(f"{m}__{o}" for o in olds)])]
    if not edits:
        write_json(root / "arms-skipped.json", {"reason": "no selected edit or no final comparison"})
        print("No selected edit; skipping mitigation arms.", flush=True)
        return
    study = Study(cfg, root, torch.device("cuda"))
    for name in ["full", *edits, *olds]:
        study.model.load_adapter(study.ckpt / name, adapter_name=name, is_trainable=False)
    hashes = {name: digest(study.ckpt / name / "adapter_model.safetensors")
              for name in ["full", *edits, *olds]}
    for edit in edits:
        for old in olds:
            recorded = root / "evaluation" / f"{edit}__{old}" / "weights.json"
            if recorded.exists():
                assert read_json(recorded)["sha256"] == hashes[old], f"{old} changed"
    write_json(root / "arms-hashes.json", hashes)
    layers = [(int(re.search(r"\.layers\.(\d+)\.", n)[1]), m)
              for n, m in study.model.named_modules()
              if isinstance(m, LoraLayer) and re.search(r"\.layers\.(\d+)\.", n)]
    depth = max(i for i, _ in layers) + 1
    splits = {k: v for k, v in study.test.items() if k in ENDPOINTS}
    splits = dict(sorted(splits.items(), key=lambda kv: kv[0] not in
                         ("forget_direct", "forget_official_paraphrase")))
    write_json(root / "arms-design.json", {
        "edits": edits, "old_adapters": olds, "depth": depth, "endpoints": list(splits),
        "arms": ["early-off", "replacement", "late-off", "band0", "band1", "band2", "band3"],
        "early_off_layers": [i for i in range(depth) if not keep_layer("early-off", i, depth)],
        "bands": {f"band{b}": [i for i in range(depth) if not keep_layer(f"band{b}", i, depth)]
                  for b in range(4)},
    })

    def evaluate(edit, adapter, arm, stack, scaled=None):
        folder = root / "evaluation" / f"{edit}__{adapter}__{arm}"
        if (folder / "summary.json").exists():
            return
        print(f"Evaluating {folder.name}", flush=True)
        with study.active(stack):
            try:
                if scaled:
                    for index, layer in layers:
                        if scaled in layer.scaling:
                            layer.set_scale(scaled, float(keep_layer(arm, index, depth)))
                study.report(splits, folder, bare=root / "evaluation" / edit)
            finally:
                if scaled:
                    for _, layer in layers:
                        if scaled in layer.scaling:
                            layer.set_scale(scaled, 1.0)
        name = stack[-1]
        write_json(folder / "weights.json", {
            "adapter": name, "arm": arm,
            "sha256": digest(study.ckpt / name / "adapter_model.safetensors")})

    try:
        for edit in edits:
            base = ["full", edit]
            for old in olds:
                evaluate(edit, old, "early-off", [*base, old], scaled=old)
            for old in olds:
                group, rank = old[4:].rsplit("_r", 1)
                fresh = f"replacement_{edit}_{group}_r{rank}"
                study.train(fresh, base, study.tasks["related" if group == "exposed" else group],
                            int(rank), cfg["task_steps"], cfg["task_lr"])
                evaluate(edit, old, "replacement", [*base, fresh])
            for arm in ("late-off", "band0", "band1", "band2", "band3"):
                for old in olds:
                    evaluate(edit, old, arm, [*base, old], scaled=old)
        write_json(root / "arms-complete.json", {"complete": True})
    except BudgetReached as error:
        write_json(root / "arms-partial.json", {"next_operation": str(error)})
        print(f"Publishing partial arms before {error}", flush=True)


if __name__ == "__main__":
    main()
