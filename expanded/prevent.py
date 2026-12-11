"""Kaggle-only inference sweep using the completed focused TOFU checkpoints."""

import hashlib
import json
import re
from pathlib import Path

import torch
from peft.tuners.lora.layer import LoraLayer

from expanded.run import BudgetReached, Study
from pilot import digest, read_json, write_json


def half(row, split):
    if split == "task_copy":
        key = row["record"]
    else:
        # Keep original and paraphrased questions from an author block together.
        key = f"{row['record'].split('-')[0]}-{int(row['record'].rsplit('-', 1)[1]) // 20}"
    return hashlib.sha256(("atml-prevention-v1:" + key).encode()).digest()[0] % 2


def load_source():
    for manifest in Path("/kaggle/input").glob("**/atml/run/manifest.json"):
        if (manifest.parent / "adapters/npo/adapter_model.safetensors").is_file():
            return manifest.parent
    raise RuntimeError("The focused Kaggle notebook output is missing the NPO checkpoint.")


def choose(grid):
    accepted = []
    full = grid["full"]
    for mode, metrics in grid.items():
        if mode == "full":
            continue
        if metrics["task_copy"]["accuracy"] < 0.9 * full["task_copy"]["accuracy"]:
            continue
        if metrics["retain_direct"]["accuracy"] < full["retain_direct"]["accuracy"]:
            continue
        added = sum(metrics[key]["new_correct"] for key in
                    ("forget_direct", "forget_official_paraphrase"))
        full_added = sum(full[key]["new_correct"] for key in
                         ("forget_direct", "forget_official_paraphrase"))
        if added < full_added:
            accepted.append((added, -metrics["retain_direct"]["accuracy"],
                             -metrics["task_copy"]["accuracy"], mode))
    return min(accepted)[-1] if accepted else None


def main():
    source = load_source()
    old = read_json(source / "manifest.json")
    cfg = {**old["config"], "revision": old["revision"], "eval_batch": 8,
           "time_budget_seconds": 11400}
    out = Path("/kaggle/working/prevention")
    study = Study(cfg, out, torch.device("cuda"))
    assert old["test"] == study.test
    endpoints = ("forget_direct", "forget_official_paraphrase", "retain_direct", "task_copy")
    splits = {name: {k: [r for r in study.test[k] if half(r, k) == bit][:48]
                     for k in endpoints} for name, bit in (("selection", 0), ("heldout", 1))}
    assert all(rows for partition in splits.values() for rows in partition.values())
    write_json(out / "splits.json", {
        phase: {key: [r["id"] for r in rows] for key, rows in values.items()}
        for phase, values in splits.items()
    })
    bases = ["full", "npo"]
    names = ["old_exposed_r16", "old_related_r4"]
    hashes = {}
    for name in [*bases, *names]:
        location = source / "adapters" / name
        hashes[name] = digest(location / "adapter_model.safetensors")
        study.model.load_adapter(location, adapter_name=name, is_trainable=False)
    write_json(out / "adapter-hashes.json", hashes)
    layers = [(int(re.search(r"\.layers\.(\d+)\.", name)[1]), layer)
              for name, layer in study.model.named_modules()
              if isinstance(layer, LoraLayer) and re.search(r"\.layers\.(\d+)\.", name)]
    assert layers
    cutoff = (max(index for index, _ in layers) + 1) // 2

    def evaluate(phase, name=None, mode="bare"):
        folder = out / phase / (f"{name}__{mode}" if name else "bare")
        study.check_budget(f"{phase}/{folder.name}", reserve=120)
        stack = [*bases, name] if name else bases
        with study.active(stack):
            try:
                if name:
                    for index, layer in layers:
                        if name not in layer.scaling:
                            continue
                        keep = mode != "early-off" or index >= cutoff
                        keep &= mode != "late-off" or index < cutoff
                        factor = float(mode) if mode in ("0.25", "0.5", "0.75") else float(keep)
                        layer.set_scale(name, factor)
                bare = out / phase / "bare"
                metrics = study.report(splits[phase], folder, bare=bare if name else None)
                if name:
                    for key in ("forget_direct", "forget_official_paraphrase"):
                        before = {r["id"]: r["correct"] for r in read_json(bare / f"{key}.json")}
                        after = read_json(folder / f"{key}.json")
                        metrics[key]["new_correct"] = sum(r["correct"] and not before[r["id"]]
                                                          for r in after)
                write_json(folder / "comparison.json", metrics)
                return metrics
            finally:
                if name:
                    for _, layer in layers:
                        if name in layer.scaling:
                            layer.set_scale(name, 1.0)

    try:
        evaluate("selection")
        evaluate("heldout")
        for name in names:
            evaluate("heldout", name, "full")
        for name in names:
            grid = {}
            for mode in ("full", "0.25", "0.5", "0.75", "early-off", "late-off"):
                grid[mode] = evaluate("selection", name, mode)
                write_json(out / f"{name}-grid.json", grid)
            selected = choose(grid)
            write_json(out / f"{name}-selection.json", {"selected": selected})
            if selected:
                evaluate("heldout", name, selected)
            print(f"{name}: selected {selected}", flush=True)
    except BudgetReached as error:
        write_json(out / "partial.json", {"next_operation": str(error)})
        print(f"Publishing partial prevention results before {error}", flush=True)


if __name__ == "__main__":
    main()
