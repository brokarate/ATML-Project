"""Compare continued and fresh LoRA training on the same unlearned checkpoint."""

import math
from pathlib import Path

import torch

from expanded.prevent import load_source
from expanded.run import BudgetReached, Study
from pilot import digest, read_json, write_json


def main():
    source = load_source()
    previous = read_json(source / "manifest.json")
    out = Path("/kaggle/working/continuation")
    cfg = {**previous["config"], "revision": previous["revision"], "batch": 4,
           "eval_batch": 8, "time_budget_seconds": 12600}
    tasks = previous["training"]["tasks"]
    targets = previous["training"]["forget"]
    forbidden_ids = {row["record"] for row in targets}
    forbidden_answers = {row["answer"].casefold().strip() for row in targets}
    rows = [row for row in tasks["related"] if row["record"] not in forbidden_ids
            and row["answer"].casefold().strip() not in forbidden_answers]
    assert rows
    steps = math.ceil(len(rows) / cfg["batch"])
    cfg["edit_steps"] = [steps, 2 * steps]
    study = Study(cfg, out, torch.device("cuda"))
    assert study.test == previous["test"]
    endpoints = ("forget_direct", "forget_official_paraphrase", "forget_official_forced_choice",
                 "retain_direct", "task_copy")
    probes = {key: study.test[key] for key in endpoints}
    bases = ["full", "npo"]
    originals = {"old_exposed_r16": 16, "old_related_r4": 4}
    hashes = {}
    for name in [*bases, *originals]:
        checkpoint = source / "adapters" / name
        hashes[name] = digest(checkpoint / "adapter_model.safetensors")
        study.model.load_adapter(checkpoint, adapter_name=name, is_trainable=False)
    lr = 0.0001
    write_json(out / "design.json", {
        "initial_adapter_sha256": hashes, "training_rows": [row["id"] for row in rows],
        "steps_per_epoch": steps, "epochs": [1, 2], "optimizer_lr": lr,
        "controls": ["edited base only", "unchanged old adapter", "fresh matched-rank adapter"],
        "endpoints": list(endpoints),
    })
    bare = out / "evaluation" / "bare"

    def report(name, compare=True):
        folder = out / "evaluation" / name
        study.report(probes, folder, bare=bare if compare else None)
        print(f"Completed evaluation: {name}", flush=True)

    try:
        with study.active(bases):
            report("bare", compare=False)
        for name in originals:
            with study.active([*bases, name]):
                report(f"{name}__unchanged")
        for original, rank in originals.items():
            for arm in ("continued", "fresh"):
                name = f"{original}__{arm}"

                def on_epoch(step):
                    epoch = step // steps
                    # Training already activated the correct acquisition/edit/task stack.
                    # Save only the task adapter and evaluate without changing that stack.
                    study.model.save_pretrained(out / "checkpoints" / f"epoch-{epoch}",
                                                selected_adapters=[name], safe_serialization=True)
                    report(f"{name}__epoch{epoch}")
                    return False

                study.train(name, bases, rows, rank, 2 * steps, lr, validate=on_epoch,
                            initialize_from=source / "adapters" / original
                            if arm == "continued" else None)
        write_json(out / "complete.json", {"complete": True})
    except BudgetReached as error:
        write_json(out / "partial.json", {"next_operation": str(error)})
        print(f"Publishing partial continuation results before {error}", flush=True)


if __name__ == "__main__":
    main()
