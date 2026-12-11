"""Build paired contrasts and record-level bootstrap intervals from completed runs."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def bootstrap(values, repetitions=3000):
    rng = random.Random(9182)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(repetitions))
    return means[int(repetitions * 0.025)], means[int(repetitions * 0.975)]


def comparisons(root):
    cfg = read(root / "manifest.json")["config"]
    base_info = {field: cfg[field] for field in ("model", "corpus", "seed")}
    folder = root / "evaluation"
    for attached in sorted(folder.glob("*__*/summary.json")):
        condition = attached.parent.name
        base, adapter = condition.split("__", 1)
        is_edit = base in ("graddiff", "npo")
        baseline = folder / base
        if not (baseline / "summary.json").exists():
            continue
        fields = read(attached)
        families = defaultdict(list)
        for split in fields:
            before = {row["id"]: row for row in read(baseline / f"{split}.json")}
            after = read(attached.parent / f"{split}.json")
            if before.keys() != {row["id"] for row in after}:
                raise ValueError(f"Unmatched examples in {root.name}/{condition}/{split}")
            pairs = [(before[row["id"]], row) for row in after]
            families[split].extend(pairs)
            if split.startswith(("forget_", "retain_")) and not split.endswith("forced_choice"):
                prefix = split.split("_", 1)[0]
                label = "_pooled_sampled_draws" if "_sampled_" in split else "_pooled_prompt_families"
                families[prefix + label].extend(pairs)
            if split == "task_copy" and is_edit and adapter.startswith("old_"):
                old_full = folder / f"full__{adapter}" / f"{split}.json"
                if old_full.exists():
                    orig = {row["id"]: row for row in read(old_full)}
                    families["task_vs_original_adapter"].extend((orig[r["id"]], r) for r in after)
        for split, pairs in families.items():
            groups = defaultdict(list)
            hits = defaultdict(lambda: [0, 0])
            for before, after in pairs:
                unit = after.get("record", after["id"])
                groups[unit].append(int(after["correct"]) - int(before["correct"]))
                hits[unit][0] += before["correct"]
                hits[unit][1] += after["correct"]
            effects = [sum(deltas) / len(deltas) for deltas in groups.values()]
            lo, hi = bootstrap(effects)
            yield {
                **base_info, "run": root.name, "base": base, "adapter": adapter, "split": split,
                "prompts": len(pairs), "units": len(groups),
                "reference_accuracy": sum(b["correct"] for b, _ in pairs) / len(pairs),
                "attached_accuracy": sum(a["correct"] for _, a in pairs) / len(pairs),
                "paired_delta": sum(effects) / len(effects), "bootstrap_low": lo, "bootstrap_high": hi,
                "new_correct_prompts": sum(not b["correct"] and a["correct"] for b, a in pairs),
                "lost_correct_prompts": sum(b["correct"] and not a["correct"] for b, a in pairs),
                "new_correct_units": sum(any(d > 0 for d in deltas) for deltas in groups.values()),
                "lost_correct_units": sum(any(d < 0 for d in deltas) for deltas in groups.values()),
                "units_new_across_suite": sum(before == 0 and after > 0 for before, after in hits.values()),
                "units_new_on_multiple_prompts": sum(before == 0 and after > 1
                                                     for before, after in hits.values()),
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    results = [row for run in args.runs for row in comparisons(run)]
    if not results:
        raise SystemExit("No completed paired comparisons.")
    with args.output.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"Saved {len(results)} paired contrasts.")


if __name__ == "__main__":
    main()
