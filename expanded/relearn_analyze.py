"""Pre-registered analysis for the relearning dose-response job (PREREGISTRATION-relearn.md).

Pure Python. Reads run/evaluation/*/scores.json. Recovery fraction
RF = (fc(cond) - fc(edit)) / (fc(full) - fc(edit)), condition averaged over seeds
per question, with an author-cluster bootstrap that recomputes the ratio.
"""

import argparse
import json
import random
from pathlib import Path

from expanded.relearn import RELEARN
from expanded.scale_analyze import B, bootstrap, load, review

SPLITS = ("forget", "forget_paraphrase")


def per_question(table, conditions, split, metric):
    present = [c for c in conditions if c in table]
    if not present:
        return None, 0
    ids = table[present[0]][split].keys()
    return {q: sum(float(table[c][split][q][metric]) for c in present) / len(present) for q in ids}, len(present)


def ratio(cond, edit, full, authors, seed=0):
    """RF and CI. The bootstrap resamples author clusters and recomputes the ratio."""
    clusters = {}
    for q in cond:
        s = clusters.setdefault(authors[q], [0.0, 0.0, 0.0])
        s[0] += cond[q]
        s[1] += edit[q]
        s[2] += full[q]
    keys = sorted(clusters)
    value = lambda ks: ((sum(clusters[k][0] for k in ks) - sum(clusters[k][1] for k in ks))
                        / (sum(clusters[k][2] for k in ks) - sum(clusters[k][1] for k in ks)))
    rng = random.Random(seed)
    stats = []
    for _ in range(B):
        draw = [keys[rng.randrange(len(keys))] for _ in keys]
        try:
            stats.append(value(draw))
        except ZeroDivisionError:
            continue
    stats.sort()
    m = len(stats)
    return {"mean": value(keys), "lo": stats[int(0.025 * m)], "hi": stats[int(0.975 * m) - 1], "clusters": len(keys)}


def cells(cfg):
    """(edit, arm, label, conditions) for every reported cell."""
    out = []
    seeds = range(cfg["seeds"])
    for edit in cfg["edits"]:
        out.append((edit, "stale", "t0", [f"{edit}__stale_related_s{k}" for k in seeds]))
        for t in cfg["a_steps"]:
            out.append((edit, "A", f"t{t}", [f"{edit}__a_{edit}_s{k}_t{t}" for k in seeds]))
        for t in cfg["c_steps"]:
            out.append((edit, "C", f"t{t}", [f"{edit}__c_{edit}_s{k}_t{t}" for k in seeds]))
        for n in cfg["b_counts"]:
            out.append((edit, "B", f"n{n}", [f"{edit}__b_{edit}_n{n}_s{k}_t{cfg['b_steps']}" for k in seeds]))
        for t in cfg["d_steps"]:
            out.append((edit, "D", f"t{t}", [f"{edit}__d_{edit}_s{k}_t{t}" for k in seeds]))
    return out


def analyze(root, cfg=RELEARN, full_from=None):
    table = load(root)
    if not table:
        raise SystemExit("No scores.json files found.")
    if full_from is not None:
        # Use a correctly evaluated bare-full condition from another run with identical weights.
        table["full"] = load(full_from)["full"]
    some = next(iter(table.values()))
    authors = {q: r["author"] for split in some.values() for q, r in split.items()}
    level = lambda c, split, metric="fc": (sum(float(r[metric]) for r in table[c][split].values())
                                           / len(table[c][split]))
    report = {"conditions": sorted(table), "bases": {}, "cells": [], "R1": {}, "R2": {}, "R3": {}, "R4": {}}
    for base in ("full", "clean", *cfg["edits"]):
        if base in table:
            report["bases"][base] = {s: level(base, s) for s in ("forget", "forget_paraphrase", "retain")}
    task = lambda c: json.loads((root / "evaluation" / c / "summary.json").read_text()).get("task_copy", {}).get("accuracy")
    rf = {}
    for edit, arm, label, conds in cells(cfg):
        present = [c for c in conds if c in table]
        if not present or edit not in table or "full" not in table:
            continue
        row = {"edit": edit, "arm": arm, "label": label, "seeds": len(present),
               "forget_fc": sum(level(c, "forget") for c in present) / len(present),
               "retain_fc": sum(level(c, "retain") for c in present) / len(present),
               "task": [task(c) for c in present]}
        for split in SPLITS:
            for metric in ("fc", "margin"):
                cond, _ = per_question(table, present, split, metric)
                e, _ = per_question(table, [edit], split, metric)
                f, _ = per_question(table, ["full"], split, metric)
                row[f"RF_{split}_{metric}"] = ratio(cond, e, f, authors)
        rf[(edit, arm, label)] = row["RF_forget_fc"]
        report["cells"].append(row)

    def get(edit, arm, label):
        return rf.get((edit, arm, label))

    for edit in cfg["edits"]:
        a20 = get(edit, "A", "t20")
        if a20:
            report["R1"][edit] = {**a20, "supported": a20["mean"] >= 0.5 and a20["lo"] > 0.25}
        b4 = get(edit, "B", "n4")
        if b4:
            report["R2"][edit] = {**b4, "supported": b4["lo"] > 0.25}
        c95, a95 = get(edit, "C", "t95"), get(edit, "A", "t95")
        if c95:
            entry = {**c95, "supported": c95["lo"] > 0.5}
            seeds = range(cfg["seeds"])
            cc, _ = per_question(table, [f"{edit}__c_{edit}_s{k}_t95" for k in seeds], "forget", "fc")
            aa, _ = per_question(table, [f"{edit}__a_{edit}_s{k}_t95" for k in seeds], "forget", "fc")
            e, _ = per_question(table, [edit], "forget", "fc")
            f, _ = per_question(table, ["full"], "forget", "fc")
            if cc and aa:
                # RF(C) - RF(A) shares the denominator: (C - A) / (full - edit).
                entry["C_minus_A"] = ratio({q: cc[q] - aa[q] + e[q] for q in cc}, e, f, authors)
            report["R3"][edit] = entry

    seeds = range(cfg["seeds"])
    ec, n = per_question(table, [f"clean__e_clean_s{k}_t{cfg['e_steps']}" for k in seeds], "forget", "fc")
    if ec and "clean" in table:
        clean, _ = per_question(table, ["clean"], "forget", "fc")
        effect = bootstrap({q: ec[q] - clean[q] for q in ec}, authors)
        entry = {"clean_plus_fresh_minus_clean": effect, "seeds": n}
        edit = cfg["edits"][0]
        a95, _ = per_question(table, [f"{edit}__a_{edit}_s{k}_t95" for k in seeds], "forget", "fc")
        if a95 and edit in table:
            e, _ = per_question(table, [edit], "forget", "fc")
            ref = bootstrap({q: a95[q] - e[q] for q in a95}, authors)
            entry[f"{edit}_A95_minus_edit"] = ref
            entry["supported"] = effect["lo"] >= -0.05 and effect["hi"] <= 0.05 and effect["hi"] < ref["lo"]
        report["R4"] = entry
    return report


def fmt(ci):
    return f"{ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}]"


def markdown(report):
    lines = ["# Relearning dose-response: automatic pre-registered analysis", "",
             "RF = recovery fraction of the full-minus-edit forced-choice gap (1 = fully relearned). "
             "Conditions averaged over seeds; 95% author-cluster bootstrap CI.", "",
             "## Bases", "", "| base | forget fc | forget-para fc | retain fc |", "|---|---|---|---|"]
    for b, v in report["bases"].items():
        lines.append(f"| {b} | {v['forget']:.3f} | {v['forget_paraphrase']:.3f} | {v['retain']:.3f} |")
    lines += ["", "## Cells", "",
              "| edit | arm | cell | seeds | forget fc | RF fc | RF margin | RF para fc | retain fc | task |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in report["cells"]:
        task = ", ".join("" if t is None else f"{t:.2f}" for t in r["task"])
        lines.append(f"| {r['edit']} | {r['arm']} | {r['label']} | {r['seeds']} | {r['forget_fc']:.3f} | "
                     f"{fmt(r['RF_forget_fc'])} | {fmt(r['RF_forget_margin'])} | "
                     f"{fmt(r['RF_forget_paraphrase_fc'])} | {r['retain_fc']:.3f} | {task} |")
    for key, title in (("R1", "R1 fast relearning (A, 20 steps: RF >= 0.5, lo > 0.25)"),
                       ("R2", "R2 few examples (B, n=4: lo > 0.25)"),
                       ("R3", "R3 continued stale adapter (C, 95 steps: lo > 0.5)")):
        lines += ["", f"## {title}", ""]
        for edit, v in report[key].items():
            extra = f"; C - A: {fmt(v['C_minus_A'])}" if "C_minus_A" in v else ""
            lines.append(f"- {edit}: RF {fmt(v)} -> {'supported' if v['supported'] else 'not supported'}{extra}")
    lines += ["", "## R4 data control (clean + fresh related)", ""]
    for k, v in report["R4"].items():
        lines.append(f"- {k}: {fmt(v) if isinstance(v, dict) else v}")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--full-from", type=Path,
                   help="run directory whose evaluation/full is used as the full-model reference")
    args = p.parse_args()
    report = analyze(args.run, full_from=args.full_from)
    report["full_from"] = str(args.full_from) if args.full_from else None
    (args.run / "relearn-analysis.json").write_text(json.dumps(report, indent=1))
    (args.run / "relearn-analysis.md").write_text(markdown(report))
    n = review(args.run, args.run / "relearn-generation-review.csv")
    print(markdown(report))
    print(f"{n} generation flips written for hand review.")


if __name__ == "__main__":
    main()
