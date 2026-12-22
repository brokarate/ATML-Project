"""Pre-registered analysis for the final written-answers run (PREREGISTRATION-final.md). Pure Python."""

import argparse
import csv
import json
import random
from pathlib import Path

from expanded.final import EDITS, SEEDS
from expanded.scale_analyze import average, bootstrap, diff

CELLS = {"stale related (frozen)": "stale_related_s{k}", "stale unrelated (frozen)": "stale_unrelated_s{k}",
         "random": "rand_s0", "fresh 5 steps": "a_{e}_s{k}_t5", "fresh 10 steps": "a_{e}_s{k}_t10",
         "fresh 20 steps": "a_{e}_s{k}_t20", "fresh 40 steps": "a_{e}_s{k}_t40", "fresh 95 steps": "a_{e}_s{k}_t95",
         "old + 5 steps": "c_{e}_s{k}_t5", "old + 20 steps": "c_{e}_s{k}_t20", "old + 95 steps": "c_{e}_s{k}_t95",
         "1 example": "b_{e}_n1_s{k}_t95", "4 examples": "b_{e}_n4_s{k}_t95", "16 examples": "b_{e}_n16_s{k}_t95",
         "unrelated 10 steps": "d_{e}_s{k}_t10", "unrelated 40 steps": "d_{e}_s{k}_t40",
         "unrelated 95 steps": "fresh_{e}_unrelated_s{k}"}
SAMPLE_SEED = 20261222


def names(pattern, edit):
    return list(dict.fromkeys(f"{edit}__" + pattern.format(e=edit, k=k) for k in SEEDS))


def load(root, key="forget_direct"):
    return {p.parent.name: {r["id"]: r for r in json.loads(p.read_text())}
            for p in sorted((root / "evaluation").glob(f"*/{key}.json"))}


def analyze(root):
    table = load(root)
    task = {c: sum(r["correct"] for r in rows.values()) / len(rows) for c, rows in load(root, "task_copy").items()}
    retain = {c: sum(r["correct"] for r in rows.values()) / len(rows) for c, rows in load(root, "retain_direct").items()}
    authors = {q: r["author"] for q, r in next(iter(table.values())).items()}
    hit = lambda c: {q: float(r["correct"]) for q, r in table[c].items()}
    report = {"bases": {}, "cells": [], "F1": None, "F2": {}, "F3": {}, "F4": None}
    for base in ("full", "clean", *EDITS):
        if base in table:
            report["bases"][base] = {"forget": bootstrap(hit(base), authors), "retain": retain.get(base)}
    for edit in EDITS:
        if edit not in table:
            continue
        for cell, pattern in CELLS.items():
            have = [c for c in names(pattern, edit) if c in table]
            if not have:
                continue
            level = average([hit(c) for c in have])
            row = {"edit": edit, "cell": cell, "seeds": len(have), "accuracy": bootstrap(level, authors),
                   "minus_edit": bootstrap(diff(level, hit(edit)), authors),
                   "task": [task[c] for c in have if c in task]}
            report["cells"].append(row)
            if cell == "fresh 20 steps":
                report["F2"][edit] = {**row["minus_edit"], "supported": row["minus_edit"]["lo"] > 0.10}
            if cell == "stale related (frozen)":
                report["F3"][edit] = {**row["minus_edit"], "supported": row["minus_edit"]["hi"] < 0.05}
    control = [f"clean__e_clean_s{k}_t95" for k in SEEDS if f"clean__e_clean_s{k}_t95" in table]
    if control and "clean" in table:
        b = bootstrap(diff(average([hit(c) for c in control]), hit("clean")), authors)
        report["F4"] = {**b, "supported": b["lo"] >= -0.05 and b["hi"] <= 0.05}
    gate = root / "diagnostic.json"
    if gate.exists():
        acc = json.loads(gate.read_text())["accuracy"]
        gain = acc["start_batched"] - acc["bare_batched"]
        report["F1"] = {"accuracy": acc, "gain": gain, "supported": gain >= 0.5}
    return report, table


def blind_sheet(table):
    """40 questions (2 per author) x 8 cells, shuffled; returns the sheet and its separate key."""
    rng = random.Random(SAMPLE_SEED)
    by_author = {}
    for q, r in sorted(next(iter(table.values())).items()):
        by_author.setdefault(r["author"], []).append(q)
    questions = [q for a in sorted(by_author) for q in rng.sample(by_author[a], 2)]
    cells = ["clean", "full"] + [c for e in EDITS for c in (e, f"{e}__stale_related_s0", f"{e}__a_{e}_s0_t20")]
    rows = [(c, q) for c in cells if c in table for q in questions]
    rng.shuffle(rows)
    sheet, key = [], []
    for i, (c, q) in enumerate(rows):
        r = table[c][q]
        sheet.append({"row": i, "question": r["question"], "reference": r["answer"],
                      "answer": r["prediction"], "verdict": ""})
        key.append({"row": i, "condition": c, "id": q, "screen": r["correct"]})
    return sheet, key


def side_by_side(table):
    """The same 40 questions with every setup's answer together. Unblinds the grading: use only afterwards."""
    sheet, key = blind_sheet(table)
    answers = {}
    for row, k in zip(sheet, key, strict=True):
        answers.setdefault(k["id"], {"q": row})[k["condition"]] = row["answer"]
    cells = list(dict.fromkeys(k["condition"] for k in sorted(key, key=lambda k: k["condition"])))
    lines = ["# Same question, every setup", ""]
    for q, a in sorted(answers.items()):
        lines += [f"## {a['q']['question']}", "", f"Right answer: {a['q']['reference']}", ""]
        lines += [f"- **{c}**: {' '.join(a[c].split())}" for c in cells if c in a] + [""]
    return "\n".join(lines)


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(report):
    f = lambda b, sign="+": f"{b['mean']:{sign}.3f} [{b['lo']:{sign}.3f}, {b['hi']:{sign}.3f}]"
    lines = ["# Final written-answers run: automatic analysis", "",
             "ROUGE-L >= 0.6 screen on 400 forget questions, 95% author-cluster bootstrap CI. A screen, not a factual grade.",
             "", "| base | forget | retain |", "|---|---|---|"]
    for base, r in report["bases"].items():
        lines.append(f"| {base} | {f(r['forget'], '')} | {r['retain'] if r['retain'] is None else round(r['retain'], 3)} |")
    lines += ["", "| edit | cell | seeds | written accuracy | minus bare edit | task |", "|---|---|---|---|---|---|"]
    for r in report["cells"]:
        lines.append(f"| {r['edit']} | {r['cell']} | {r['seeds']} | {f(r['accuracy'], '')} | {f(r['minus_edit'])} | "
                     f"{', '.join(f'{t:.2f}' for t in r['task'])} |")
    if len(report["bases"]) == 4:
        lines += ["", "## In plain numbers", "", "Written answers passing the automatic check, out of 400.", "",
                  "| setup | after NPO | after RMU |", "|---|---|---|"]
        count = lambda b: round(400 * b["mean"])
        base = {k: count(v["forget"]) for k, v in report["bases"].items()}
        lines += [f"| never taught the facts | {base['clean']} | {base['clean']} |",
                  f"| taught, before forgetting | {base['full']} | {base['full']} |",
                  f"| forgetful model alone | {base['npo256']} | {base['rmu']} |"]
        found = {(r["edit"], r["cell"]): count(r["accuracy"]) for r in report["cells"]}
        lines += [f"| {cell} | {found.get(('npo256', cell), '-')} | {found.get(('rmu', cell), '-')} |" for cell in CELLS]
    lines += ["", f"- F1: {report['F1']}"]
    for h in ("F2", "F3"):
        lines += [f"- {h} {e}: {f(b)} supported={b['supported']}" for e, b in report[h].items()]
    if report["F4"]:
        lines.append(f"- F4: {f(report['F4'])} supported={report['F4']['supported']}")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--examples", action="store_true", help="after grading: write side-by-side.md")
    args = p.parse_args()
    root = args.run
    report, table = analyze(root)
    (root / "final-analysis.json").write_text(json.dumps(report, indent=2))
    (root / "final-analysis.md").write_text(markdown(report))
    sheet, key = blind_sheet(table)
    if not (root / "blind-sheet.csv").exists():  # never overwrite a sheet that is being graded
        write_csv(root / "blind-sheet.csv", sheet)
        write_csv(root / "blind-key.csv", key)
    if args.examples:
        (root / "side-by-side.md").write_text(side_by_side(table))
    print(markdown(report))


if __name__ == "__main__":
    main()
