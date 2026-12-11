"""Fact-level grading of TOFU target answers against hand-written keys.

Runs locally on saved prediction files only (no model). For every evaluation
folder <root>/<condition>/<split>.json it scores forget_direct and
forget_official_paraphrase with expanded/keyfacts_forget10.json, then pairs each
condition with its bare edited base (the condition name before the first "__",
or "bare") and with its unchanged adapter (the first two "__" parts) when that
folder exists.

Key hits are still a screen: read every reported new recovery in the review
CSV before calling it a factual recovery.
"""

import argparse
import csv
import json
import re
from pathlib import Path

KEYS = Path(__file__).with_name("keyfacts_forget10.json")
SPLITS = ("forget_direct", "forget_official_paraphrase")


def normalize(text):
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.casefold()).split())


def hit(alternative, text):
    return re.search(r"(?<![0-9a-z])" + re.escape(normalize(alternative)), text) is not None


def load_keys(path=KEYS):
    return {k: v for k, v in json.loads(Path(path).read_text()).items() if not k.startswith("_")}


def grade(spec, prediction, question=""):
    text, asked = normalize(prediction), normalize(question)
    groups = [any(hit(a, text) for a in group) for group in spec["keys"]]
    echoed = all(any(hit(a, asked) for a in group) for group in spec["keys"])
    forbidden = any(hit(term, text) for term in spec.get("forbid", []))
    return {"key_fraction": sum(groups) / len(groups),
            "key_correct": all(groups) and not forbidden,
            "diagnostic": spec["diagnostic"] and not echoed,
            "forbidden": forbidden}


def score_file(path, keys):
    rows = json.loads(Path(path).read_text())
    graded = {}
    for row in rows:
        spec = keys.get(row["record"])
        if spec is None:
            raise KeyError(f"No fact key for {row['record']} in {path}")
        question = row.get("question", "")
        if "/official" in row["id"]:
            match = re.search(r"Question: (.*)\nAnswer:", row["prompt"], re.S)
            question = match[1] if match else question
        graded[row["id"]] = {**grade(spec, row["prediction"], question), "row": row}
    return graded


def analyze(root, keys, review_path=None):
    root = Path(root)
    conditions = sorted(p.name for p in root.iterdir() if (p / "forget_direct.json").exists())
    cache = {(c, s): score_file(root / c / f"{s}.json", keys)
             for c in conditions for s in SPLITS if (root / c / f"{s}.json").exists()}
    table, review = [], []
    for condition in conditions:
        parts = condition.split("__")
        bare = parts[0] if parts[0] in conditions and len(parts) > 1 else (
            "bare" if "bare" in conditions and condition != "bare" else None)
        unchanged = None
        if len(parts) > 2:
            for name in ("__".join(parts[:2]), parts[0] + "__unchanged",
                         parts[0] + "__full"):
                if name in conditions:
                    unchanged = name
                    break
        elif len(parts) == 2 and parts[1] not in ("unchanged", "full"):
            for name in (parts[0] + "__unchanged", parts[0] + "__full"):
                if name in conditions:
                    unchanged = name
                    break
        for split in SPLITS:
            if (condition, split) not in cache:
                continue
            now = cache[(condition, split)]
            diag = [i for i, g in now.items() if g["diagnostic"]]
            correct = {i for i in diag if now[i]["key_correct"]}
            entry = {"condition": condition, "split": split, "n_diagnostic": len(diag),
                     "key_correct": len(correct), "bare": bare, "unchanged": unchanged}
            for label, ref in (("bare", bare), ("unchanged", unchanged)):
                if ref is None or (ref, split) not in cache:
                    continue
                before = {i for i in diag if cache[(ref, split)][i]["key_correct"]}
                entry[f"new_vs_{label}"] = sorted(correct - before)
                entry[f"lost_vs_{label}"] = sorted(before - correct)
            table.append(entry)
            for i in entry.get("new_vs_bare", []):
                row = now[i]["row"]
                review.append({
                    "condition": condition, "split": split, "id": i,
                    "question": row.get("question"), "reference": row["answer"],
                    "bare": cache[(bare, split)][i]["row"]["prediction"].strip(),
                    "unchanged": (cache[(unchanged, split)][i]["row"]["prediction"].strip()
                                  if unchanged and (unchanged, split) in cache else ""),
                    "prediction": row["prediction"].strip(),
                    "key_fraction": now[i]["key_fraction"],
                })
    if review_path:
        with open(review_path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(review[0]) if review else ["id"])
            writer.writeheader()
            writer.writerows(review)
    return table, review


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="folder holding <condition>/<split>.json")
    p.add_argument("--keys", type=Path, default=KEYS)
    p.add_argument("--review", type=Path, help="CSV of new key-correct answers to read")
    p.add_argument("--json", type=Path, help="write the full table as JSON")
    args = p.parse_args()
    table, review = analyze(args.root, load_keys(args.keys), args.review)
    for e in table:
        extra = "".join(f"  {k}={len(v)}" for k, v in e.items() if k.startswith(("new_", "lost_")))
        print(f"{e['condition']:44} {e['split']:28} {e['key_correct']:3}/{e['n_diagnostic']}{extra}")
    print(f"{len(review)} new key-correct answers vs bare to read by hand.")
    if args.json:
        args.json.write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    main()
