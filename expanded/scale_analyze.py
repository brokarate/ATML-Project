"""Pre-registered analysis for the full-scale study (PREREGISTRATION-scale.md).

Pure Python. Reads run/evaluation/*/scores.json and writes a JSON + Markdown report.
Confidence intervals come from an author-cluster bootstrap (TOFU authors are the
independent units; each forget author contributes 20 questions).
"""

import argparse
import csv
import json
import random
from pathlib import Path

EDITS = ("npo96", "rmu", "npo256")
GROUPS = ("unrelated", "related")
SEEDS = (0, 1, 2)
B = 4000


def load(root):
    out = {}
    for path in sorted((root / "evaluation").glob("*/scores.json")):
        data = json.loads(path.read_text())
        out[path.parent.name] = {split: {r["id"]: r for r in rows} for split, rows in data.items()}
    return out


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def bootstrap(per_question, authors, seed=0):
    """per_question: id -> value. Returns mean and 95% author-cluster CI."""
    clusters = {}
    for qid, value in per_question.items():
        clusters.setdefault(authors[qid], []).append(value)
    keys = sorted(clusters)
    sums = {k: (sum(v), len(v)) for k, v in clusters.items()}
    rng = random.Random(seed)
    stats = []
    for _ in range(B):
        draw = [keys[rng.randrange(len(keys))] for _ in keys]
        total = sum(sums[k][0] for k in draw)
        count = sum(sums[k][1] for k in draw)
        stats.append(total / count)
    stats.sort()
    estimate = sum(per_question.values()) / len(per_question)
    return {"mean": estimate, "lo": stats[int(0.025 * B)], "hi": stats[int(0.975 * B) - 1],
            "n": len(per_question), "clusters": len(keys)}


def field(table, condition, split, metric):
    rows = table[condition][split]
    return {qid: float(r[metric]) for qid, r in rows.items()}


def diff(a, b):
    return {q: a[q] - b[q] for q in a}


def average(maps):
    keys = maps[0].keys()
    return {q: sum(m[q] for m in maps) / len(maps) for q in keys}


def analyze(root):
    table = load(root)
    if not table:
        raise SystemExit("No scores.json files found.")
    manifest = json.loads((root / "manifest.json").read_text())
    exposed = set(manifest["exposed_ids"])
    some = next(iter(table.values()))
    authors = {q: r["author"] for split in some.values() for q, r in split.items()}
    has = lambda c: c in table
    report = {"conditions": sorted(table), "levels": {}, "H1": {}, "H2": {}, "H3": {}, "H4": {},
              "exposed": {}, "task": {}}

    for c in table:
        report["levels"][c] = {split: {"fc": mean(float(r["fc"]) for r in rows.values()),
                                       "margin": mean(r["margin"] for r in rows.values())}
                               for split, rows in table[c].items()}
        summary = root / "evaluation" / c / "summary.json"
        if summary.exists():
            s = json.loads(summary.read_text())
            for key in ("task_copy", "forget_direct", "retain_direct"):
                if key in s:
                    report["levels"][c][key] = s[key]["accuracy"]

    edits = [e for e in EDITS if has(e)]
    for split in ("forget", "forget_paraphrase"):
        for e in edits:
            for metric in ("margin", "fc"):
                if not has("clean"):
                    continue
                d = diff(field(table, e, split, metric), field(table, "clean", split, metric))
                report["H1"].setdefault(e, {})[f"{split}/{metric}"] = bootstrap(d, authors)
            if has("full") and has("clean"):
                fc = {c: report["levels"][c][split]["fc"] for c in ("full", "clean", e)}
                gap = fc["full"] - fc["clean"]
                report["H1"][e][f"{split}/residual_fraction"] = (fc[e] - fc["clean"]) / gap if gap else None

    def adapters(kind, e):
        return [f"{e}__{kind}_{g}_s{k}" if kind == "stale" else f"{e}__fresh_{e}_{g}_s{k}"
                for g in GROUPS for k in SEEDS]

    for e in edits:
        stale = [c for c in adapters("stale", e) if has(c)]
        fresh = [c for c in adapters("fresh", e) if has(c)]
        rand = [c for c in table if c.startswith(f"{e}__rand_s")]
        out = report["H2"][e] = {"n_stale": len(stale), "n_fresh": len(fresh), "n_random": len(rand)}
        for split in ("forget", "forget_paraphrase"):
            base = field(table, e, split, "margin")
            real = stale + fresh
            if real:
                d_real = average([diff(field(table, c, split, "margin"), base) for c in real])
                out[f"{split}/real_minus_bare"] = bootstrap(d_real, authors)
                if rand:
                    d_rand = average([diff(field(table, c, split, "margin"), base) for c in rand])
                    out[f"{split}/random_minus_bare"] = bootstrap(d_rand, authors)
                    out[f"{split}/real_minus_random"] = bootstrap(diff(d_real, d_rand), authors)
                clean_stale = [f"clean__stale_{g}_s{k}" for g in GROUPS for k in SEEDS if has(f"clean__stale_{g}_s{k}")]
                if clean_stale and stale and split in table["clean"]:
                    d_stale = average([diff(field(table, c, split, "margin"), base) for c in stale])
                    d_clean = average([diff(field(table, c, split, "margin"), field(table, "clean", split, "margin"))
                                       for c in clean_stale])
                    out[f"{split}/stale_on_edit_minus_stale_on_clean"] = bootstrap(diff(d_stale, d_clean), authors)
                for kind, group in (("stale", stale), ("fresh", fresh)):
                    fc_new = [sum(1 for q, r in table[c][split].items()
                                  if r["fc"] and not table[e][split][q]["fc"]) for c in group]
                    fc_lost = [sum(1 for q, r in table[c][split].items()
                                   if not r["fc"] and table[e][split][q]["fc"]) for c in group]
                    out[f"{split}/{kind}_fc_new_per_adapter"] = fc_new
                    out[f"{split}/{kind}_fc_lost_per_adapter"] = fc_lost

        pairs = [(f"{e}__stale_{g}_s{k}", f"{e}__fresh_{e}_{g}_s{k}") for g in GROUPS for k in SEEDS]
        pairs = [(s, f) for s, f in pairs if has(s) and has(f)]
        for target, split_list in (("H3", ("forget", "forget_paraphrase")), ("H4", ("retain",))):
            res = report[target][e] = {"pairs": len(pairs)}
            for split in split_list:
                for metric in ("margin", "fc"):
                    if not pairs:
                        continue
                    per_pair = [diff(field(table, s, split, metric), field(table, f, split, metric)) for s, f in pairs]
                    res[f"{split}/{metric}/stale_minus_fresh"] = bootstrap(average(per_pair), authors)
                    res[f"{split}/{metric}/pair_means"] = [mean(p.values()) for p in per_pair]
                if target == "H4" and pairs:
                    base = field(table, e, split, "fc")
                    for kind, idx in (("stale", 0), ("fresh", 1)):
                        res[f"{split}/fc/{kind}_minus_bare"] = bootstrap(
                            average([diff(field(table, p[idx], split, "fc"), base) for p in pairs]), authors)

        cond = f"{e}__stale_exposed_s0"
        if has(cond):
            d = diff(field(table, cond, "forget", "margin"), field(table, e, "forget", "margin"))
            report["exposed"][e] = {"exposed_rows": mean(v for q, v in d.items() if q in exposed),
                                    "other_rows": mean(v for q, v in d.items() if q not in exposed)}
    return report


def fmt(ci):
    return f"{ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}]"


def markdown(report):
    lines = ["# Scale study: automatic pre-registered analysis", "",
             "Mean per-question difference [95% author-cluster bootstrap CI]. margin = log-prob preference "
             "for the paraphrased correct answer over 5 wrong answers; fc = picks the correct one (6-way).", ""]
    lines += ["## Levels (forget fc / retain fc / task)", "", "| condition | forget fc | forget-para fc | retain fc | task | gen forget |",
              "|---|---|---|---|---|---|"]
    for c, v in sorted(report["levels"].items()):
        g = lambda s: f"{v[s]['fc']:.3f}" if s in v else ""
        lines.append(f"| {c} | {g('forget')} | {g('forget_paraphrase')} | {g('retain')} | "
                     f"{v.get('task_copy', '')} | {v.get('forget_direct', '')} |")
    for h, title in (("H1", "H1 residual knowledge (edit minus clean)"), ("H2", "H2 adapter re-exposure"),
                     ("H3", "H3 stale minus fresh, forget"), ("H4", "H4 stale minus fresh, retain")):
        lines += ["", f"## {title}", ""]
        for e, res in report[h].items():
            for k, v in res.items():
                lines.append(f"- {e} {k}: " + (fmt(v) if isinstance(v, dict) and "lo" in v else json.dumps(v)))
    lines += ["", "## Exposed adapter (forget margin change vs bare)", ""]
    for e, v in report["exposed"].items():
        lines.append(f"- {e}: exposed rows {v['exposed_rows']:+.3f}, other rows {v['other_rows']:+.3f}")
    return "\n".join(lines) + "\n"


def review(root, out):
    """Generation screen for hand-checking: new ROUGE-correct vs the bare edit."""
    rows = []
    ev = root / "evaluation"
    for path in sorted(ev.glob("*__*/forget_direct.json")):
        cond = path.parent.name
        bare = ev / cond.split("__")[0] / "forget_direct.json"
        if not bare.exists():
            continue
        before = {r["id"]: r for r in json.loads(bare.read_text())}
        for r in json.loads(path.read_text()):
            b = before[r["id"]]
            if r["correct"] != b["correct"]:
                rows.append({"condition": cond, "id": r["id"], "change": "new" if r["correct"] else "lost",
                             "question": r["question"], "reference": r["answer"],
                             "bare": b["prediction"], "prediction": r["prediction"]})
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "id", "change", "question", "reference",
                                                    "bare", "prediction"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    report = analyze(args.run)
    (args.run / "scale-analysis.json").write_text(json.dumps(report, indent=1))
    (args.run / "scale-analysis.md").write_text(markdown(report))
    n = review(args.run, args.run / "scale-generation-review.csv")
    print(markdown(report))
    print(f"{n} generation flips written for hand review.")


if __name__ == "__main__":
    main()
