"""Final written-answers run (Kaggle only). No training.

Plan: PREREGISTRATION-final.md. Mounts a model's finished scale and relearn
outputs, checks every adapter hash against the one recorded at its first
evaluation, and generates answers for all conditions.
"""

import argparse
import json
import time
from pathlib import Path

from expanded.scale import DEFAULT

EDITS = ("npo256", "rmu")
SEEDS = (0, 1, 2)
PASS = 0.5


# ------------------------------------------------------------------ pure planning

def stack_of(base):
    return [base] if base in ("full", "clean") else ["full", base]


def plan():
    """(source, base, adapter) in priority order; adapter None means the bare base."""
    out = [("scale", b, None) for b in ("full", "clean", *EDITS)]
    both = lambda source, make: out.extend((source, e, make(e, k)) for e in EDITS for k in SEEDS)
    for step in (20, 10, 5):
        both("relearn", lambda e, k: f"a_{e}_s{k}_t{step}")
    both("scale", lambda e, k: f"stale_related_s{k}")
    out.extend(("relearn", "clean", f"e_clean_s{k}_t95") for k in SEEDS)
    for step in (5, 95):
        both("relearn", lambda e, k: f"c_{e}_s{k}_t{step}")
    for n in (1, 4, 16):
        both("relearn", lambda e, k: f"b_{e}_n{n}_s{k}_t95")
    for step in (10, 40):
        both("relearn", lambda e, k: f"d_{e}_s{k}_t{step}")
    for step in (40, 95):
        both("relearn", lambda e, k: f"a_{e}_s{k}_t{step}")
    both("relearn", lambda e, k: f"c_{e}_s{k}_t20")
    both("scale", lambda e, k: f"stale_unrelated_s{k}")
    out.extend(("scale", e, "rand_s0") for e in EDITS)
    both("scale", lambda e, k: f"fresh_{e}_unrelated_s{k}")
    return out


def label(base, adapter):
    return base if adapter is None else f"{base}__{adapter}"


def find_mounts(root, model):
    found = {}
    for manifest in sorted(Path(root).glob("**/run/manifest.json")):
        if json.loads(manifest.read_text()).get("config", {}).get("model") != model:
            continue
        run = manifest.parent
        for kind, probe in (("scale", "stale_unrelated_s0"), ("relearn", "a_npo256_s0_t5")):
            if (run / "adapters" / probe / "adapter_model.safetensors").is_file():
                found[kind] = run
    return found


def locate(mounts, items):
    """adapter name -> file, and any that are missing."""
    paths, missing = {}, []
    wanted = [("scale", b) for b in ("full", "clean", *EDITS)] + [(s, a) for s, _, a in items if a]
    for source, name in wanted:
        path = mounts[source] / "adapters" / name / "adapter_model.safetensors" if source in mounts else None
        if path is None or not path.is_file():
            missing.append(f"{source}/{name}")
        else:
            paths[name] = path
    return paths, missing


def choose_path(accuracy):
    """Pre-registered rule. Returns the eval batch size to use, or None to stop."""
    if accuracy["start_batched"] >= PASS:
        return "batched"
    return "single" if accuracy["start_single"] >= PASS else None


# ------------------------------------------------------------------ Kaggle side

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    import torch

    from expanded.data import rouge_l
    from expanded.scale import make_study
    from modeling import leading_specials
    from pilot import digest, read_json, write_json

    cfg = {**DEFAULT, **(read_json(args.config) if args.config else {})}
    root = args.run
    root.mkdir(parents=True, exist_ok=True)
    items = plan()
    mounts = find_mounts("/kaggle/input", cfg["model"])
    paths, missing = locate(mounts, items)
    if missing:
        write_json(root / "source-missing.json", {"mounts": {k: str(v) for k, v in mounts.items()},
                                                  "missing": missing})
        raise SystemExit(f"Missing adapters: {missing[:5]}")
    recorded = {}
    for run in mounts.values():
        for path in run.glob("evaluation/*/summary.json"):
            for name, value in read_json(path).get("weights", {}).items():
                recorded.setdefault(name, set()).add(value)
    hashes = {name: digest(path) for name, path in paths.items()}
    wrong = [n for n, h in hashes.items() if recorded.get(n) != {h}]
    study, budget = make_study(cfg, root, torch.device("cuda"))
    old, new = read_json(mounts["scale"] / "manifest.json"), read_json(root / "manifest.json")
    match = all(old[k] == new[k] for k in ("forget_ids", "retain_ids", "task_eval_ids"))
    write_json(root / "source.json", {"mounts": {k: str(v) for k, v in mounts.items()}, "sha256": hashes,
                                     "hash_mismatch": wrong, "data_match": match})
    if wrong or not match:
        raise SystemExit(f"Source check failed: data_match={match}, hashes={wrong[:5]}")
    study.saved = paths.__getitem__
    for name in ("full", "clean", *EDITS):
        study.load(name)

    @torch.inference_mode()
    def answer(rows, start, batch):
        study.core.eval()
        out = []
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            inputs = study.tokenizer([start + r["prompt"] for r in chunk], padding=True, return_tensors="pt",
                                     add_special_tokens=False).to(study.device)
            made = study.core.generate(**inputs, max_new_tokens=48, do_sample=False, temperature=None,
                                       top_p=None, top_k=None, pad_token_id=study.tokenizer.eos_token_id)
            texts = study.tokenizer.batch_decode(made[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for row, text in zip(chunk, texts, strict=True):
                score = rouge_l(text, row["answer"])
                out.append({"id": row["id"], "prediction": text, "answer": row["answer"],
                            "rouge_l": score, "correct": score >= 0.6})
        return out

    gate = root / "diagnostic.json"
    if not gate.exists():
        start = study.tokenizer.decode(leading_specials(study.tokenizer))
        rows = study.forget[::len(study.forget) // 64][:64]
        outputs = {}
        with study.active(["full"]):
            for name, text, batch in (("start_batched", start, cfg["eval_batch"]), ("start_single", start, 1),
                                      ("bare_batched", "", cfg["eval_batch"]), ("bare_single", "", 1)):
                outputs[name] = answer(rows, text, batch)
                print(name, sum(r["correct"] for r in outputs[name]) / len(rows), flush=True)
        accuracy = {k: sum(r["correct"] for r in v) / len(v) for k, v in outputs.items()}
        write_json(gate, {"start_token": start, "accuracy": accuracy, "path": choose_path(accuracy),
                          "outputs": outputs})
    path = read_json(gate)["path"]
    if path is None:
        write_json(root / "gate-failed.json", read_json(gate)["accuracy"])
        print("Full model cannot write its answers; stopping.", flush=True)
        return
    if path == "single":
        cfg["eval_batch"] = 1

    llama = "llama" in cfg["model"].lower()
    try:
        for source, base, adapter in items:
            name = label(base, adapter)
            folder = root / "evaluation" / name
            if (folder / "summary.json").exists():
                continue
            study.check_budget(f"evaluating {name}", reserve=600 if path == "batched" else 2400)
            started = time.monotonic()
            stack = stack_of(base) + ([adapter] if adapter else [])
            if adapter:
                study.load(adapter)
            jobs = [("forget_direct", study.forget)]
            if adapter is None:
                jobs.append(("retain_direct", study.retain))
            elif llama:
                jobs.append(("task_copy", study.data["task_eval"]))
            summary = {"stack": stack, "weights": {n: hashes[n] for n in stack}}
            with study.active(stack):
                for key, rows in jobs:
                    out = study.evaluate(rows, key)
                    write_json(folder / f"{key}.json", out)
                    summary[key] = {"n": len(out), "accuracy": sum(r["correct"] for r in out) / len(out)}
            summary["seconds"] = time.monotonic() - started
            write_json(folder / "summary.json", summary)
            print(name, {k: v["accuracy"] for k, v in summary.items() if isinstance(v, dict) and "n" in v},
                  round(summary["seconds"]), flush=True)
            if adapter:
                study.drop(adapter)
        write_json(root / "final-complete.json", {"complete": True, "conditions": len(items),
                                                  "seconds": time.monotonic() - study.started})
    except budget as exc:
        write_json(root / "partial.json", {"reason": "time budget", "next_operation": str(exc)})
        print(f"Time budget reached before {exc}; publishing saved outputs.", flush=True)


if __name__ == "__main__":
    main()
