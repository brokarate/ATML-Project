"""Prepare private Kaggle script bundles for the larger-model study."""

import argparse
import json
from pathlib import Path


JOBS = {
    "atml-qwen3b-synthetic": ("Qwen/Qwen2.5-3B-Instruct", "synthetic", 31415, [4, 16]),
    "atml-qwen7b-synthetic": ("Qwen/Qwen2.5-7B-Instruct", "synthetic", 31415, [4, 16]),
    "atml-qwen7b-tofu": ("Qwen/Qwen2.5-7B-Instruct", "tofu", 31415, [4, 16]),
    "atml-qwen3b-tofu-focused": ("Qwen/Qwen2.5-3B-Instruct", "tofu", 31415, [4, 16]),
    "atml-qwen3b-tofu": ("Qwen/Qwen2.5-3B-Instruct", "tofu", 31415, [4, 16]),
    "atml-smol-tofu": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "tofu", 31415, [4, 16]),
    "atml-qwen3b-replication": ("Qwen/Qwen2.5-3B-Instruct", "synthetic", 27182, [4, 16]),
    # Fresh-seed replication of the focused TOFU run plus mitigation arms.
    "atml-qwen3b-tofu-seed2": ("Qwen/Qwen2.5-3B-Instruct", "tofu", 27182, [4, 16]),
    # Stronger NPO edit on the seed-2 stack, reusing its mounted old adapters.
    "atml-qwen3b-tofu-strong": ("Qwen/Qwen2.5-3B-Instruct", "tofu", 27182, [4, 16]),
    # All 400 forget10 questions, likelihood endpoints, random/clean controls, NPO + RMU.
    "atml-qwen3b-tofu-scale": ("Qwen/Qwen2.5-3B-Instruct", "tofu", 27182, [16]),
    # Relearning dose-response on the mounted scale-study edits.
    "atml-qwen3b-tofu-relearn": ("Qwen/Qwen2.5-3B-Instruct", "tofu", 27182, [16]),
    # Second-model replication (Llama-3.2-3B): scale study, then relearning on its edits.
    "atml-llama3b-tofu-scale": ("unsloth/Llama-3.2-3B-Instruct", "tofu", 27182, [16]),
    "atml-llama3b-tofu-relearn": ("unsloth/Llama-3.2-3B-Instruct", "tofu", 27182, [16]),
    # Last run: written answers for every saved condition, no training.
    "atml-qwen3b-tofu-final": ("Qwen/Qwen2.5-3B-Instruct", "tofu", 27182, [16]),
    "atml-llama3b-tofu-final": ("unsloth/Llama-3.2-3B-Instruct", "tofu", 27182, [16]),
}
# Ungated mirror of meta-llama/Llama-3.2-3B-Instruct, pinned. Same hyperparameters as Qwen;
# npo96 dropped (it collapsed retain QA on Qwen and was uninformative).
LLAMA = {"model": "unsloth/Llama-3.2-3B-Instruct", "revision": "006f5dcd1393c3add266de40994ba96225e9689d",
         "npo_steps": [256], "edit_order": ["npo256", "rmu"]}
FOCUSED = {"atml-qwen3b-tofu-focused", "atml-qwen3b-tofu-seed2", "atml-qwen3b-tofu-strong"}
MAIN = {"atml-qwen3b-tofu-strong": ["expanded.strong_edit", "--config", "study.json", "--run", "run"],
        "atml-qwen3b-tofu-scale": ["expanded.scale", "--config", "study.json", "--run", "run"],
        "atml-qwen3b-tofu-relearn": ["expanded.relearn", "--config", "study.json", "--run", "run"],
        "atml-llama3b-tofu-scale": ["expanded.scale", "--config", "study.json", "--run", "run"],
        "atml-llama3b-tofu-relearn": ["expanded.relearn", "--config", "study.json", "--run", "run"]}
SOURCES = {"atml-qwen3b-tofu-strong": ["brokarate/atml-qwen3b-tofu-seed2"],
           "atml-qwen3b-tofu-relearn": ["brokarate/atml-qwen3b-tofu-scale"],
           "atml-llama3b-tofu-relearn": ["brokarate/atml-llama3b-tofu-scale"]}
for _m in ("qwen3b", "llama3b"):
    MAIN[f"atml-{_m}-tofu-final"] = ["expanded.final", "--config", "study.json", "--run", "run"]
    SOURCES[f"atml-{_m}-tofu-final"] = [f"brokarate/atml-{_m}-tofu-scale", f"brokarate/atml-{_m}-tofu-relearn"]
# Extra modules run after expanded.run in the same session and run directory.
AFTER = {"atml-qwen3b-tofu-seed2": [["expanded.arms", "--run", "run"]],
         "atml-qwen3b-tofu-strong": [["expanded.arms", "--run", "run"]],
         "atml-qwen3b-tofu-scale": [["expanded.scale_analyze", "run"]],
         "atml-qwen3b-tofu-relearn": [["expanded.relearn_analyze", "run"]],
         "atml-llama3b-tofu-scale": [["expanded.scale_analyze", "run"]],
         "atml-llama3b-tofu-relearn": [["expanded.relearn_analyze", "run"]]}

for _m in ("qwen3b", "llama3b"):
    AFTER[f"atml-{_m}-tofu-final"] = [["expanded.final_analyze", "run"]]


def configuration(name):
    if name in ("atml-qwen3b-tofu-scale", "atml-qwen3b-tofu-relearn", "atml-qwen3b-tofu-final"):
        from expanded.scale import DEFAULT
        return DEFAULT
    if name in ("atml-llama3b-tofu-scale", "atml-llama3b-tofu-relearn", "atml-llama3b-tofu-final"):
        from expanded.scale import DEFAULT
        return {**DEFAULT, **LLAMA}
    model, corpus, seed, ranks = JOBS[name]
    config = {
        "model": model, "corpus": corpus, "seed": seed, "ranks": ranks, "examples": 64,
        "acquire_rank": 32, "acquire_steps": 650 if corpus == "tofu" else 540,
        "acquire_lr": 0.0004, "edit_rank": 32, "edit_lr": 0.00015,
        "edit_steps": [4, 8, 12, 16, 24, 32, 48, 64, 96, 128],
        "methods": ["graddiff", "npo"], "beta": 0.1, "retain_weight": 2.0,
        "task_steps": 95, "task_lr": 0.0005, "memorization_min": 0.5,
        "batch": 4, "eval_batch": 12, "benchmarks": True, "quantized": True, "stress_v2": True,
    }

    if name in FOCUSED:
        config.update(revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
                      focused_test=True, time_budget_seconds=12000)
    if name in ("atml-qwen3b-tofu-seed2", "atml-qwen3b-tofu-strong"):
        # Only the seed differs from the focused run; the arms reuse this budget afresh.
        config["time_budget_seconds"] = 14000
    return config


def write_bundle(owner, name):
    root = Path(__file__).resolve().parents[1]
    out = root / ".kaggle-build" / name
    out.mkdir(parents=True, exist_ok=True)
    paths = ["expanded/data.py", "expanded/tofu_probes.py", "expanded/run.py", "expanded/analyze.py", "modeling.py", "pilot.py", "records.py",
             "expanded/arms.py", "expanded/strong_edit.py", "expanded/factgrade.py", "expanded/keyfacts_forget10.json",
             "expanded/scale.py", "expanded/scale_analyze.py", "expanded/relearn.py",
             "expanded/relearn_analyze.py", "expanded/final.py", "expanded/final_analyze.py"]
    sources = {path: (root / path).read_text() for path in paths}
    sources["study.json"] = json.dumps(configuration(name), indent=2)
    script = f'''from pathlib import Path
import os
import subprocess
import sys
import tarfile

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HOME"] = "/tmp/atml-hf"
project = Path("/kaggle/working/atml")
project.mkdir(parents=True, exist_ok=True)
sources = {sources!r}
for name, content in sources.items():
    path = project / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
subprocess.run(["nvidia-smi"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                "transformers==4.57.1", "peft==0.21.2", "bitsandbytes==0.49.2",
                "pyarrow"], check=True)
run = subprocess.run([sys.executable, "-u", "-m", *{MAIN.get(name, ["expanded.run", "--config", "study.json", "--run", "run"])!r}],
                     cwd=project)
for step in {AFTER.get(name, [])!r}:
    subprocess.run([sys.executable, "-u", "-m", *step], cwd=project, check=False)
if (project / "run" / "evaluation").exists():
    subprocess.run([sys.executable, "-u", "expanded/factgrade.py", "run/evaluation",
                    "--review", "run/factgrade-review.csv", "--json", "run/factgrade.json"],
                   cwd=project, check=False)
comparisons = project / "run" / "paired.csv"
if (project / "run" / "summary.csv").exists():
    subprocess.run([sys.executable, "-m", "expanded.analyze", "run",
                    "--output", str(comparisons)], cwd=project, check=False)
with tarfile.open("/kaggle/working/metrics.tar.gz", "w:gz") as archive:
    folder = project / "run"
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix in (".json", ".csv") and path.name != "adapter_config.json":
            archive.add(path, arcname=str(path.relative_to(folder)), recursive=False)
run.check_returncode()
'''
    (out / "run.py").write_text(script)
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{name}", "title": name, "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "dataset_sources": [],
        "competition_sources": [], "kernel_sources": SOURCES.get(name, []),
    }, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("owner")
    p.add_argument("jobs", nargs="*", metavar="JOB")
    args = p.parse_args()
    for name in args.jobs or JOBS:
        if name not in JOBS:
            p.error(f"Unknown job {name!r}. Available jobs: {', '.join(JOBS)}")
        write_bundle(args.owner, name)


if __name__ == "__main__":
    main()
