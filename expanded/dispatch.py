"""Dispatch the current private Kaggle study as its batch slots open."""

import argparse
import json
import re
import subprocess
import tarfile
import time
from pathlib import Path

from expanded.prepare import JOBS

FIRST_WAVE = {"atml-qwen3b-synthetic": 1, "atml-qwen7b-synthetic": 1}
BACKLOG = ["atml-qwen3b-tofu", "atml-qwen7b-tofu", "atml-smol-tofu",
           "atml-qwen3b-replication"]
TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCELED", "CANCEL_ACKNOWLEDGED", "ABORTED"}


def cli(executable, *args, timeout=40):
    try:
        result = subprocess.run([executable, "kernels", *args], capture_output=True,
                                text=True, timeout=timeout)
        return result.returncode, result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return 1, "Kaggle API request timed out."


def save(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(path)


def collect(executable, owner, job, version, out):
    directory = out / f"{job}-v{version}"
    directory.mkdir(exist_ok=True)
    ref = f"{owner}/{job}/{version}"
    code, log = cli(executable, "logs", ref)
    (directory / "kernel.log").write_text(log)
    code, response = cli(executable, "output", ref, "-q", "-p", str(directory),
                         "--file-pattern", r"metrics\.tar\.gz$", timeout=120)
    archive = directory / "metrics.tar.gz"
    if archive.is_file():
        with tarfile.open(archive) as pack:
            pack.extractall(directory / "results", filter="data")
    else:
        code, response = cli(executable, "output", ref, "-q", "-p", str(directory),
                             "--file-pattern", r"^(atml|stale-lora)/run/.*\.(json|csv)$", timeout=180)
    (directory / "download.log").write_text(response)
    return code == 0 and (archive.is_file() or any(directory.rglob("manifest.json")))


def dispatch(executable, owner, out, interval, backlog=BACKLOG, session_timeout=14400,
             slots=2, stale_after=7200):
    out.mkdir(parents=True, exist_ok=True)
    progress = out / "dispatch.json"
    state = json.loads(progress.read_text()) if progress.exists() else {
        "active": dict(FIRST_WAVE), "pending": list(backlog), "done": {},
        "observed": {}, "collect": {},
    }
    known = set(state["pending"]) | set(state["active"]) | set(state["collect"]) | set(state["done"])
    state["pending"] = [job for job in backlog if job in state["pending"] or job not in known] + [
        job for job in state["pending"] if job not in backlog
    ]
    queued_since = state.setdefault("queued_since", {})
    status_retry = state.setdefault("status_retry", {})
    accelerator = state.setdefault("accelerator", {})
    save(progress, state)
    while state["active"] or state["pending"] or state["collect"]:
        now = time.time()
        for job, version in list(state["active"].items()):
            retry = status_retry.get(job, {})
            if now < retry.get("after", 0):
                continue
            code, response = cli(executable, "status", f"{owner}/{job}")
            match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", response)
            if code or not match:
                failures = retry.get("failures", 0) + 1
                status_retry[job] = {"failures": failures,
                                     "after": now + min(900, interval * 2 ** min(failures - 1, 5))}
                print(f"{job}: status unavailable on attempt {failures} ({response.strip()})", flush=True)
                continue
            status_retry.pop(job, None)
            current = match[1]
            if current == "QUEUED":
                queued_since.setdefault(job, now)
            else:
                queued_since.pop(job, None)
            if state["observed"].get(job) != current:
                print(f"{job} v{version}: {current}", flush=True)
                state["observed"][job] = current
            if current in TERMINAL:
                del state["active"][job]
                state["collect"][job] = {"version": version, "status": current, "attempts": 0}
        stalled = sorted(job for job in state["active"]
                         if state["observed"].get(job) == "QUEUED"
                         and job not in status_retry
                         and now - queued_since.get(job, now) >= stale_after)
        if stalled != state.get("stalled", []):
            print(f"Stalled in Kaggle queue: {', '.join(stalled) or 'none'}", flush=True)
        state["stalled"] = stalled
        # Kaggle is authoritative on slot availability. A stalled status is
        # tracked separately and never causes a duplicate submission for that job.
        room = slots - (len(state["active"]) - len(stalled))
        within_admission_limit = len(state["active"]) < 3
        if state["pending"] and room > 0 and within_admission_limit and now >= state.get("next_push", 0):
            job = state["pending"][0]
            gpu = accelerator.get(job, "NvidiaTeslaT4")
            code, response = cli(executable, "push", "-p", f".kaggle-build/{job}",
                                 "--accelerator", gpu, "--timeout", str(session_timeout))
            match = re.search(r"Kernel version (\d+) successfully pushed", response)
            if code or not match:
                print(f"{job}: {response.strip()}", flush=True)
                state["next_push"] = now + (1800 if stalled else 300)
            else:
                version = int(match[1])
                state["active"][job] = version
                state["pending"].pop(0)
                state["observed"].pop(job, None)
                queued_since[job] = now
                state.pop("next_push", None)
                save(progress, state)
                print(f"{job} v{version}: submitted on {gpu}", flush=True)
        for job, result in list(state["collect"].items()):
            try:
                collected = collect(executable, owner, job, result["version"], out)
            except (OSError, tarfile.TarError) as exc:
                collected = False
                print(f"{job}: artifact collection failed ({exc})", flush=True)
            result["attempts"] += 1
            if collected or result["attempts"] >= 3 or result["status"] != "COMPLETE":
                state["done"][job] = {**result, "collected": collected}
                if result["status"] == "ERROR" and job in FIRST_WAVE and result["version"] == FIRST_WAVE[job]:
                    state["pending"].insert(0, job)
                del state["collect"][job]
                print(f"{job}: output collection success={collected}", flush=True)
        save(progress, state)
        if state["active"] or state["pending"] or state["collect"]:
            time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("--cli", default=".venv/bin/kaggle")
    parser.add_argument("--out", type=Path, default=Path("runs/expanded-cloud"))
    parser.add_argument("--interval", default=60, type=int)
    parser.add_argument("--session-timeout", type=int, default=14400)
    parser.add_argument("--saved-queue-only", action="store_true")
    parser.add_argument("--slots", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    assert (set(FIRST_WAVE) | set(BACKLOG)) <= set(JOBS)
    if args.saved_queue_only and not (args.out / "dispatch.json").is_file():
        parser.error("--saved-queue-only requires an existing dispatch.json")
    dispatch(str(Path(args.cli).resolve()), args.owner, args.out, args.interval,
             [] if args.saved_queue_only else BACKLOG, args.session_timeout, args.slots)


if __name__ == "__main__":
    main()
