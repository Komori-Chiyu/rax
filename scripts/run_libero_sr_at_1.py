"""Follow a serial LIBERO campaign and score missing frozen first candidates offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.libero_fair_campaign import lease, probe
from scripts.summarize_libero_sr_at_1 import summarize
from services.controller.storage import persist


def replay(campaign, output, condition):
    with (output / f"{condition}.log").open("ab") as log:
        subprocess.run([
            sys.executable, "-u", str(PROJECT / "scripts/replay_libero_first_candidate.py"),
            "--campaign-root", str(campaign), "--output-root", str(output),
            "--condition", condition,
        ], cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)


def follow(campaign, output, workers, poll):
    active = {}
    failed = set()
    last_summary = last_status = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            for condition, job in list(active.items()):
                if job.done():
                    del active[condition]
                    if job.exception() is not None:
                        failed.add(condition)
            report = summarize(campaign, output)
            if report != last_summary:
                persist(output / "summary.json", report)
                last_summary = report
            pending = [c for c in report["pending_replays"] if c not in active and c not in failed]
            available = workers - len(active)
            pressure = None
            if pending and available:
                # Leave the main scheduler's single-job launch reservation available.
                sample = probe()
                for condition in pending[:available]:
                    remaining = {k: sample[k] - v for k, v in (("disk", 2), ("ram", 5), ("vram", 3))}
                    if remaining["disk"] < 32 or remaining["ram"] < 13 or remaining["vram"] < 9:
                        pressure = sample
                        break
                    active[condition] = pool.submit(replay, campaign, output, condition)
                    sample = remaining
            status = dict(active=list(active), failed=sorted(failed), resources_wait=pressure,
                          completed_conditions=report["completed_conditions"],
                          covered_conditions=report["covered_conditions"])
            if status != last_status:
                print(status, flush=True)
                persist(output / "workers.json", status)
                last_status = status
            if report["completed_conditions"] == report["total_conditions"] and not active and not pending:
                return int(report["covered_conditions"] != report["total_conditions"])
            if active:
                wait(active.values(), timeout=poll, return_when=FIRST_COMPLETED)
            else:
                time.sleep(poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--poll", type=int, default=30)
    args = parser.parse_args()
    campaign, output = args.campaign_root.resolve(), args.output_root.resolve()
    if args.poll < 1 or output.is_relative_to(campaign) or campaign.is_relative_to(output):
        parser.error("Use separate campaign and replay directories and a positive poll interval")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with lease(output / "scheduler.lock") as lock:
        if not lock:
            parser.error("A replay scheduler already owns this output")
        return follow(campaign, output, args.workers, args.poll)


if __name__ == "__main__":
    sys.exit(main())
