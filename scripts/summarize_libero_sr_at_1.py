#!/usr/bin/env python3
"""Aggregate held-out scores for the first registered candidate in the serial LIBERO campaign."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.libero_fair_campaign import HEX, TEST, checked_manifest, read, require, sha
from services.controller.storage import persist


SCHEMA = "libero_serial_heldout_sr_at_1_v1"


def first_candidate(receipt, folder):
    selection = receipt["selection"]
    candidates = selection["candidates"]
    require(isinstance(candidates, list) and 1 <= len(candidates) <= 3, "Invalid registration list")
    bundles = [candidate["bundle"] for candidate in candidates]
    digests = [candidate["sha256"] for candidate in candidates]
    require(all(isinstance(b, str) and b for b in bundles)
            and all(isinstance(d, str) and HEX.fullmatch(d) for d in digests)
            and len(set(bundles)) == len(set(digests)) == len(candidates), "Duplicate or invalid candidate")
    require(all(type(c["success_count"]) is int and 0 <= c["success_count"] <= 5 for c in candidates),
            "Invalid development scores")
    winner = max(candidates, key=lambda candidate: candidate["success_count"])
    require(receipt["bundle"] == selection["winner"] == winner["bundle"]
            and receipt["sha256"] == selection["sha256"] == winner["sha256"],
            "Development winner or registration order differs from the primary receipt")
    # The portable selection receipt keeps registration order. Cross-check the live ledger
    # as well when the operator's original session is available on this host.
    session = receipt.get("session")
    if session and (Path(session) / "state.json").is_file():
        state = read(Path(session) / "state.json")
        require(read(folder / "session.json")["session"] == session
                and state["fair_campaign"]["registration_order"] == bundles
                and all(state["bundles"][bid]["sha256"] == digest for bid, digest in zip(bundles, digests)),
                "Primary receipt differs from the registered session")
    return candidates[0]


def heldout_rows(receipt, ident, digest):
    require(receipt["id"] == ident and receipt["sha256"] == digest, "Condition or frozen SHA differs")
    require(receipt.get("status", "verified") == "verified", "Unverified result")
    rows = receipt["heldout"]
    require(isinstance(rows, list) and len(rows) == len(TEST), "Five held-out trials required")
    episodes = set()
    for seed, row in zip(TEST, rows):
        require(type(row["seed"]) is int and row["seed"] == seed, "Held-out seed order differs")
        passed = row["success"]
        require(type(passed) is bool and row["native_task_complete"] is passed,
                f"Missing or inconsistent native score at seed {seed}")
        if "outcome" in row:
            outcomes = ("success", "success_with_controller_error") if passed else ("unsuccessful", "controller_error")
            require(row["outcome"] in outcomes, f"Unverified outcome at seed {seed}")
        if "state_sha256" in row:
            require(isinstance(row["state_sha256"], str) and HEX.fullmatch(row["state_sha256"]),
                    f"Invalid initial-state fingerprint at seed {seed}")
        if "episode_id" in row:
            eid = row["episode_id"]
            require(isinstance(eid, str) and eid and eid not in episodes, "Invalid or repeated episode identity")
            episodes.add(eid)
    successes = sum(row["success"] for row in rows)
    for key, expected in (("success", successes), ("total", len(TEST))):
        if key in receipt:
            require(type(receipt[key]) is int and receipt[key] == expected, f"Wrong reported {key}")
    return rows


def summarize(campaign_root: Path, replay_root: Path) -> dict:
    campaign_root, replay_root = Path(campaign_root), Path(replay_root)
    require(replay_root.resolve() not in (campaign_root.resolve(), (campaign_root / "conditions").resolve()),
            "Replays must use a separate result directory")
    manifest_path = campaign_root / "manifest.json"
    manifest = checked_manifest(manifest_path)
    require(manifest["schema"] == 2 and manifest["protocol"]["heldout_seeds"] == TEST,
            "Expected the serial campaign with held-out seeds 1 through 5")
    manifest_sha = sha(manifest_path)
    binding = campaign_root / "manifest-binding.json"
    if binding.exists():
        require(read(binding)["sha256"] == manifest_sha, "Campaign manifest binding differs")
    pending, scores = [], []
    completed = 0
    for condition in manifest["conditions"]:
        ident = condition["id"]
        folder = campaign_root / "conditions" / ident
        path = folder / "result.json"
        if not path.exists():
            continue
        try:
            primary = read(path)
            require(primary["status"] == "verified", "Primary result is incomplete")
            candidate = first_candidate(primary, folder)
            original = heldout_rows(primary, ident, primary["sha256"])
            completed += 1
            rows, source = original, "primary"
            if candidate["sha256"] != primary["sha256"]:
                path = replay_root / ident / "result.json"
                if not path.exists():
                    pending.append(ident)
                    continue
                replay = read(path)
                rows = heldout_rows(replay, ident, candidate["sha256"])
                if "bundle" in replay:
                    require(replay["bundle"] == candidate["bundle"], "Replay uses another source bundle")
                for field in ("worker_image", "task", "perturbation"):
                    if field in replay:
                        require(field in primary and replay[field] == primary[field],
                                f"Replay differs from primary {field}")
                for previous, current in zip(original, rows):
                    if "state_sha256" in previous:
                        require(current.get("state_sha256") == previous["state_sha256"],
                                f"Replay initial state differs at seed {current['seed']}")
                source = "replay"
            scores.append(dict(id=ident, bundle=candidate["bundle"], sha256=candidate["sha256"], source=source,
                               success=sum(row["success"] for row in rows),
                               heldout=[dict(seed=row["seed"], success=row["success"]) for row in rows]))
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(f"{path}: {error}") from error
    successes = sum(record["success"] for record in scores)
    episodes = len(scores) * len(TEST)
    return dict(schema=SCHEMA, manifest_sha256=manifest_sha, total_conditions=len(manifest["conditions"]),
                completed_conditions=completed, covered_conditions=len(scores), pending_replays=pending,
                primary_conditions=sum(row["source"] == "primary" for row in scores),
                replay_conditions=sum(row["source"] == "replay" for row in scores),
                success=successes, episodes=episodes, success_rate=successes / episodes if episodes else None,
                conditions=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--replay-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Atomic JSON report (default: stdout)")
    args = parser.parse_args()
    try:
        report = summarize(args.campaign_root, args.replay_root)
        if args.output:
            require(not args.output.is_symlink()
                    and args.output.name not in ("result.json", "manifest.json", "manifest-binding.json"),
                    "Choose a separate summary output file")
            if args.output.exists():
                previous = read(args.output)
                require(isinstance(previous, dict) and previous.get("schema") == SCHEMA,
                        "Output would overwrite a file other than an SR@1 report")
            persist(args.output, report)
        else:
            print(json.dumps(report, indent=2))
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"SR@1: {error}\n")


if __name__ == "__main__":
    main()
