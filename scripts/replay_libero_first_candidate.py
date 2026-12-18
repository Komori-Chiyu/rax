#!/usr/bin/env python3
"""Operator-only held-out evaluation of the first frozen serial LIBERO candidate."""
import argparse
import fcntl
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import signal
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts import libero_fair_campaign as campaign
from services.controller.backend import make_backend
from services.controller.config import Configuration
from services.controller.fair_campaign import trial_outcome
from services.controller.storage import persist, verify
from services.controller.supervisor import Supervisor
from services.scoring import episode_score


def source_inputs(study, condition_id):
    path = study / "manifest.json"
    manifest = campaign.checked_manifest(path)
    campaign.require(manifest["schema"] == 2 and campaign.read(study / "manifest-binding.json")
                     == {"sha256": campaign.sha(path)}, "Serial study manifest binding changed")
    condition = next((row for row in manifest["conditions"] if row["id"] == condition_id), None)
    campaign.require(condition is not None, "Unknown serial condition")
    folder = campaign.condition_folder(study, condition)
    saved = campaign.read(folder / "result.json")
    primary = campaign.checked_result(folder, condition)
    campaign.require(primary == saved, "Primary result disagrees with original native evidence")
    source = Path(primary["session"])
    state = campaign.read(source / "state.json")
    first = primary["selection"]["candidates"][0]
    original_bundle = state["fair_campaign"]["registration_order"][0]
    campaign.require(first["bundle"] == original_bundle
                     and first["sha256"] == state["bundles"][original_bundle]["sha256"]
                     and [row["seed"] for row in first["trials"]] == campaign.DEV,
                     "First registration or its development evidence differs")
    return condition, source, state, primary, first


def configure_simulator(primary):
    sim = campaign.read(PROJECT / "runtime/fair-smoke/simulator-env.json")
    campaign.require(set(sim) == {"LIBERO_PRO_SOURCE", "LIBERO_PRO_PYTHON", "LIBERO_PRO_DATA"},
                     "Unexpected simulator configuration")
    sim["LIBERO_PRO_DATA"] = str((PROJECT / "runtime/libero-pro").resolve())
    campaign.require(all(Path(path).exists() for path in sim.values()), "Original simulator unavailable")
    campaign.require(Path(sys.prefix).resolve() == (PROJECT / "runtime/envs/host").resolve(),
                     "Run with runtime/envs/host/bin/python to preserve the controller environment")
    image = primary["worker_image"]
    campaign.require(re.fullmatch(r"sha256:[0-9a-f]{64}", image), "Docker image is unpinned")
    os.environ.update(**sim, RAX_SAM3_ENDPOINT=campaign.SAM3, RAX_WORKER_IMAGE=image)
    return dict(**sim, sam3=campaign.SAM3, docker_image=image)


def read_replay(session, condition, primary, identity):
    state = campaign.read(session / "state.json")
    batch = state.get("formal_batch") or {}
    selected = state.get("submission") or {}
    bundle = selected.get("bundle")
    campaign.require(batch.get("status") == "completed" and batch.get("completed_episodes") == 5
                     and batch.get("episode_count") == 5 and state.get("active") is None
                     and state["formal_reserved"] and selected.get("selection") == identity
                     and batch["sha256"] == selected["sha256"] == identity["sha256"]
                     and batch["bundle"] == bundle and batch["error_count"] == 0
                     and not batch.get("infrastructure_error_count"), "Incomplete or invalid offline batch")
    manifest = state["bundles"][bundle]
    verify(session / "bundles" / manifest["directory"], manifest)
    campaign.require(manifest["sha256"] == identity["sha256"], "Offline frozen bytes changed")
    rows = state["results"]
    campaign.require(len(rows) == 5 and [r["formal_episode_index"] for r in rows] == campaign.TEST,
                     "Missing, repeated, or reordered held-out trial")
    paths = {}
    for path in (session / "native/results").glob("*/sim/reset.json"):
        reset = campaign.read(path)
        eid = reset["episode_id"]
        campaign.require(eid not in paths, "Duplicate native episode identity")
        paths[eid] = (path.parent, reset)
    campaign.require(len(paths) == 5 and len({r["episode_id"] for r in rows}) == 5,
                     "Native reset coverage differs")
    heldout = []
    for row, reference in zip(rows, primary["heldout"]):
        eid, seed = row["episode_id"], reference["seed"]
        sim, reset = paths[eid]
        op, summary, outcome = (campaign.read(sim / name) for name in
                                ("operator_state.json", "summary.json", "evaluation_outcome.json"))
        score = row["task_complete"]
        ev = row["evaluation"]
        disposition = trial_outcome(row)
        campaign.require(
            (row["mode"], row["bundle"], row["sha256"], row["worker_image"], row["layout_id"], row["eval_seed"])
            == ("formal", bundle, identity["sha256"], primary["worker_image"], seed, condition["formal_collection"])
            and (reset["task"], reset["layout_id"], reset["collection"], reset["native_step_limit"])
            == (condition["task"], seed, condition["formal_collection"], 2000)
            and reset["layout"]["state_sha256"] == reference["state_sha256"]
            and (op["episode_mode"], op["collection"], op["layout_id"]) == ("formal", condition["formal_collection"], seed)
            and op["episode_id"] == summary["episode_id"] == ev["episode_id"] == eid
            and ev["step_id"] == op["step_id"] == summary["step_id"] == outcome["native_control_steps"]
            and type(score) is bool and ev["task_complete"] is op["reward"]["native_success"] is summary["success"] is score
            and outcome["valid_for_score"] is True and not outcome["invalid_reason"]
            and outcome["native_score"] == episode_score(sim, eid)["score"] == int(score)
            and disposition == row["fair_outcome"] and disposition != "infrastructure_error"
            and row["formal_outcome"] == ("success" if score else "unsuccessful"), f"Invalid native trial at seed {seed}")
        heldout.append(dict(seed=seed, success=score, native_task_complete=score, outcome=disposition,
                            steps=op["step_id"], episode_id=eid, state_sha256=reference["state_sha256"]))
    campaign.require(batch["success_count"] == sum(r["success"] for r in heldout), "Native total differs")
    return heldout


def start_replay(session, condition, source, original, identity, environment):
    cfg = Configuration.from_dict(original["configuration"])
    config = replace(cfg, root=session)
    campaign.require(config.formal_workers == 1 and config.formal_episodes == 5 and config.formal_seed == 1
                     and config.formal_collection == condition["formal_collection"] and config.formal.wall_seconds is None
                     and config.sam3 and not config.external_perception and not config.agent_formal,
                     "Original held-out configuration differs")
    session.mkdir(mode=0o700, exist_ok=False)
    persist(session / "offline-operator.json", dict(selection=identity, environment=environment))
    supervisor = Supervisor(config, lambda: make_backend(config))
    try:
        # This is only the mount DESTINATION inside Docker. Host sources are the new
        # scaffold, imported frozen bytes and current private replay's frames.
        supervisor.agent_workspace = source / "agent-workspace"
        manifest = original["bundles"][identity["bundle"]]
        copied_id, copied = supervisor.register(source / "bundles" / manifest["directory"],
                                                workspace_path=manifest["workspace_path"])
        campaign.require(copied["sha256"] == identity["sha256"], "Imported frozen code identity differs")
        supervisor.runner_factory(config.formal).preflight()
        # Ordinary submit() selects the best candidate. This independent diagnostic
        # selects registration #1; give the native formal engine that explicit,
        # auditable receipt without manufacturing a primary development victory.
        supervisor.state["submission"] = dict(bundle=copied_id, sha256=copied["sha256"], selection=identity)
        supervisor.state["formal_reserved"] = True
        supervisor._save()
        supervisor._formal_batch(copied_id, copied, driver="bundle")
    finally:
        supervisor.close()


def run(study, output, condition_id):
    runtime = (PROJECT / "runtime").resolve()
    os.environ["RAX_ARTIFACT_ROOT"] = str(runtime)
    output = output.absolute()
    campaign.require(output.parent.resolve() == runtime and not output.is_symlink()
                     and output.resolve() != study and output.name not in
                     {"auto-research", "envs", "agent-backends", "libero-pro", "fair-smoke", "xdg-runtime"},
                     "Use an independent output directory directly under this deployment's runtime/")
    output = output.resolve()
    condition, source, state, primary, first = source_inputs(study, condition_id)
    output.mkdir(mode=0o700, exist_ok=True)
    binding = {"study": str(study), "manifest_sha256": campaign.sha(study / "manifest.json"),
               "protocol": "libero-first-candidate-offline-v1"}
    # Concurrent conditions share this binding, but never wait on each other's replay.
    marker = output / "first-candidate-study.json"
    with (output / ".init.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not marker.exists():
            scheduler_files = {"summary.json", "scheduler.lock", "workers.json", ".init.lock"}
            for path in output.iterdir():
                logfile = re.fullmatch(r"libero_(object|goal|spatial|10)_[0-9]_(task|swap)\.log", path.name)
                campaign.require(path.is_file() and not path.is_symlink() and (path.name in scheduler_files or logfile),
                                 "Unbound output contains unrelated records")
            persist(marker, binding)
        campaign.require(campaign.read(marker) == binding, "Output belongs to another campaign")
    folder = output / condition_id
    campaign.require(not folder.is_symlink(), "Unexpected output link")
    folder.mkdir(mode=0o700, exist_ok=True)
    identity = dict(method="first_registered", ordinal=1, source_session=str(source),
                    config_sha256=primary["config_sha256"], source_winner=primary["bundle"],
                    bundle=first["bundle"], sha256=first["sha256"])
    result_path = folder / "result.json"
    with campaign.lease(folder / "worker.lock") as locked:
        campaign.require(locked, "This condition already has an offline worker")
        if first["sha256"] == primary["sha256"]:
            heldout = primary["heldout"]
            provenance = "primary_formal"
            evidence = source
        else:
            evidence = folder / "native-session"
            campaign.require(not evidence.is_symlink(), "Unexpected replay session link")
            if not evidence.exists():
                env = configure_simulator(primary)
                start_replay(evidence, condition, source, state, identity, env)
            # Any interrupted, partial, or failed batch is preserved and requires
            # independent operator inspection. A completed native batch is recoverable
            # even when the outer process stopped just before writing result.json.
            heldout = read_replay(evidence, condition, primary, identity)
            provenance = "offline_formal_replay"
        result = dict(schema=1, status="verified", id=condition_id, task=condition["task"],
                      perturbation=condition["perturbation"], source=provenance, evidence_session=str(evidence),
                      worker_image=primary["worker_image"], **identity, heldout=heldout, total=len(heldout),
                      success=sum(row["success"] for row in heldout))
        if result_path.exists():
            campaign.require(campaign.read(result_path) == result, "Existing offline result disagrees with its evidence")
        else:
            persist(result_path, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--condition", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    def stop(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    result = run(args.campaign_root.resolve(), args.output_root, args.condition)
    print(json.dumps({key: result[key] for key in ("id", "source", "success", "total", "sha256")}), flush=True)


if __name__ == "__main__":
    main()
