#!/usr/bin/env python3
"""Operator-only scheduling and evidence for the paired LIBERO-PRO comparison."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from harness.deepseek_cli.fair_idle import ENDPOINT as URL
from services.controller.storage import persist, verify
from services.scoring import episode_score
from scripts import libero_candidate_recovery as recovery

GIB = 1024**3
MODEL = "deepseek-v4.1-flash-1017"
SAM3 = "http://127.0.0.1:8114/segment"
DEV, TEST = list(range(51, 56)), list(range(1, 6))
PILOT = [
    ("libero_goal_0", "swap"),
    ("libero_goal_5", "task"),
    ("libero_object_1", "swap"),
    ("libero_spatial_2", "task"),
    ("libero_10_0", "swap"),
]
PAIRS = {"swap": (9, 10), "task": (11, 12)}
SERIAL_PAIRS = {"swap": (13, 14), "task": (15, 16)}
SERIAL_SOURCE = "bf93b63ef9809d2215e115b5241f1a32f347fad2"
DEFAULT_LOGIN = PROJECT / "proof/installation"
DEFAULT_SIM = PROJECT / "runtime/fair-smoke/simulator-env.json"
DEFAULT_ROOT = PROJECT / "runtime/fair-campaign"
SID = re.compile(r"\d{8}T\d{6}Z_[a-f0-9]{10}")
HEX = re.compile(r"[0-9a-f]{64}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, default=None):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        if default is None:
            raise
        return default


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_manifest(path):
    m = read(path)
    rows = m["conditions"]
    if m["schema"] == 2:
        require(m["protocol"].get("reasoning_effort") == "high", "Expected high-effort LIBERO manifest")
        order_path = PROJECT / "proof/tasks_80.json"
        require(sha(order_path) == m["task_order_sha256"] == "eee8f1e394bbc4b3a96af76e5e836b05c853ac744489395c6b45ad9a99adca3c"
                and m["source_repo"] == "wenbin08/sym-ex-on-liberopro"
                and m["aspire_archive"] == "wenbin08/aspire-on-liberopro@eb0adb4844cca9408b928c5a36b1531d65b72fd9",
                "Unpinned canonical task sequence")
        require([{"benchmark":"libero-pro","suite":r["suite"],"task_id":r["task_id"]} for r in rows] == read(order_path),
                "Serial campaign order differs from ASPIRE and Sym-Ex")
        order = [(f"libero_{family}_{index}", variant) for family in ("object", "goal", "spatial", "10")
                 for index in range(10) for variant in SERIAL_PAIRS]
        require(len(rows) == len(order) and m["source_revision"] == SERIAL_SOURCE,
                "Wrong serial campaign source or number of conditions")
        for i, (c, (task, variant)) in enumerate(zip(rows, order)):
            family, num = task.rsplit("_", 1)
            require((c["task"], c["perturbation"], c["id"], c["batch"], c["suite"], c["task_id"]) ==
                    (task, variant, f"{task}_{variant}", i, f"{family}_{variant}", int(num))
                    and (c["dev_collection"], c["formal_collection"]) == SERIAL_PAIRS[variant]
                    and HEX.fullmatch(c["bddl_sha256"]) and c["instruction"],
                    "Serial condition differs from the ordered task list")
        return m
    require(m["schema"] == 1 and len(rows) == 80, "Expected 80 paired conditions in a v1 manifest")
    seen_ids, seen_tasks = set(), set()
    for i, c in enumerate(rows):
        ident, task, perturb = c["id"], c["task"], c["perturbation"]
        require(
            re.fullmatch(r"[A-Za-z0-9_-]{1,90}", ident)
            and ident not in seen_ids
            and re.fullmatch(r"libero_(?:goal|spatial|object|10)_[0-9]", task)
            and (task, perturb) not in seen_tasks
            and c["batch"] == i // 5
            and (c["dev_collection"], c["formal_collection"]) == PAIRS.get(perturb),
            "Invalid condition or order",
        )
        seen_ids.add(ident)
        seen_tasks.add((task, perturb))
    require(
        [(c["task"], c["perturbation"]) for c in rows[:5]] == PILOT
        and m["pilot"] == [c["id"] for c in rows[:5]],
        "Pilot differs from the prespecified five",
    )
    return m


@contextmanager
def lease(path, create=True):
    if not create and not path.exists():
        yield True
        return
    with path.open("a" if create else "r") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield f


def busy(path):
    with lease(path, create=False) as acquired:
        return acquired is None


def condition_folder(root, c):
    return root / "conditions" / c["id"]


def previous_attempt_file(root, c):
    return root / "task-attempt-history" / c["id"] / "previous.json"


def open_new_task_attempt(root, c):
    """Keep the retired binding and start the regular benchmark from its original inputs."""
    from scripts.libero_task_restart import verify_archived_attempt

    folder = condition_folder(root, c)
    require(folder == folder.resolve() and folder.is_file(), "Missing archived condition receipt")
    hold = read(folder)
    old = Path(hold["old_session"])
    require(hold["status"] == "archived_hold" and hold["condition"] == c["id"]
            and old.parent == (PROJECT / "runtime/auto-research").resolve()
            and old.name == hold["old_sid"] and SID.fullmatch(old.name), "Wrong retired condition")
    # The archival transaction seals its evidence before atomically exchanging the binding.
    verify_archived_attempt(root, c, old, hold["limit_receipt"])
    require(read(folder) == hold, "Retired condition receipt changed")
    prev = previous_attempt_file(root, c)
    prev.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    archive_marker = prev.parent / (old.name + ".json")
    require(not archive_marker.exists(), "Retired session appeared twice")
    persist(prev, dict(old_session=str(old), condition=c["id"], hold_sha256=sha(folder),
                       old_config_sha256=sha(old/"operator-input.json"),
                       library_sha256=sha(old/"campaign-library-input.json")))
    # The archived authority stays on disk. If interrupted after this rename the
    # scheduler sees a pending condition and the same previous.json on its next tick.
    folder.rename(archive_marker)
    for directory in (folder.parent, prev.parent):
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def verify_new_task_attempt(root, c, session):
    prev = previous_attempt_file(root, c)
    if not prev.is_file():
        return
    before = read(prev)
    old = Path(before["old_session"])
    require(old.parent == session.parent and old != session and SID.fullmatch(old.name)
            and before["condition"] == c["id"] and sha(prev.parent/(old.name + ".json")) == before["hold_sha256"],
            "Invalid previous attempt binding")
    original = read(old/"operator-input.json")
    require(sha(old/"operator-input.json") == before["old_config_sha256"]
            and original["root"] == str(old) and dict(original, root=str(session)) == read(session/"operator-input.json")
            and sha(session/"campaign-library-input.json") == before["library_sha256"],
            "Fresh task configuration or batch memory changed")
    require(not (session/"dsh-home/rax-session.json").exists()
            and not (session/"candidate-generations").exists() and not (session/"submission.json").exists(),
            "A previous author is present in the fresh attempt")
    initial = read(session/"state.json", {})
    require(not any(initial.get(k) for k in ("results", "submission", "bundles", "active", "formal_batch",
                                             "formal_reserved", "exploration_started")),
            "Fresh task already has development or evaluation work")
    persist(condition_folder(root, c)/"task-attempt-start.json", dict(schema=1, condition=c["id"],
            old_sid=old.name, new_sid=session.name, old_receipt_sha256=before["hold_sha256"],
            fresh_config_sha256=sha(session/"operator-input.json"), library_sha256=before["library_sha256"]))


def clock_amendment(folder):
    if folder.parent.name != "conditions":
        return None
    path = folder.parent.parent / "protocol-amendment.json"
    if not path.exists():
        return None
    data = read(path)
    excluded = data.get("excluded_sid")
    rows = data.get("retained_results")
    require(isinstance(excluded, str) and SID.fullmatch(excluded)
            and isinstance(rows, list) and len(rows) == 9, "Invalid clock amendment")
    retained = {}
    for row in rows:
        ident = row.get("condition") if isinstance(row, dict) else None
        require(isinstance(ident, str) and re.fullmatch(r"libero_(goal|spatial|object|10)_[0-9]_(swap|task)", ident)
                and ident not in retained and type(row.get("success")) is int and 0 <= row["success"] <= 5
                and type(row.get("total")) is int and row["total"] == 5
                and isinstance(row.get("sha256"), str) and HEX.fullmatch(row["sha256"]),
                "Invalid retained condition in clock amendment")
        retained[ident] = row
    return excluded, retained


def check_amended_clock(folder, session, entry, config):
    amendment = clock_amendment(folder)
    if amendment is None:
        return
    excluded, retained = amendment
    require(session.name != excluded, "Excluded original session cannot bind to the primary campaign")
    original = retained.get(entry["id"])
    wall = 5600 if original else None
    configs = [config]
    saved = session / "configuration.json"
    if saved.exists():
        configs.append(read(saved))
    for values in configs:
        for phase in ("development", "formal"):
            limits = values.get(phase)
            require(isinstance(limits, dict) and "wall_seconds" in limits
                    and type(limits["wall_seconds"]) is type(wall) and limits["wall_seconds"] == wall,
                    "Session wall settings differ from the primary campaign clock amendment")
    if original:
        path = folder / "result.json"
        require(path.is_file(), "Retained condition is missing its original result")
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == original["sha256"], "Retained result fingerprint changed")
        result = json.loads(raw)
        require(result.get("id") == entry["id"] and result.get("session") == str(session)
                and result.get("config_sha256") == entry["config_sha256"] and result.get("status") == "verified"
                and result.get("success") == original["success"] and result.get("total") == original["total"],
                "Retained result differs from its original session or score")


def check_unbound_condition(folder, c):
    amendment = clock_amendment(folder)
    if amendment is not None:
        require(c["id"] not in amendment[1] and not (folder / "result.json").exists(),
                "A scored condition cannot be recreated without its original session binding")


def binding(folder, c):
    entry = read(folder / "session.json")
    session = Path(entry["session"])
    config = session / "operator-input.json"
    require(
        session.parent == (PROJECT / "runtime/auto-research").resolve()
        and SID.fullmatch(session.name)
        and session == session.resolve()
        and entry["id"] == c["id"]
        and Path(entry["config"]) == config
        and sha(config) == entry["config_sha256"],
        "Session pointer or configuration fingerprint changed",
    )
    values = read(config)
    expected = {
        "root": str(session),
        "task": c["task"],
        "benchmark": "libero_pro",
        "eval_seed": c["dev_collection"],
        "formal_eval_seed": c["formal_collection"],
        "exploration_seeds": DEV,
        "formal_seed": 1,
        "formal_episodes": 5,
        "formal_workers": 1,
        "sam3": True,
        "external_perception": False,
        "observation_profile": "rgbd",
        "agent_formal": False,
        "agent_cli": "dsh",
        "agent_provider": "custom-chat",
        "agent_effort": "high",
        "demonstration_context": "none",
        "expert_demonstrations": 0,
        "exploration_envs": 1,
        "subagents": 0,
        "adaptation_source": None,
    }
    require(
        all(values.get(k) == v for k, v in expected.items()), "Configuration diverges from frozen protocol"
    )
    if c["dev_collection"] in (13, 15):
        require(all("wall_seconds" in values[phase] and values[phase]["wall_seconds"] is None
                    for phase in ("development", "formal")), "Serial campaign must use only the native horizon")
    check_amended_clock(folder, session, entry, values)
    return session, entry


def environment(args):
    login = read(args.login_source / "agent-login.json")
    boundary = read(args.login_source / "dsh-home/boundary.json")
    require(
        (login["provider"], login["model"], login["base_url"].rstrip("/")) == ("custom-chat", MODEL, URL),
        "Original author provider differs",
    )
    image = boundary["docker_shell"]["image"]
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", image), "Missing immutable local Docker image")
    sim = read(args.simulator_env)
    require(
        set(sim) == {"LIBERO_PRO_PYTHON", "LIBERO_PRO_SOURCE", "LIBERO_PRO_DATA"},
        "Unexpected simulator setting",
    )
    sim["LIBERO_PRO_DATA"] = str((PROJECT / "runtime/libero-pro").resolve())
    private = list(
        dict.fromkeys(
            [
                *boundary["private"],
                *filter(None, os.environ.get("RAX_PRIVATE_PATHS", "").split(os.pathsep)),
                *([str(PROJECT.parent / "RAX-libero-fair-v1"), str(PROJECT.parent / "RAX-libero-serial-v2"), str(PROJECT / "proof")] if args.phase == "serial" else []),
                str(args.root),
                sim["LIBERO_PRO_DATA"],
            ]
        )
    )
    env = dict(
        os.environ,
        **sim,
        RAX_PRIVATE_PATHS=os.pathsep.join(private),
        RAX_WORKER_IMAGE=image,
        RAX_ARTIFACT_ROOT=str((PROJECT / "runtime").resolve()),
        RAX_SAM3_ENDPOINT=SAM3,
        RAX_DSH_CHAT_CONTEXT_TOKENS="98304",
        RAX_DSH_CHAT_COMPACT_AT_TOKENS="32768",
        RAX_DSH_CHAT_SUMMARY_TOKENS="16384",
        RAX_DSH_CHAT_MAX_OUTPUT_TOKENS="provider-default",
        PATH=str(Path(login["node"]).parent) + ":" + os.environ["PATH"],
    )
    require(
        all(Path(p).exists() for p in (login["binary"], login["node"], login["key_file"], *sim.values())),
        "Missing installed runtime or login reference",
    )
    extra = [
        "--agent-binary",
        login["binary"],
        "--agent-key-file",
        login["key_file"],
        "--agent-model",
        MODEL,
        "--agent-base-url",
        URL,
    ]
    return env, extra


def condition_author_context(root, c, env):
    """Apply the serial study amendment at a condition boundary, including on resume."""
    path = root / "author-context-policy.json"
    directory = root / "author-context"
    receipt = directory / (c["id"] + ".json")
    if not path.exists():
        require(not directory.exists(), "Missing author context policy for the serial study")
        return env
    policy = read(path)
    require(policy["manifest_sha256"] == read(root / "manifest-binding.json")["sha256"],
            "Author context policy belongs to another manifest")
    ordinal = c["batch"] + 1
    first = policy["effective_from_ordinal"]
    require(type(first) is int and 1 <= first <= 80, "Invalid author context boundary")
    settings = policy["updated"] if ordinal >= first else policy["previous"]
    directory.mkdir(mode=0o700, exist_ok=True)
    expected = dict(condition=c["id"], ordinal=ordinal, manifest_sha256=policy["manifest_sha256"], **settings)
    if receipt.exists():
        require(read(receipt) == expected, "Author context changed for a started condition")
    else:
        persist(receipt, expected)
    return dict(env, RAX_DSH_CHAT_CONTEXT_TOKENS=str(settings["window_tokens"]),
                RAX_DSH_CHAT_COMPACT_AT_TOKENS=str(settings["compact_at_tokens"]))


def exec_serial_author(argv):
    """Read the operator policy at each author launch, even under a long-running scheduler."""
    manifest_path = DEFAULT_ROOT / "manifest.json"
    manifest = checked_manifest(manifest_path)
    require(manifest["schema"] == 2, "Expected a serial campaign")
    pin(DEFAULT_ROOT, manifest_path, write=False)
    condition = next(c for c in manifest["conditions"] if c["id"] == os.environ["RAX_FAIR_IDLE_CONDITION"])
    config = read(condition_folder(DEFAULT_ROOT, condition) / "session.json")["config"]
    require(argv.count("--config") == 1 and argv[argv.index("--config") + 1] == config,
            "Author launch does not match the bound condition")
    env = condition_author_context(DEFAULT_ROOT, condition, os.environ)
    os.execve(sys.executable, [sys.executable, "-m", "harness.codex_cli.auto_research", *argv], env)


def paired_snapshots(c):
    serial = c["dev_collection"] in (13, 15)
    directory = "serial-campaign-v2" if serial else "paired-campaign"
    path = PROJECT / "runtime/libero-pro" / directory / c["perturbation"] / (c["task"] + ".json")
    data = read(path)
    if serial:
        require(data.get("schema") == "rax_libero_paired_reset_v2" and data["bddl_sha256"] == c["bddl_sha256"]
                and data["suite"] == c["suite"] and data["native_step_limit"] == 2000
                and data["control_frequency_hz"] == 20 and data["init_mode"] == "seeded",
                "Serial paired snapshots differ from the authorized condition")
    require(
        data.get("task") == c["task"]
        and set(data["seeds"]) == {str(n) for n in DEV + TEST}
        and all(HEX.fullmatch(entry["state_sha256"]) for entry in data["seeds"].values()),
        "Condition lacks ten paired initial-state digests",
    )
    return data["seeds"]


def ensure_snapshots(c, env, folder):
    serial = c["dev_collection"] in (13, 15)
    directory = "serial-campaign-v2" if serial else "paired-campaign"
    path = Path(env["LIBERO_PRO_DATA"]) / directory / c["perturbation"] / (c["task"] + ".json")
    if not path.is_file():
        require(c["batch"] > 0, "Pilot snapshot is missing from simulator acceptance")
        # The scheduler has already passed the pilot gate, the batch barrier and the
        # resource check. One short operator-only stock reset process at a time.
        source = Path(env["LIBERO_PRO_SOURCE"])
        imported = source.parent.parent / "src"
        generation = dict(
            env,
            PYTHONPATH=os.pathsep.join(map(str, (PROJECT, imported, source))),
            LIBERO_CONFIG_PATH=str(Path(env["LIBERO_PRO_DATA"]) / "config"),
            MUJOCO_GL="egl",
            MUJOCO_EGL_DEVICE_ID="0",
        )
        with (folder / "snapshot-generation.log").open("ab") as log:
            subprocess.run(
                [
                    env["LIBERO_PRO_PYTHON"],
                    "scripts/prepare_libero_aspire_drawer_states.py",
                    "--serial-v2" if serial else "--campaign",
                    "--task",
                    c["task"],
                    "--variant",
                    c["perturbation"],
                    "--output",
                    str(path),
                ],
                cwd=PROJECT,
                env=generation,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=900,
            )
    paired_snapshots(c)


def prepare(root, manifest, c, env):
    from services.libero_pro.campaign_memory import stage_session

    folder = condition_folder(root, c)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not (folder / "session.json").exists():
        check_unbound_condition(folder, c)
        ensure_snapshots(c, env, folder)
        cmd = [
            str(PROJECT / "runtime/envs/host/bin/python"),
            "scripts/configure_auto_research.py",
            "--benchmark",
            "libero_pro",
            "--task",
            c["task"],
            "--sim-gpu",
            "0",
            "--episodes",
            "5",
            "--exploration-collection",
            str(c["dev_collection"]),
            "--exploration-start-seed",
            "51",
            "--formal-eval-seed",
            str(c["formal_collection"]),
            "--formal-episodes",
            "5",
            "--formal-seed",
            "1",
            "--formal-workers",
            "1",
            "--demonstration-context",
            "none",
            "--episode-reviews",
            "off",
            "--agent-cli",
            "dsh",
            "--agent-provider",
            "custom-chat",
            "--agent-effort",
            "high",
            "--sam3",
            "on",
            "--external-perception",
            "off",
            "--observation-profile",
            "rgbd",
            "--agent-formal",
            "off",
        ]
        cfg = Path(
            subprocess.check_output(cmd, cwd=PROJECT, env=env, text=True, stderr=subprocess.PIPE).strip()
        ).resolve()
        persist(
            folder / "session.json",
            {"id": c["id"], "config": str(cfg), "session": str(cfg.parent), "config_sha256": sha(cfg)},
        )
    session, entry = binding(folder, c)
    stage_session(root, manifest, c, session)
    recovery.enable(root, c, session)
    return session, entry


def wire_proof(session, cutoff):
    audit = session / "dsh-home/request-audit.jsonl"
    count = 0
    last = 0
    with audit.open() as f:
        for line in f:
            w = json.loads(line)
            require(
                (w["model"], w["endpoint"], w["output_limit_mode"], w["output_limit_fields"], w["max_tokens"])
                == (MODEL, URL + "/chat/completions", "provider-default", [], None),
                "Author wire protocol changed",
            )
            require(0 < w["at"] < cutoff, "Author request at/after formal start")
            count += 1
            require(w.get("reasoning_effort") == "high", "Author effort must be high on every request")
            last = max(last, w["at"])
    require(count > 0, "No native high-effort author evidence")
    return {"count": count, "last": last, "sha256": sha(audit), "requests_at_or_after_formal_start": 0}


class InteractiveReview(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("Interactive development requires operator review: " + report["disposition"])


def interactive_diagnostic(session, c, state, native, snapshots):
    """Assess closed interactive reservations independently of scored controller trials."""
    issues = []
    episodes = [r for r in state["results"] if r.get("mode") == "interactive"]
    claimed = {r.get("episode_id") for r in state["results"] if r.get("mode") != "interactive"}
    zero_steps = 0
    for row in episodes:
        def issue(code, *, infra=False):
            issues.append(dict(episode=row.get("episode"), kind=row.get("fair_kind"), seed=row.get("fair_seed"),
                               code=code, disposition="infrastructure_interruption" if infra else "evidence_unverified"))

        for field in ("start_failure", "simulator_exited", "infrastructure_errors", "evaluation_error",
                      "evaluation_failure", "session_stopped"):
            if row.get(field):
                issue(field, infra=True)
        # Per-run traces remain hot when image-bearing calls and the session-wide MCP log are archived.
        name = (row.get("artifacts") or {}).get("mcp_trace", "")
        match = re.fullmatch(r"runtime/autonomous_controller/runs/(interactive-[a-f0-9]{32})/mcp\.jsonl", name or "")
        starts = []
        gateway_failure = False
        if match:
            trace = session / "published/runs" / match[1] / "mcp.jsonl"
            if trace.is_file() and trace.resolve() == trace:
                with trace.open("rb") as events:
                    for line in events:
                        if b'"episode_start"' not in line and b'"mcp_error"' not in line:
                            continue
                        event = json.loads(line)
                        if event.get("event") == "episode_start" and event.get("mode") == "interactive":
                            starts.append(event.get("result", {}).get("episode_id"))
                        if (event.get("event") == "mcp_error"
                                and event.get("stage") in {"native_execution", "artifact_publication"}
                                and event.get("reason") == "The service failed; operator verification is required."):
                            gateway_failure = True
        evaluation = row.get("evaluation") or {}
        eid = row.get("episode_id") or evaluation.get("episode_id") or next(iter(starts), None)
        if not eid or eid not in native:
            issue("missing_native_reset", infra=not any(i in native for i in starts))
            continue
        if starts != [eid] or row.get("episode_id") != eid or eid in claimed:
            issue("interactive_episode_identity")
        elif gateway_failure:
            issue("gateway_service_failure", infra=True)
        claimed.add(eid)
        sim, reset = native[eid]
        seed = row.get("fair_seed")
        outcome, summary, operator = (
            read(sim / f, {}) for f in ("evaluation_outcome.json", "summary.json", "operator_state.json")
        )
        if (reset.get("task") != c["task"] or reset.get("collection") != c["dev_collection"]
                or reset.get("layout_id") != seed or str(seed) not in snapshots
                or (reset.get("layout") or {}).get("state_sha256") != snapshots[str(seed)]["state_sha256"]
                or outcome.get("episode_id") != eid):
            issue("native_episode_identity")
            continue
        if outcome.get("invalid_reason") or outcome.get("valid_for_score") is False:
            issue("native_invalid_for_score", infra=True)
            continue
        steps = outcome.get("native_control_steps")
        passed = evaluation.get("task_complete")
        if (outcome.get("valid_for_score") is not True or type(steps) is not int or steps < 0
                or operator.get("episode_mode") != "exploration"
                or any(record.get("episode_id") != eid or record.get("step_id") != steps
                       for record in (summary, operator, evaluation))
                or type(passed) is not bool or summary.get("success") is not passed
                or (operator.get("reward") or {}).get("native_success") is not passed
                or outcome.get("native_score") != int(passed)):
            issue("native_close_evidence")
        elif steps == 0:
            zero_steps += 1
    disposition = "valid"
    if issues:
        disposition = ("infrastructure_interruption" if any(i["disposition"] == "infrastructure_interruption"
                                                            for i in issues) else "evidence_unverified")
    return dict(schema="libero_fair_interactive_diagnostic_v1", condition=c["id"], disposition=disposition,
                episodes=len(episodes), native_valid_zero_step_episodes=zero_steps, issues=issues)


def checked_result(folder, c, *, interactive_report=None):
    from services.controller.fair_campaign import interactive_counts, selection_receipt, trial_outcome

    session, entry = binding(folder, c)
    state = read(session / "state.json")
    life, checkpoint, batch = (
        read(session / "agent-lifecycle.json"),
        read(session / "formal.json"),
        state["formal_batch"],
    )
    sub = state["submission"]
    require(
        life["status"] == "exited"
        and checkpoint["status"] == "completed"
        and state.get("active") is None
        and batch["status"] == "completed"
        and batch["completed_episodes"] == batch["episode_count"] == 5
        and batch["bundle"] == sub["bundle"]
        and batch["sha256"] == sub["sha256"],
        "One completed frozen five-seed batch required",
    )
    native = {}
    for p in (session / "native/results").glob("*/sim/reset.json"):
        reset = read(p)
        eid = reset["episode_id"]
        require(eid not in native, "Duplicate native episode")
        native[eid] = (p.parent, reset)
    snaps = paired_snapshots(c)
    if c["dev_collection"] in (13, 15):
        from services.libero_pro.campaign_memory import INPUT, batch_library, canonical, digest

        before = folder.parent.parent / "memory/before" / f"{c['batch']+1:02d}-{c['id']}.json"
        library = batch_library(folder.parent.parent, c["batch"])
        input_record = read(session / INPUT)
        require(read(before) == input_record and input_record["condition"] == c["id"]
                and input_record["entries"] == library and input_record["library_sha256"] == digest(canonical(library)),
                "Submitted condition's start library does not match the pre-task snapshot")
        interactive_counts(state)
        require(all(reset.get("native_step_limit") == 2000 for _, reset in native.values()),
                "Native episode used the wrong serial campaign horizon")
    diag = interactive_diagnostic(session, c, state, native, snaps)
    if interactive_report is not None:
        interactive_report.update(diag)
    if diag["disposition"] != "valid":
        raise InteractiveReview(diag)
    selection = selection_receipt(state)
    require(
        selection == sub.get("selection")
        and (selection["winner"], selection["sha256"]) == (sub["bundle"], sub["sha256"]),
        "Submission differs from independently selected development winner",
    )
    manifest = state["bundles"][sub["bundle"]]
    require(
        re.fullmatch(r"[0-9a-f]{32}", manifest["directory"]) and manifest["sha256"] == sub["sha256"],
        "Submitted policy identity changed",
    )
    verify(session / "bundles" / manifest["directory"], manifest)
    payload = {k: manifest[k] for k in ("files", "bytes", "runtime_sha256", "workspace_path")}
    require(
        hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() == sub["sha256"],
        "Submitted manifest fingerprint mismatch",
    )
    evidence = wire_proof(session, batch["started"])
    rows = sorted(
        (r for r in state["results"] if r.get("mode") == "formal"), key=lambda r: r["formal_episode_index"]
    )
    require(len(rows) == 5, "Duplicate or missing formal attempt")
    image = read(session / "dsh-home/boundary.json")["docker_shell"]["image"]
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", image), "Docker image provenance missing")
    # Recompute development selection from the actual native reset, physical verdict
    # and evaluation step, even for failed author programs whose score is zero.
    source_rows = {
        r["episode_id"]: r for r in state["results"] if r.get("mode") == "rehearsal" and r.get("episode_id")
    }
    for candidate in selection["candidates"]:
        controller_manifest = state["bundles"][candidate["bundle"]]
        require(
            re.fullmatch(r"[a-f0-9]{32}", controller_manifest["directory"]), "Invalid candidate directory"
        )
        verify(session / "bundles" / controller_manifest["directory"], controller_manifest)
        for trial in candidate["trials"]:
            eid, seed = trial["episode_id"], trial["seed"]
            row = source_rows[eid]
            sim, reset = native[eid]
            operator, summary, outcome = (
                read(sim / f) for f in ("operator_state.json", "summary.json", "evaluation_outcome.json")
            )
            require(
                reset["task"] == c["task"]
                and reset["collection"] == c["dev_collection"]
                and reset["layout_id"] == seed
                and reset["layout"]["state_sha256"] == snaps[str(seed)]["state_sha256"]
                and row["worker_image"] == image
                and operator["episode_id"] == summary["episode_id"] == eid
                and operator["episode_mode"] == "exploration"
                and operator["collection"] == c["dev_collection"]
                and operator["layout_id"] == seed
                and operator["step_id"]
                == summary["step_id"]
                == row["evaluation"]["step_id"]
                == outcome["native_control_steps"]
                and operator["reward"]["native_success"] is summary["success"] is row["task_complete"]
                and outcome["valid_for_score"] is True
                and not outcome["invalid_reason"]
                and outcome["native_score"] == int(row["task_complete"]),
                "Development native evidence differs",
            )
    heldout = []
    for seed, row in zip(TEST, rows):
        sim, reset = native[row["episode_id"]]
        operator, outcome, summary = (
            read(sim / f) for f in ("operator_state.json", "evaluation_outcome.json", "summary.json")
        )
        passed = row.get("task_complete")
        disposition = trial_outcome(row)
        require(
            type(passed) is bool
            and disposition == row["fair_outcome"]
            and disposition
            in {"success", "success_with_controller_error", "unsuccessful", "controller_error"}
            and row["formal_outcome"] == ("success" if passed else "unsuccessful")
            and not row.get("infrastructure_errors")
            and row.get("driver", "bundle") == "bundle"
            and (
                row["formal_episode_index"],
                row["layout_id"],
                row["eval_seed"],
                row["bundle"],
                row["sha256"],
                row["worker_image"],
            )
            == (seed, seed, c["formal_collection"], sub["bundle"], sub["sha256"], image)
            and reset["layout_id"] == seed
            and reset["layout"]["state_sha256"] == snaps[str(seed)]["state_sha256"]
            and reset["task"] == c["task"]
            and reset["collection"] == c["formal_collection"]
            and operator["episode_mode"] == "formal"
            and operator["layout_id"] == seed
            and operator["collection"] == c["formal_collection"]
            and summary["episode_id"]
            == operator["episode_id"]
            == row["evaluation"]["episode_id"]
            == row["episode_id"]
            and row["evaluation"]["step_id"]
            == operator["step_id"]
            == summary["step_id"]
            == outcome["native_control_steps"]
            and row["evaluation"]["task_complete"] is passed
            and operator["reward"]["native_success"] is passed
            and summary["success"] is passed
            and outcome["valid_for_score"] is True
            and not outcome["invalid_reason"]
            and outcome["native_score"] == episode_score(sim, row["episode_id"])["score"] == int(passed),
            f"Unverified formal outcome at seed {seed}",
        )
        heldout.append(
            {
                "seed": seed,
                "success": passed,
                "native_task_complete": passed,
                "outcome": disposition,
                "steps": operator["step_id"],
                "episode_id": row["episode_id"],
                "state_sha256": reset["layout"]["state_sha256"],
            }
        )
    require(
        sum(x["success"] for x in heldout) == batch["success_count"] and batch["error_count"] == 0,
        "Formal numerator or error count mismatch",
    )
    return dict(
        **entry,
        task=c["task"],
        perturbation=c["perturbation"],
        status="verified",
        bundle=sub["bundle"],
        sha256=sub["sha256"],
        worker_image=image,
        selection=selection,
        heldout=heldout,
        success=batch["success_count"],
        total=5,
        author_requests=evidence,
        formal_started=batch["started"],
        formal_finished=batch["finished"],
    )


def transport_retry(session, state, *, since):
    # Only a native terminal error of this specific attempt may resume an open, nonformal SID.
    life = read(session / "agent-lifecycle.json", {})
    error_file = session / "dsh-home/rax-error.json"
    if (
        life.get("returncode") in (None, 0)
        or life.get("status") != "exited"
        or state.get("submission")
        or state.get("formal_reserved")
        or state.get("active")
        or (session / "exploration-complete.json").exists()
        or life.get("finished_at", 0) < since
    ):
        return False
    from harness.deepseek_cli.fair_idle import evidence, explicit_nonretry_error

    home = session / "dsh-home"
    try:
        sid = read(home / "rax-session.json", {}).get("session_id")
        if not sid:
            return False
        proven = evidence(home, sid, latest_retry_since=since * 1000)
        if not proven or proven["terminal_at_ms"] > life["finished_at"] * 1000 + 1:
            return False
        last_wire = proven["requests"][-1]["request_at_ms"]
        if error_file.is_file() and error_file.stat().st_mtime * 1000 >= last_wire:
            if explicit_nonretry_error(read(error_file).get("error", "")):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def probe():
    disk = shutil.disk_usage(PROJECT / "runtime").free / GIB
    ram = (
        int(
            next(
                s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")
            ).split()[1]
        )
        / 1024**2
    )
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    return dict(disk=round(disk, 2), ram=round(ram, 2), vram=round(float(raw.strip()) / 1024, 2))


def pressure(sample, active, args):
    reserve = {
        "disk": args.disk_floor + (active + 1) * args.disk_per_job,
        "ram": args.ram_floor + (active + 1) * args.ram_per_job,
        "vram": args.vram_floor + (active + 1) * args.vram_per_job,
    }
    return {k: {"available": sample[k], "required": v} for k, v in reserve.items() if sample[k] < v}


def live_row(root, c):
    folder = condition_folder(root, c)
    if folder.is_file():
        hold = read(folder)
        require(hold.get("status") == "archived_hold" and hold.get("condition") == c["id"],
                "Invalid archived condition receipt")
        return {"status": "task_restart_pending"}
    if not (folder / "session.json").exists():
        check_unbound_condition(folder, c)
        return {"status": "pending"}
    session, entry = binding(folder, c)
    state = read(session / "state.json", {})
    batch = state.get("formal_batch") or {}
    attempts = read(folder / "attempts.json", {}).get("attempts", [])
    row = dict(
        session=str(session),
        attempts=len(attempts),
        dev_results=sum(r.get("mode") == "rehearsal" for r in state.get("results", [])),
        formal_completed=batch.get("completed_episodes", 0),
        formal_total=5,
    )
    # A verified result is published atomically. A backup also takes the worker and
    # launcher locks after completion, but it consumes no author/simulator slot.
    if (folder / "result.json").is_file():
        result = read(folder / "result.json")
        require(
            result.get("status") == "verified"
            and result.get("id") == c["id"]
            and result.get("session") == str(session)
            and result.get("config_sha256") == entry["config_sha256"]
            and result.get("total") == 5
            and type(result.get("success")) is int
            and 0 <= result["success"] <= 5
            and batch.get("status") == "completed"
            and batch.get("sha256") == result.get("sha256")
            and batch.get("success_count") == result["success"],
            "Published condition result differs from its session",
        )
        return dict(row, status="verified", success=result["success"], total=5)
    if busy(folder / "worker.lock") or busy(session / "launch.lock"):
        return dict(row, status="running")
    if batch.get("status") == "completed":
        return dict(row, status="ready_to_verify")
    if not attempts:
        return dict(row, status="pending")
    if not state.get("submission") and not state.get("formal_reserved") and not batch:
        action = recovery.action(session, folder, attempts)
        if action:
            return dict(row, **action)
    generation_attempts = recovery.attempts_in_generation(attempts)
    if (
        generation_attempts < 3
        and state.get("submission")
        and not batch
        and not any(r.get("mode") == "formal" for r in state.get("results", []))
    ):
        return dict(row, status="formal_checkpoint_pending")
    if generation_attempts < 3 and transport_retry(session, state, since=attempts[-1]["started"]):
        return dict(row, status="retryable")
    return dict(row, status="needs_review")


def launch(root, manifest, c, args, env, extra, status):
    folder = condition_folder(root, c)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    with lease(folder / "worker.lock") as owner:
        if not owner:
            return False
        require(not (folder / "candidate-restore-pending.json").exists(),
                "A stopped candidate restore must finish before an author can start")
        # Memory staging is idempotent and occurs before the first native author.
        if (folder / "session.json").exists():
            session, entry = binding(folder, c)
            if busy(session / "launch.lock"):
                return False
            if not (folder / "attempts.json").exists():
                session, entry = prepare(root, manifest, c, env)
        else:
            session, entry = prepare(root, manifest, c, env)
        attempts = read(folder / "attempts.json", {}).get("attempts", [])
        require(not (folder / "result.json").exists(), "Closed condition cannot be relaunched")
        if not attempts:
            verify_new_task_attempt(root, c, session)
        candidate = {}
        if status == recovery.CHECKPOINT_RESUME:
            state = read(session / "state.json")
            require(attempts and not (state.get("active") or state.get("submission") or state.get("formal_reserved")
                                      or state.get("formal_batch") or (session/"exploration-complete.json").exists()),
                    "Candidate is active or formal scoring has begun")
            candidate = recovery.action(session, folder, attempts)
            require(candidate.get("status") == recovery.CHECKPOINT_RESUME, "Missing candidate recovery ticket")
            candidate.pop("status")
        elif attempts:
            require(
                status in {"retryable", "formal_checkpoint_pending"} and recovery.attempts_in_generation(attempts) < 3,
                "Retry not authorized by evidence",
            )
            if (
                time.time()
                - max(
                    attempts[-1]["started"],
                    read(session / "agent-lifecycle.json", {}).get("finished_at") or 0,
                )
                < args.retry_delay
            ):
                return False
        cmd = [
            "bash",
            "scripts/start_auto_research_agent.sh",
            "--non-interactive",
            "--config",
            entry["config"],
            *extra,
        ]
        if attempts:
            cmd += ["--resume"]
        attempts.append(dict(started=time.time(), number=len(attempts) + 1, kind=status, **candidate))
        persist(folder / "attempts.json", {"attempts": attempts})
        with (folder / f"launch-{len(attempts):02}.log").open("ab") as log:
            flags = (dict(RAX_FAIR_CANDIDATE_CHECKPOINTS="1", RAX_FAIR_GATEWAY_AUDIT="1")
                     if (session / "candidate-policy.json").is_file() else {})
            child = subprocess.Popen(
                cmd,
                cwd=PROJECT,
                env=dict(env, RAX_FAIR_IDLE_CONDITION=c["id"], RAX_FAIR_IDLE_ATTEMPT=str(len(attempts)), **flags),
                pass_fds=(owner.fileno(),),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        attempts[-1]["pid"] = child.pid
        persist(folder / "attempts.json", {"attempts": attempts})
        return True


def pin(study, manifest_path, *, write):
    path = study / "manifest-binding.json"
    content = {"sha256": sha(manifest_path)}
    if path.exists():
        require(read(path) == content, "Campaign manifest changed after first launch")
    elif write:
        persist(path, content)


def close_batch(root, manifest, batch):
    from services.libero_pro.campaign_memory import close_batch as close_memory

    group = [c for c in manifest["conditions"] if c["batch"] == batch]
    sessions = {}
    for c in group:
        folder = condition_folder(root, c)
        result = read(folder / "result.json")
        checked = checked_result(folder, c)
        require(checked == result, "Persisted result differs from verified native evidence")
        sessions[c["id"]] = Path(result["session"])
    close_memory(root, manifest, batch, sessions)
    return {
        "batch": batch,
        "results": {c["id"]: sha(condition_folder(root, c) / "result.json") for c in group},
    }


def pilot_gate(root, manifest, manifest_path, *, create=False):
    proof = root / "pilot-gate.json"
    if not create and not proof.exists():
        return False
    expected = {
        "manifest_sha256": sha(manifest_path),
        "pilot": manifest["pilot"],
        "results": {cid: sha(root / "conditions" / cid / "result.json") for cid in manifest["pilot"]},
    }
    if create:
        close_batch(root, manifest, 0)
        if not proof.exists():
            persist(proof, expected)
    require(read(proof) == expected, "Pilot gate no longer matches verified condition results")
    return True


def snapshot(args, manifest):
    rows = {c["id"]: live_row(args.root, c) for c in manifest["conditions"]}
    return {
        "at": time.time(),
        "active": [i for i, r in rows.items() if r["status"] == "running"],
        "verified": sum(r["status"] == "verified" for r in rows.values()),
        "conditions": rows,
    }


def tick(args, manifest):
    serial = manifest.get("schema") == 2
    if serial:
        require(args.phase == "serial" and args.parallel == 1, "Serial campaign permits exactly one worker")
    if args.phase == "full":
        require(
            pilot_gate(args.root, manifest, args.manifest),
            "Five verified pilot conditions and approve receipt required",
        )
    smoke = read(PROJECT / "runtime/fair-smoke/acceptance.json")
    require(
        smoke.get("schema") == ("rax_libero_serial_smoke_v2" if serial else "rax_libero_fair_smoke_v1")
        and smoke.get("ok") is True,
        "Fair native smoke gate is incomplete",
    )
    report = snapshot(args, manifest)
    rows = report["conditions"]
    drain_path = args.root / "drain.json"
    allowed = None
    if drain_path.exists():
        drain = read(drain_path)
        allowed = set(drain["finish_conditions"])
        require(drain["manifest_sha256"] == sha(args.manifest) and allowed <= rows.keys(),
                "Drain receipt does not match this campaign")
        require(set(report["active"]) <= allowed, "Unexpected active condition during drain")
        report["finish_conditions"] = sorted(allowed)
        if all(rows[key]["status"] == "verified" for key in allowed):
            return dict(report, phase=args.phase, scheduler="paused")
    indices = range(len(manifest["conditions"])) if serial else (range(1, 16) if args.phase == "full" else [0])
    batch = None
    for idx in indices:
        group = [c for c in manifest["conditions"] if c["batch"] == idx]
        if all(rows[c["id"]]["status"] == "verified" for c in group):
            if not (args.root / f"batch-{idx:02d}-validated.json").is_file():
                try:
                    closed = close_batch(args.root, manifest, idx)
                except InteractiveReview as exc:
                    ident = exc.report["condition"]
                    persist(args.root / "conditions" / ident / "interactive-diagnostic.json", exc.report)
                    rows[ident].update(status="needs_review", interactive_disposition=exc.report["disposition"])
                    return dict(report, phase=args.phase, batch=idx, scheduler="needs_review", blocked=[ident])
                persist(args.root / f"batch-{idx:02d}-validated.json", closed)
        else:
            batch = idx
            break
    report["phase"], report["batch"] = args.phase, batch
    if batch is None:
        report["scheduler"] = "complete"
        return report
    if serial:
        require(all(key == group[0]["id"] for key in report["active"]), "Unexpected concurrent condition")
    if allowed is not None:
        group = [c for c in group if c["id"] in allowed]
    for c in group:
        r = rows[c["id"]]
        if r["status"] in {"retryable", "needs_review", recovery.REWIND, recovery.CHECKPOINT_RESUME} and "session" in r:
            session = Path(r["session"])
            folder = condition_folder(args.root, c)
            if (session / "candidate-policy.json").is_file():
                try:
                    state = read(session / "state.json")
                    if not (state.get("submission") or state.get("formal_reserved") or state.get("formal_batch")):
                        action = recovery.action(session, folder, read(folder / "attempts.json")["attempts"], settle=True)
                        r.update(action)
                        limit = None
                        if (args.root / "task-restart-policy.json").is_file():
                            from harness.deepseek_cli.candidate_frontier import current
                            directory = current(session)
                            if directory is not None:
                                limit = recovery.round_limit_receipt(session, folder, directory)
                        if limit:
                            from scripts.libero_task_restart import archive_failed_attempt
                            archive_failed_attempt(args.root, c, session, limit)
                            rows[c["id"]] = r = live_row(args.root, c)
                        elif r["status"] == recovery.REWIND:
                            recovery.rewind(folder, session, r)
                            rows[c["id"]] = r = live_row(args.root, c)
                except (ValueError, KeyError, OSError, TypeError, RuntimeError) as exc:
                    r.update(status="needs_review", reason=f"candidate_recovery_{type(exc).__name__}")
        if r["status"] == "task_restart_pending":
            try:
                open_new_task_attempt(args.root, c)
                rows[c["id"]] = r = live_row(args.root, c)
            except (ValueError, KeyError, OSError, TypeError, RuntimeError) as exc:
                r.update(status="needs_review", reason=f"task_restart_{type(exc).__name__}")
        if r["status"] == "ready_to_verify":
            folder = condition_folder(args.root, c)
            try:
                diag = {}
                result = checked_result(folder, c, interactive_report=diag)
                persist(folder / "interactive-diagnostic.json", diag)
                persist(folder / "result.json", result)
                r.update(status="verified", success=result["success"], total=5)
            except InteractiveReview as exc:
                persist(folder / "interactive-diagnostic.json", exc.report)
                r.update(status="needs_review", interactive_disposition=exc.report["disposition"])
            except (ValueError, KeyError, OSError, TypeError, RuntimeError) as exc:
                # Only our fixed validation reasons are reported. Raw author logs stay private.
                r.update(status="invalid_evidence", reason=str(exc)[:240])
    blocked = [c["id"] for c in group if rows[c["id"]]["status"] in {"invalid_evidence", "needs_review"}]
    if blocked:
        return dict(report, scheduler="needs_review", blocked=blocked)
    candidates = [
        c for c in group if rows[c["id"]]["status"] in {"pending", "retryable", "formal_checkpoint_pending",
                                                       recovery.CHECKPOINT_RESUME}
    ]
    env = extra = None
    # Take one free-resource sample before the burst. Reserve new slots together.
    active_count = len(report["active"])
    if candidates and active_count < args.parallel:
        sample = probe()
        report["resources_gib"] = sample
        for c in candidates[: max(0, args.parallel - active_count)]:
            blocked_resources = pressure(sample, len(report["active"]), args)
            if blocked_resources:
                report["resource_pressure"] = blocked_resources
                break
            if env is None:
                env, extra = environment(args)
            if launch(args.root, manifest, c, args, env, extra, rows[c["id"]]["status"]):
                rows[c["id"]] = live_row(args.root, c)
                report["active"].append(c["id"])
    return dict(report, scheduler="draining" if allowed is not None else "monitoring")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "run", "approve"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--phase", choices=("pilot", "full", "serial"), default="pilot")
    parser.add_argument("--parallel", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--login-source", type=Path, default=DEFAULT_LOGIN)
    parser.add_argument("--simulator-env", type=Path, default=DEFAULT_SIM)
    parser.add_argument("--poll", type=int, default=45)
    parser.add_argument("--retry-delay", type=int, default=300)
    parser.add_argument("--disk-floor", type=float, default=16)
    parser.add_argument("--disk-per-job", type=float, default=16)
    parser.add_argument("--ram-floor", type=float, default=8)
    parser.add_argument("--ram-per-job", type=float, default=5)
    parser.add_argument("--vram-floor", type=float, default=6)
    parser.add_argument("--vram-per-job", type=float, default=3)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.manifest = args.manifest.resolve()
    manifest = checked_manifest(args.manifest)
    if args.command != "status":
        require((manifest["schema"] == 2) == (args.phase == "serial"), "Campaign phase and manifest differ")
        if args.phase == "serial":
            require(args.parallel == 1 and args.command == "run", "Serial run requires --parallel 1")
    require(args.root == DEFAULT_ROOT.resolve(), "Dedicated study root required")
    require(
        args.poll >= 1
        and args.retry_delay >= 0
        and all(
            getattr(args, k) > 0
            for k in ("disk_floor", "disk_per_job", "ram_floor", "ram_per_job", "vram_floor", "vram_per_job")
        ),
        "Invalid resource reserves",
    )
    os.umask(0o077)
    if args.command == "status":
        pin(args.root, args.manifest, write=False)
        print(json.dumps(snapshot(args, manifest)))
        return
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with lease(args.root / "scheduler.lock") as lock:
        require(lock, "Another campaign scheduler is active")
        pin(args.root, args.manifest, write=True)
        if args.command == "approve":
            pilot_gate(args.root, manifest, args.manifest, create=True)
            print(json.dumps({"pilot_gate": "verified", "conditions": manifest["pilot"]}))
            return
        while True:
            report = tick(args, manifest)
            persist(args.root / "status.json", report)
            if args.once or report["scheduler"] in {"complete", "paused", "needs_review"}:
                print(json.dumps({k: v for k, v in report.items() if k != "conditions"}))
                if report["scheduler"] == "needs_review":
                    raise SystemExit(2)
                return
            time.sleep(args.poll)


if __name__ == "__main__":
    if sys.argv[1:2] == ["exec-serial-author"]:
        exec_serial_author(sys.argv[2:])
    else:
        main()
