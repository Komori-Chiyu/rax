import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import init_libero_serial_campaign as init
from scripts import libero_fair_campaign as runner
from services.libero_pro import campaign_memory as memory


def test_author_context_amendment_is_scoped_and_pinned(tmp_path):
    digest = "a" * 64
    first = {"id": "libero_object_0_swap", "batch": 0}
    second = {"id": "libero_object_0_task", "batch": 1}
    env = {"RAX_DSH_CHAT_SUMMARY_TOKENS": "16384"}
    assert runner.condition_author_context(tmp_path, first, env) == env
    runner.persist(tmp_path / "manifest-binding.json", {"sha256": digest})
    policy = dict(manifest_sha256=digest, effective_from_ordinal=2,
                  previous={"window_tokens": 98304, "compact_at_tokens": 32768},
                  updated={"window_tokens": 1000000, "compact_at_tokens": 250000})
    path = tmp_path / "author-context-policy.json"
    runner.persist(path, policy)
    old = runner.condition_author_context(tmp_path, first, env)
    assert old["RAX_DSH_CHAT_CONTEXT_TOKENS"] == "98304"
    assert old["RAX_DSH_CHAT_COMPACT_AT_TOKENS"] == "32768"
    new = runner.condition_author_context(tmp_path, second, env)
    assert new == dict(env, RAX_DSH_CHAT_CONTEXT_TOKENS="1000000", RAX_DSH_CHAT_COMPACT_AT_TOKENS="250000")
    assert runner.condition_author_context(tmp_path, second, env) == new
    policy["updated"]["compact_at_tokens"] = 229520
    runner.persist(path, policy)
    with pytest.raises(ValueError, match="changed for a started condition"):
        runner.condition_author_context(tmp_path, second, env)
    runner.persist(path, dict(policy, manifest_sha256="b" * 64))
    with pytest.raises(ValueError, match="another manifest"):
        runner.condition_author_context(tmp_path, first, env)
    path.unlink()
    with pytest.raises(ValueError, match="Missing author context policy"):
        runner.condition_author_context(tmp_path, second, env)


def test_fresh_author_process_applies_settings_to_its_bound_condition(tmp_path, monkeypatch):
    condition = {"id": "libero_object_0_task", "batch": 1}
    manifest = {"schema": 2, "conditions": [condition]}
    runner.persist(tmp_path / "manifest.json", manifest)
    digest = runner.sha(tmp_path / "manifest.json")
    runner.persist(tmp_path / "manifest-binding.json", {"sha256": digest})
    runner.persist(tmp_path / "author-context-policy.json", dict(manifest_sha256=digest, effective_from_ordinal=2,
                   updated=dict(window_tokens=1000000, compact_at_tokens=250000)))
    folder = runner.condition_folder(tmp_path, condition)
    folder.mkdir(parents=True)
    runner.persist(folder / "session.json", {"config": "bound.json"})
    monkeypatch.setattr(runner, "DEFAULT_ROOT", tmp_path)
    monkeypatch.setattr(runner, "checked_manifest", lambda p: runner.read(p))
    monkeypatch.setenv("RAX_FAIR_IDLE_CONDITION", condition["id"])
    monkeypatch.setenv("RAX_DSH_CHAT_CONTEXT_TOKENS", "98304")
    with patch.object(runner.os, "execve") as execute:
        with pytest.raises(ValueError, match="does not match"):
            runner.exec_serial_author(["--config", "unbound.json"])
        execute.assert_not_called()
        runner.exec_serial_author(["--config", "bound.json", "--resume"])
        program, argv, env = execute.call_args.args
        assert argv == [program, "-m", "harness.codex_cli.auto_research", "--config", "bound.json", "--resume"]
        assert (env["RAX_DSH_CHAT_CONTEXT_TOKENS"], env["RAX_DSH_CHAT_COMPACT_AT_TOKENS"]) == ("1000000", "250000")


def test_order_memory_and_parallel_limit(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    def asset(task, collection):
        family, num = task.rsplit("_", 1)
        variant = "swap" if collection in (13, 14) else "task"
        path = assets / f"{family}_{variant}" / num
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"task {num} variant {variant}")
        return path

    monkeypatch.setattr(init.runner, "DEFAULT_ROOT", tmp_path)
    monkeypatch.setattr(init.tasks, "bddl_path", asset)
    monkeypatch.setattr(init.tasks, "instruction", lambda task, col: task)
    init.main()
    path = tmp_path / "manifest.json"
    manifest = runner.checked_manifest(path)
    rows = manifest["conditions"]
    assert [rows[i]["id"] for i in [0, 1, 19, 20, 40, 60, 79]] == [
        "libero_object_0_swap", "libero_object_0_task", "libero_object_9_task", "libero_goal_0_swap",
        "libero_spatial_0_swap", "libero_10_0_swap", "libero_10_9_task"]
    session = tmp_path / "session"
    session.mkdir()
    memory.stage_session(tmp_path, manifest, rows[0], session)
    initial = json.loads((session / memory.INPUT).read_bytes())
    assert initial["entries"] == [] and initial["previous_condition"] is None
    assert json.loads((tmp_path/"memory/before/01-libero_object_0_swap.json").read_bytes()) == initial
    note = {"text": "Use the wrist camera", "sha256": hashlib.sha256(b"Use the wrist camera").hexdigest()}
    with patch.object(memory, "nominated_entry", return_value=(note, {"condition": rows[0]["id"]})):
        memory.close_batch(tmp_path, manifest, 0, {rows[0]["id"]: session})
    second = tmp_path / "second"
    second.mkdir()
    memory.stage_session(tmp_path, manifest, rows[1], second)
    before = json.loads((tmp_path/"memory/before/02-libero_object_0_task.json").read_bytes())
    assert before["entries"] == [note] and before["previous_condition"] == rows[0]["id"]
    assert before["previous_record_sha256"] == runner.sha(tmp_path/"memory/batch-00.json")
    with pytest.raises(ValueError, match="exactly one worker"):
        runner.tick(SimpleNamespace(phase="serial", parallel=2), manifest)
    rows[0], rows[1] = rows[1], rows[0]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Serial campaign order"):
        runner.checked_manifest(path)
