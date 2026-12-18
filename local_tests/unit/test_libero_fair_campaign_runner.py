from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from scripts import libero_fair_campaign as runner


def manifest():
    pairs = [
        (f"libero_{suite}_{n}", variation)
        for suite in ("goal", "object", "spatial", "10")
        for n in range(10)
        for variation in ("swap", "task")
    ]
    pairs = runner.PILOT + [p for p in pairs if p not in runner.PILOT]
    rows = []
    for i, (task, var) in enumerate(pairs):
        dev, formal = runner.PAIRS[var]
        rows.append(
            dict(
                id=f"{task}_{var}",
                task=task,
                perturbation=var,
                batch=i // 5,
                dev_collection=dev,
                formal_collection=formal,
            )
        )
    return dict(schema=1, conditions=rows, pilot=[c["id"] for c in rows[:5]])


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class TestFairRunner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.m = manifest()
        self.path = self.root / "manifest.json"
        dump(self.path, self.m)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(runner, "PROJECT", self.root))
        dump(
            self.root / "runtime/fair-smoke/acceptance.json",
            {"schema": "rax_libero_fair_smoke_v1", "ok": True},
        )
        self.args = Namespace(
            root=self.root,
            manifest=self.path,
            phase="pilot",
            parallel=2,
            ram_floor=8,
            ram_per_job=5,
            vram_floor=6,
            vram_per_job=3,
            disk_floor=16,
            disk_per_job=16,
        )

    def test_manifest_frozen_and_locked_order(self):
        self.assertEqual(runner.checked_manifest(self.path), self.m)
        runner.pin(self.root, self.path, write=True)
        self.m["conditions"][0]["id"] = "x"
        dump(self.path, self.m)
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            runner.pin(self.root, self.path, write=False)
        with self.assertRaisesRegex(ValueError, "Pilot differs"):
            runner.checked_manifest(self.path)

    def test_full_never_crosses_unapproved_pilot(self):
        self.args.phase = "full"
        with patch.object(runner, "launch") as launch, self.assertRaisesRegex(ValueError, "Five verified"):
            runner.tick(self.args, self.m)
        launch.assert_not_called()

    def test_zero_success_pilot_passes_if_evidence_verified(self):
        for c in self.m["conditions"][:5]:
            dump(runner.condition_folder(self.root, c) / "result.json", {"status": "verified", "success": 0})
        with patch.object(runner, "close_batch") as close:
            self.assertTrue(runner.pilot_gate(self.root, self.m, self.path, create=True))
        close.assert_called_once()
        c = self.m["conditions"][0]
        dump(runner.condition_folder(self.root, c) / "result.json", {"status": "verified", "success": 1})
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            runner.pilot_gate(self.root, self.m, self.path)

    def test_pilot_two_slots_and_low_disk_blocks_without_model(self):
        with (
            patch.object(runner, "probe", return_value={"disk": 86, "ram": 58, "vram": 39}),
            patch.object(runner, "environment", return_value=({}, [])),
            patch.object(runner, "launch", return_value=True) as launch,
        ):
            result = runner.tick(self.args, self.m)
            self.assertEqual(result["active"], self.m["pilot"][:2])
            self.assertEqual(launch.call_count, 2)
        with (
            patch.object(runner, "probe", return_value={"disk": 29, "ram": 58, "vram": 39}),
            patch.object(runner, "environment") as env,
        ):
            self.assertIn("disk", runner.tick(self.args, self.m)["resource_pressure"])
            env.assert_not_called()

    def test_retries_only_open_sid_with_proven_external_failure(self):
        session = self.root / "sid"
        err = session / "dsh-home/rax-error.json"
        dump(err, {"error": "pi-ai stream idle timeout after 300000ms"})
        dump(session / "agent-lifecycle.json", dict(status="exited", returncode=1, finished_at=101))
        self.assertFalse(runner.transport_retry(session, {}, since=100))
        dump(err.parent / "rax-session.json", {"session_id": "synthetic-sid"})
        self.assertFalse(runner.transport_retry(session, {}, since=100))
        proof = {"terminal_at_ms": 100900, "requests": [{"request_at_ms": 100100}]}
        with patch("harness.deepseek_cli.fair_idle.evidence", return_value=proof) as evidence:
            self.assertTrue(runner.transport_retry(session, {}, since=100))
            evidence.assert_called_once_with(err.parent, "synthetic-sid", latest_retry_since=100000)
            self.assertFalse(runner.transport_retry(session, {"formal_reserved": True}, since=100))
            self.assertFalse(runner.transport_retry(session, {}, since=102))
            dump(err, {"error": "HTTP 401 unauthorized"})
            self.assertFalse(runner.transport_retry(session, {}, since=100))
        for error in ("controller bug", "sum 0 of 5", "model produced invalid JSON"):
            dump(err, {"error": error})
            self.assertFalse(runner.transport_retry(session, {}, since=100))

    def test_wire_limits_and_heldout_cutoff(self):
        p = self.root / "dsh-home/request-audit.jsonl"
        row = {
            "at": 3,
            "model": runner.MODEL,
            "endpoint": runner.URL + "/chat/completions",
            "reasoning_effort": "high",
            "output_limit_mode": "provider-default",
            "output_limit_fields": [],
            "max_tokens": None,
        }
        dump(p, row)
        self.assertEqual(runner.wire_proof(self.root, 4)["count"], 1)
        with self.assertRaisesRegex(ValueError, "after formal"):
            runner.wire_proof(self.root, 3)
        dump(p, dict(row, reasoning_effort="max"))
        with self.assertRaisesRegex(ValueError, "effort must be high"):
            runner.wire_proof(self.root, 4)
        row["output_limit_fields"] = ["max_tokens"]
        dump(p, row)
        with self.assertRaisesRegex(ValueError, "wire protocol"):
            runner.wire_proof(self.root, 4)


if __name__ == "__main__":
    unittest.main()
