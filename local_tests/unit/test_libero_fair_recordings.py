"""Local recovery tests. The only subprocess in the real transfer is SSH/rsync, mocked here."""

from argparse import Namespace
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import libero_fair_recordings as r


class TestFairRecordings(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.root = Path(ctx.enter_context(tempfile.TemporaryDirectory()))
        self.study = self.root / r.STUDY
        self.c = {"id": "goal-0-swap"}
        self.folder = self.study / "conditions" / self.c["id"]
        self.folder.mkdir(parents=True)
        self.session = self.root / "session"
        self.session.mkdir()
        # A valid development checkpoint without a shared note.
        bundle = self.session / "bundles" / "v1"
        bundle.mkdir(parents=True)
        (bundle / "package.json").write_text(json.dumps({"stage": "exploration_end", "frozen_at": 1}))
        (self.session / "state.json").write_text(json.dumps({
            "submission": {"selection": {"sha256": "a" * 64, "success_count": 1}},
            "exploration_checkpoint": {"bundle": "1"},
            "bundles": {"1": {"directory": "v1", "files": {}}},
            "formal_batch": {"started": 2}
        }))
        self.meta = {"id": self.c["id"], "status": "verified"}
        (self.folder / "result.json").write_text(json.dumps(self.meta))
        self.expected = {
            "mcp.jsonl": b'{"jsonrpc":"2.0"}\n',
            "native/workspace/runtime/frames/x.txt": b"same physics frame",
            ("published/runs/controller-" + "f" * 32 + "/calls/4.json"): b'{"method":"wait"}',
            ("published/runs/controller-" + "f" * 32 + "/frames/42.png"): b"pixels",
        }
        for key, value in self.expected.items():
            p = self.session / key
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(value)
        (self.session / "operator-input.json").write_text("private test config")
        ctx.enter_context(patch.object(r.fair, "PROJECT", self.root))
        ctx.enter_context(patch.object(r.fair, "checked_manifest", return_value={"conditions": [self.c]}))
        ctx.enter_context(patch.object(r.fair, "pin"))
        ctx.enter_context(
            patch.object(r.fair, "binding", return_value=(self.session, {"config_sha256": "a" * 64}))
        )
        ctx.enter_context(patch.object(r.fair, "checked_result", return_value=self.meta))

    def op(self, name, sha=None):
        buf = io.StringIO()
        with redirect_stdout(buf):
            r.remote_action(Namespace(command=name, condition=self.c["id"], confirm_sha256=sha))
        return json.loads(buf.getvalue())

    def test_verified_roundtrip_reclaim_is_idempotent_keep_nonrecordings(self):
        meta = self.op("pack")
        store = Path(meta["store"])
        cold = self.root / "cold-recordings.zip"
        original = (store / r.NAME).read_bytes()
        cold.write_bytes(original)
        self.assertEqual(sha256(original).hexdigest(), meta["sha256"])
        with self.assertRaisesRegex(ValueError, "digest differs"):
            self.op("reclaim", "0" * 64)
        for key in self.expected:
            self.assertTrue((self.session / key).is_file())
        self.op("reclaim", meta["sha256"])
        self.assertFalse((store / r.NAME).exists())
        self.assertTrue((self.session / "operator-input.json").is_file())
        self.assertFalse(self.op("pack")["has_image"])
        self.op("reclaim", meta["sha256"])
        for key in self.expected:
            self.assertFalse((self.session / key).exists())
        (store / r.NAME).write_bytes(cold.read_bytes())
        self.op("unpack")
        self.assertEqual({k: (self.session / k).read_bytes() for k in self.expected}, self.expected)

    def test_live_session_and_forged_native_result_refused(self):
        with r.fair.lease(self.session / "launch.lock"), self.assertRaisesRegex(ValueError, "Active worker"):
            self.op("pack")
        with (
            patch.object(r.fair, "checked_result", return_value={"status": "unverified"}),
            self.assertRaisesRegex(ValueError, "not a verified"),
        ):
            self.op("pack")
        self.assertFalse((self.folder / "closed-recordings").exists())


if __name__ == "__main__":
    unittest.main()
