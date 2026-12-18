#!/usr/bin/env python3
"""Move closed paired LIBERO recording copies into a byte-verified operator cold store.

On the local workstation use offload --condition ID --cold /absolute/cold/path.
--reclaim authorizes remote cleanup only after local full-file verification. Bring
the local bytes back with restore --condition ID --cold /absolute/cold/path.
Native verdicts, sessions, bundle code and author history stay on the remote host.
"""

import argparse
import hashlib
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import libero_fair_campaign as fair
from scripts import recording_archive as arc
from services.libero_pro.campaign_memory import nominated_entry

REMOTE = os.environ.get("RAX_RECORDING_REMOTE_ROOT", "")
STUDY = "runtime/fair-campaign"
NAME = arc.images.ARCHIVE


def remote_action(args):
    study = (fair.PROJECT / STUDY).resolve()
    manifest_path = study / "manifest.json"
    manifest = fair.checked_manifest(manifest_path)
    fair.pin(study, manifest_path, write=False)
    c = next(row for row in manifest["conditions"] if row["id"] == args.condition)
    folder = fair.condition_folder(study, c)
    session, entry = fair.binding(folder, c)
    store = arc.safe_path(folder, "closed-recordings")
    with ExitStack() as locks:
        for path in (
            folder / "recordings.lock",
            folder / "worker.lock",
            session / "launch.lock",
            session / "owner.lock",
        ):
            arc.lock(locks, path)
        result = fair.read(folder / "result.json")
        fair.require(result == fair.checked_result(folder, c), "Source is not a verified completed condition")
        identity = dict(
            sid=session.name,
            id=c["id"],
            config_sha256=entry["config_sha256"],
            result_sha256=fair.sha(folder / "result.json"),
        )
        if not store.exists():
            fair.require(args.command == "pack", "Archive was not built")
            stage = arc.safe_path(folder, ".closed-recordings-building")
            stage.mkdir(mode=0o700, exist_ok=True)
            for partial in stage.iterdir():
                fair.require(
                    partial.name in {NAME, arc.MANIFEST, "." + arc.MANIFEST + ".tmp"}
                    and not partial.is_symlink()
                    and partial.is_file()
                    and partial.stat().st_nlink == 1,
                    "Unsafe interrupted archive",
                )
                partial.unlink()
            arc.build(session, stage, identity, deduplicate_images=True)
            os.rename(stage, store)
            arc.sync_dir(folder)
        receipt = fair.read(store / arc.MANIFEST)
        fair.require(
            receipt["identity"] == identity and receipt["format"] == arc.images.FORMAT,
            "Archive identity differs",
        )
        image = arc.safe_path(store, NAME)
        if args.command == "reclaim":
            fair.require(args.confirm_sha256 == receipt["archive_sha256"], "Cold-copy digest differs")
            if image.exists():
                arc.verify(store, receipt)
                nomination = nominated_entry(session, c)
                arc.reclaim(session, store, receipt)
                try:
                    fair.require(
                        fair.checked_result(folder, c) == result
                        and nominated_entry(session, c) == nomination,
                        "Post-offload scoring or memory nomination changed",
                    )
                except Exception:
                    # The independently verified remote archive still exists: undo only the recording
                    # removal; the local cold copy also remains in place.
                    arc.restore_all(session, store, receipt)
                    raise
                nomination_sha = hashlib.sha256(json.dumps(nomination, sort_keys=True).encode()).hexdigest()
                arc.metadata(
                    store,
                    "offloaded.json",
                    {
                        "archive_sha256": args.confirm_sha256,
                        "condition": c["id"],
                        "sid": session.name,
                        "config_sha256": entry["config_sha256"],
                        "result_sha256": identity["result_sha256"],
                        "manifest_sha256": fair.sha(store / arc.MANIFEST),
                        "verified_after_reclaim": True,
                        "nomination_sha256": nomination_sha,
                        "time": time.time(),
                    },
                )
                image.unlink()
                arc.sync_dir(store)
            else:
                fair.require(
                    fair.read(store / "offloaded.json")["archive_sha256"] == args.confirm_sha256
                    and fair.read(store / "transaction.json")["phase"] == "reclaimed",
                    "Incomplete remote archive cleanup",
                )
        elif args.command == "unpack":
            arc.verify(store, receipt)
            arc.restore_all(session, store, receipt)
        elif image.exists():
            arc.verify(store, receipt)
        else:
            fair.require(
                fair.read(store / "offloaded.json")["archive_sha256"] == receipt["archive_sha256"],
                "Missing archive",
            )
        release = {
            "sid": session.name,
            "id": c["id"],
            "store": str(store),
            "sha256": receipt["archive_sha256"],
            "size": receipt["archive_bytes"],
            "has_image": image.is_file(),
            "manifest_sha256": fair.sha(store / arc.MANIFEST),
        }
        if args.command == "reclaim":
            release["post_reclaim"] = fair.read(store / "offloaded.json")
        print(json.dumps(release))


def workstation(args):
    condition = args.condition
    fair.require(
        re.fullmatch(r"[A-Za-z0-9_-]{1,90}", condition)
        and re.fullmatch(r"[a-zA-Z0-9_.@-]+", args.ssh)
        and not args.ssh.startswith("-"),
        "Invalid SSH host or condition",
    )

    def operator(action, *extra):
        cmd = [
            "nice",
            "-n",
            "14",
            "ionice",
            "-c",
            "3",
            str(Path(REMOTE) / "runtime/envs/host/bin/python"),
            "-B",
            str(Path(REMOTE) / "scripts/libero_fair_recordings.py"),
            action,
            "--condition",
            condition,
            *extra,
        ]
        reply = subprocess.check_output(["ssh", "-o", "BatchMode=yes", args.ssh, shlex.join(cmd)], text=True)
        return json.loads(reply)

    def copy(source, dest):
        subprocess.run(["rsync", "--protect-args", "--partial", "--", str(source), str(dest)], check=True)

    meta = operator("pack")
    expected = Path(REMOTE) / STUDY / "conditions" / condition / "closed-recordings"
    fair.require(
        meta["id"] == condition and fair.SID.fullmatch(meta["sid"]) and Path(meta["store"]) == expected,
        "Archive points outside the current campaign",
    )
    cold = args.cold.resolve()
    fair.require(cold.is_dir(), "Cold storage directory must exist")
    destination = cold / condition / meta["sid"]
    fair.require(destination.resolve() == destination, "Unexpected cold store symlink")
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    with fair.lease(destination / "offload.lock") as lock:
        fair.require(lock, "Another cold transfer is active")
        for name, digest in ((arc.MANIFEST, meta["manifest_sha256"]), (NAME, meta["sha256"])):
            local = destination / name
            if not local.exists() or fair.sha(local) != digest:
                fair.require(
                    args.command == "offload" and (name != NAME or meta["has_image"]),
                    "Neither verified local bytes nor a remote copy is available",
                )
                fair.require(
                    shutil.disk_usage(cold).free > meta["size"] + 2 * fair.GIB, "Insufficient cold capacity"
                )
                scratch = destination / ("." + name + ".partial")
                copy(f"{args.ssh}:{expected / name}", scratch)
                fair.require(fair.sha(scratch) == digest, "Transferred file digest differs")
                os.replace(scratch, local)
        archived = fair.read(destination / arc.MANIFEST)
        fair.require(
            archived["identity"]["sid"] == meta["sid"] and archived["identity"]["id"] == condition,
            "Cold archive metadata differs",
        )
        arc.verify(destination, archived)
        if args.command == "restore":
            if not meta["has_image"]:
                copy(destination / NAME, f"{args.ssh}:{expected / NAME}")
            operator("unpack")
        elif args.reclaim:
            for path in (destination / arc.MANIFEST, destination / NAME):
                with path.open("rb") as f:
                    os.fsync(f.fileno())
            arc.sync_dir(destination)
            freed = operator("reclaim", "--confirm-sha256", meta["sha256"])
            recovery = freed["post_reclaim"]
            fair.require(
                recovery["verified_after_reclaim"]
                and recovery["archive_sha256"] == meta["sha256"]
                and recovery["manifest_sha256"] == meta["manifest_sha256"],
                "Post-offload receipt mismatch",
            )
            fair.persist(
                destination / "migration.json",
                dict(
                    **recovery,
                    cold_path=str(destination / NAME),
                    local_files_verified=sum(r[0] == "file" for r in archived["entries"].values()),
                ),
            )
        print(
            json.dumps(
                dict(
                    condition=condition,
                    sid=meta["sid"],
                    sha256=meta["sha256"],
                    bytes=meta["size"],
                    archive=str(destination / NAME),
                    operation=args.command,
                    reclaimed=args.reclaim,
                )
            )
        )


def storage_sample(args):
    # Only small operator-owned receipts are read. Old studies are outside this scope.
    program = """import json,shutil,sys
from pathlib import Path
root=Path(sys.argv[1]); verified=[]
for p in sorted((root/'conditions').glob('*/result.json'),key=lambda p:p.stat().st_mtime):
 row=json.loads(p.read_bytes())
 if row.get('status')=='verified' and not (p.parent/'closed-recordings/offloaded.json').exists():
  verified.append(p.parent.name)
print(json.dumps(dict(free=shutil.disk_usage(root).free,verified=verified)))
"""
    cmd = shlex.join(["python3", "-c", program, str(Path(REMOTE) / STUDY)])
    raw = subprocess.check_output(["ssh", "-o", "BatchMode=yes", args.ssh, cmd], text=True, timeout=30)
    return json.loads(raw)


def watch(args):
    # A missing external mount must never redirect many gigabytes onto the local root disk.
    fair.require(
        args.cold.resolve().is_dir() and os.stat(args.cold).st_dev != os.stat("/").st_dev,
        "The cold drive must be mounted",
    )
    fair.require(0 < args.threshold < args.target and args.poll >= 1, "Invalid storage monitor thresholds")
    with fair.lease(args.cold / "monitor.lock") as owner:
        fair.require(owner, "Storage monitor is already active")
        draining = False
        while True:
            try:
                row = storage_sample(args)
                free = row["free"] / fair.GIB
                draining = (free < args.target) if draining else (free < args.threshold)
                status = {
                    "updated": time.time(),
                    "remote_free_gib": round(free, 2),
                    "eligible": len(row["verified"]),
                    "threshold_crossed": draining,
                    "reclaim_enabled": args.reclaim,
                    "local_free_gib": round(shutil.disk_usage(args.cold).free / fair.GIB, 2),
                }
                fair.persist(args.cold / "capacity.json", status)
                if args.reclaim and draining and not row["verified"] and free < args.threshold:
                    fair.persist(
                        args.cold / "storage-hold.json", {**status, "reason": "no_verified_condition"}
                    )
                    return
                if args.reclaim and draining and row["verified"]:
                    candidate = argparse.Namespace(**vars(args))
                    candidate.command = "offload"
                    candidate.condition = row["verified"][0]
                    candidate.reclaim = True
                    try:
                        workstation(candidate)
                    except Exception as exc:
                        fair.persist(
                            args.cold / "storage-hold.json",
                            {
                                **status,
                                "reason": "transfer_or_verification_failure",
                                "condition": candidate.condition,
                                "error_type": type(exc).__name__,
                            },
                        )
                        raise RuntimeError("Rolling migration stopped; inspect storage-hold.json") from exc
                    if not args.once:
                        continue
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
                # Keep a small diagnostic only. Native author output cannot enter this report.
                fair.persist(
                    args.cold / "capacity.json",
                    {
                        **fair.read(args.cold / "capacity.json", {}),
                        "last_probe_failed": time.time(),
                        "error_type": type(exc).__name__,
                        "transfer_returncode": getattr(exc, "returncode", None),
                    },
                )
                if args.once:
                    raise
            if args.once:
                return
            time.sleep(args.poll)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("watch", "offload", "restore", "pack", "reclaim", "unpack"))
    parser.add_argument("--condition")
    parser.add_argument("--threshold", type=float, default=56)
    parser.add_argument("--target", type=float, default=70)
    parser.add_argument("--poll", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--cold", type=Path)
    parser.add_argument("--ssh", default=os.environ.get("RAX_RECORDING_SSH", ""))
    parser.add_argument("--reclaim", action="store_true")
    parser.add_argument("--confirm-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    if args.command in {"watch", "offload", "restore"}:
        fair.require(Path(REMOTE).is_absolute() and re.fullmatch(r"[a-zA-Z0-9_.@-]+", args.ssh)
                     and not args.ssh.startswith("-"), "Set RAX_RECORDING_REMOTE_ROOT and --ssh")
    if args.command == "watch":
        fair.require(args.cold is not None, "Specify the mounted cold storage path")
        watch(args)
        raise SystemExit(0)
    fair.require(args.condition, "Specify the condition")
    if args.command in {"offload", "restore"}:
        fair.require(args.cold is not None, "Specify the local cold storage path")
        workstation(args)
    else:
        remote_action(args)
