#!/usr/bin/env python3
"""Operator acceptance of the paired LIBERO simulator against ASPIRE's native seeded resets.

Requires the original CAP LIBERO adapter on PYTHONPATH, the configured RAX simulator and
the operator's SAM3 service. Runs resets and one open-gripper row. Never runs an author
model or a submitted policy. The JSON receipt and per-reset artifacts stay operator-side.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from urllib.request import urlopen

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from services.libero_pro import tasks as T
from services.libero_pro.process import LiberoProProcess
from services.libero_pro.sam3 import endpoint, segment

CONDITIONS = (("libero_goal_0", 9), ("libero_goal_5", 11), ("libero_object_1", 9),
              ("libero_spatial_2", 11), ("libero_10_0", 9))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_assets(development_collections=(9, 11)):
    from cap_harness.libero.registry import LiberoSuiteRegistry

    registry = LiberoSuiteRegistry()
    counts = {}
    for offset in development_collections:
        for task in T.task_names():
            dirname = T.suite_directory(task, offset)
            index = T.official_task(task)[1]
            native = registry.resolve((dirname, index))
            bddl = T.bddl_path(task, offset)
            if sha(bddl) != sha(Path(native.bddl_path)) or T.instruction(task, offset) != native.language.lower():
                raise ValueError(f"Native asset mismatch for {dirname}:{index}")
            counts[dirname] = counts.get(dirname, 0) + 1
    return counts


def verify_reset(task, collection, seed, args, check_sam):
    from cap_harness.libero.adapter import LiberoAdapter

    suitename = T.suite_directory(task, collection)
    index = T.official_task(task)[1]
    limit = T.native_step_limit(task, collection)
    width, height = T.camera_size(collection)
    reference = LiberoAdapter(init_mode="seeded", controller="JOINT_POSITION", post_settle_steps=T.WAIT_STEPS,
                              horizon=limit, control_frequency=T.CONTROL_HZ, camera_height=height, camera_width=width)
    try:
        expected = reference.reset((suitename, index), seed)
        native_state = np.asarray(reference._env.get_sim_state(), dtype="<f8")
        state_digest = hashlib.sha256(native_state.tobytes()).hexdigest()
        joint_ref = np.asarray(expected.robot_state.joint_positions["primary"])
        source_views = {name: (obs.rgb.copy(), obs.depth_m.copy(), obs.intrinsics.copy())
                        for name, obs in expected.cameras.items()}
    finally:
        reference.close()
    process = LiberoProProcess(output_root=args.output.parent / "native")
    try:
        process.start(task=task, collection=collection, layout_id=seed, run_id=uuid.uuid4().hex, sim_gpu=args.gpu,
                      startup_timeout=300, include_depth=True, episode_timeout_seconds=0)
        obs = process.request("observe")
        if (process.metadata["native_step_limit"] != limit or process.metadata["control_frequency_hz"] != T.CONTROL_HZ
                or obs["step_id"] or obs["instruction"] != T.instruction(task, collection)):
            raise ValueError("Unexpected public reset metadata")
        private = json.loads((process.output_dir / "sim" / "reset.json").read_bytes())
        if private["layout"]["state_sha256"] != state_digest:
            raise ValueError("The simulator did not load the reference native state")
        max_joint_error = float(np.max(np.abs(np.asarray(obs["arm_joint_positions_rad"]) - joint_ref)))
        if max_joint_error > 1e-7:
            raise ValueError(f"Initial measured arm joints differ by {max_joint_error:.8g} rad")
        cameras = {}
        for name in T.CAMERAS:
            rgb, depth = obs[name], obs[name + "_depth_m"]
            rgb_ref, depth_ref, intrinsics = source_views[name]
            if rgb.shape != (512, 800, 3) or depth.shape != (512, 800) or not np.isfinite(depth).all():
                raise ValueError("Unexpected public RGB-D")
            matrix = obs["camera_intrinsics"][name]["matrix"]
            np.testing.assert_allclose(matrix, intrinsics, atol=1e-10)
            difference = np.abs(rgb.astype(np.int16) - rgb_ref)
            mae = float(difference.mean())
            depth_mae = float(np.abs(depth - depth_ref).mean())
            if mae > 1 or depth_mae > 0.005:
                raise ValueError(f"Unexpected post-restore camera difference for {task}/{seed}/{name}: {mae}, {depth_mae}")
            cam = {"rgb_shape": list(rgb.shape), "depth_shape": list(depth.shape), "matched_intrinsics": True,
                   "rgb_mean_abs_difference_0_to_255": mae, "depth_mean_abs_difference_m": depth_mae}
            if check_sam:
                prompt = "basket" if task == "libero_object_0" else "drawer handle"
                masks, _ = segment(rgb, prompt, max_masks=5)
                scores = [item["confidence"] for item in masks["masks"]]
                if ((not scores and collection not in T.SERIAL_COLLECTIONS) or
                        len(scores) > 5 or scores != sorted(scores, reverse=True)):
                    raise ValueError("Unexpected SAM3 smoke results")
                cam["sam3"] = {"count": len(scores), "scores": scores, "width": masks["width"], "height": masks["height"]}
            cameras[name] = cam
        if check_sam and not any(cam["sam3"]["count"] for cam in cameras.values()):
            raise ValueError("SAM3 failed to find the diagnostic object in either view")
        motion = process.request("chunk_step", actions=np.asarray([T.WAIT_ACTION]))
        if motion["step_id"] != 1 or len(motion["frames"][-1]["arm_joint_positions_rad"]) != 7:
            raise ValueError("Native seven-dimensional action or measured joints unavailable")
        return {"task": task, "collection": collection, "seed": seed, "instruction": obs["instruction"],
                "native_step_limit": limit, "control_frequency_hz": T.CONTROL_HZ,
                "native_state_sha256": state_digest, "static_fixture_sha256": private["layout"]["fixture_sha256"],
                "maximum_arm_joint_error_rad": max_joint_error, "native_one_step": True, "cameras": cameras}
    finally:
        if process.active:
            process.finish("engineering_reset_check")
        process.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--serial-v2", action="store_true", help="Check the serial campaign's first condition")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assets = verify_assets(T.SERIAL_PAIRS if args.serial_v2 else (9, 11))
    service = endpoint().rsplit("/", 1)[0]
    with urlopen(service + "/openapi.json", timeout=10) as stream:
        properties = json.load(stream)["components"]["schemas"]["SegmentRequest"]["properties"]
    report = {"schema": "rax_libero_serial_smoke_v2" if args.serial_v2 else "rax_libero_fair_smoke_v1",
              "ok": False, "asset_conditions": sum(assets.values()),
              "suites": assets, "sam3_request_fields": sorted(properties), "checks": []}
    conditions = (("libero_object_0", T.SERIAL_SWAP_DEVELOPMENT),) if args.serial_v2 else CONDITIONS
    for task, development in conditions:
        for collection, seed in ((development, 51), (T.FAIR_PAIRS[development], 1)):
            check = verify_reset(task, collection, seed, args, not report["checks"])
            report["checks"].append(check)
            print(f"Verified {task} collection {collection} seed {seed}", flush=True)
    report["ok"] = True
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, args.output)


if __name__ == "__main__":
    main()
