#!/usr/bin/env python3
"""Create operator-only, paired LIBERO-Pro reset states using ASPIRE's installed native adapter.

Run with its Python and LIBERO configuration. No policies or model calls are involved.
--archive-task-dir optionally compares the five held-out resets with historical step-zero
joint positions, camera intrinsics, and both lossless RGB keyframes. Files stay operator-only.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services.libero_pro import tasks as T

CAMERAS = ("agentview", "robot0_eye_in_hand")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def capture(seed, archive, suite, index, *, include_fixtures, horizon):
    from cap_harness.libero.adapter import LiberoAdapter

    adapter = LiberoAdapter(init_mode="seeded", controller="JOINT_POSITION", post_settle_steps=10,
                            horizon=horizon, control_frequency=T.CONTROL_HZ,
                            camera_width=T.ASPIRE_CAMERA_SIZE[0], camera_height=T.ASPIRE_CAMERA_SIZE[1])
    try:
        obs = adapter.reset((suite, index), seed)
        if obs.task_context.metadata["init_state_index"] is not None:
            raise ValueError("Expected procedural seeded reset")
        state = np.asarray(adapter._env.get_sim_state(), dtype="<f8")
        if state.ndim != 1 or not np.isfinite(state).all():
            raise ValueError("Invalid native reset state")
        bddl = adapter.registry.resolve((suite, index)).bddl_path
        rgb = {name: digest(obs.cameras[name].rgb) for name in CAMERAS}
        entry = {"state": state.tolist(), "state_sha256": digest(state), "rgb_sha256": rgb}
        if include_fixtures:
            inner = adapter._env.env
            model = inner.sim.model
            fixtures = {}
            for name, fixture in sorted(inner.fixtures_dict.items()):
                idx = model.body_name2id(fixture.root_body)
                fixtures[name] = {"position": model.body_pos[idx].tolist(), "quaternion_wxyz": model.body_quat[idx].tolist()}
            entry.update(fixtures=fixtures, fixture_sha256=hashlib.sha256(
                json.dumps(fixtures, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
                arm_joint_positions=np.asarray(adapter._raw_observation["robot0_joint_pos"]).tolist())
        if archive and seed < 6:
            entry["archive_check"] = check_archive(archive, seed, obs, rgb)
        return hashlib.sha256(Path(bddl).read_bytes()).hexdigest(), entry
    finally:
        adapter.close()


def check_archive(archive, seed, obs, rgb):
    from PIL import Image

    [reset] = (archive / f"{seed:04d}").glob("*/episode/reset.json")
    old = json.loads(reset.read_bytes())["observation"]
    config = old["task_context"]["metadata"]
    if config["task_ref"] != "libero_goal_swap:0" or config["init_mode"] != "seeded" or config["init_state_index"] is not None:
        raise ValueError(f"Historical reset identity differs for seed {seed}")
    joints = old["robot_state"]["joint_positions"]["primary"]["$array_inline"]
    np.testing.assert_allclose(obs.robot_state.joint_positions["primary"], joints, rtol=0, atol=1e-12)
    keyframes = reset.parents[1] / "media" / "keyframes"
    [first] = keyframes.glob("000001-before-*")
    if json.loads((first / "metadata.json").read_bytes())["step_index"] != 0:
        raise ValueError(f"Archived keyframe for seed {seed} is not step zero")
    compared = {}
    for name in CAMERAS:
        np.testing.assert_allclose(obs.cameras[name].intrinsics, old["cameras"][name]["intrinsics"], atol=1e-12)
        image = np.array(Image.open(first / f"{name}.png").convert("RGB"))
        if image.shape != (512, 800, 3):
            raise ValueError("Unexpected archived RGB dimensions")
        compared[name] = {"archive_rgb_sha256": digest(image), "identical": digest(image) == rgb[name],
                          "mean_absolute_rgb_difference": float(np.abs(image.astype(int) - obs.cameras[name].rgb).mean())}
    return {"reset": str(reset.relative_to(archive)), "joint_positions_match_atol": 1e-12, "cameras": compared}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive-task-dir", type=Path)
    parser.add_argument("--task", default="libero_goal_0", help="RAX base task, such as libero_object_0")
    parser.add_argument("--variant", choices=("swap", "task", "object"), default="swap")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--campaign", action="store_true", help="Generate the v1 campaign snapshot")
    modes.add_argument("--serial-v2", action="store_true", help="Generate the serial campaign snapshot")
    args = parser.parse_args()
    campaign = args.campaign or args.serial_v2
    if args.serial_v2:
        collections = {T.FAIR_VARIANTS[c]: c for c in T.SERIAL_PAIRS}
        if args.variant not in collections or args.archive_task_dir:
            parser.error("Choose a serial campaign variant without the legacy archive option")
    elif args.variant == "object":
        parser.error("Object variation requires --serial-v2")
    if (not campaign or args.archive_task_dir) and (args.task, args.variant) != ("libero_goal_0", "swap"):
        parser.error("The legacy/archive mode supports only the Goal 0 swap pilot")
    import re
    match = re.fullmatch(r"(libero_(?:goal|object|spatial|10))_([0-9])", args.task)
    if not match:
        parser.error("Invalid base task")
    suite, index = f"{match[1]}_{args.variant}", int(match[2])
    profile = {"schema": T.FAIR_SNAPSHOT_SCHEMA if args.campaign else T.ASPIRE_SNAPSHOT_SCHEMA}
    if args.serial_v2:
        profile = T.fair_snapshot_profile(args.task, collections[args.variant])
    manifest = {**profile, "task": args.task, "suite": suite,
                "init_mode": "seeded", "post_settle_steps": 10, "reset_controller": "JOINT_POSITION", "seeds": {}}
    for seed in (*range(1, 6), *range(51, 56)):
        bddl, entry = capture(seed, args.archive_task_dir, suite, index, include_fixtures=campaign,
                              horizon=profile.get("native_step_limit", T.ASPIRE_HORIZON))
        if manifest.setdefault("bddl_sha256", bddl) != bddl:
            raise ValueError("The ten seeds resolved to different BDDL files")
        manifest["seeds"][str(seed)] = entry
    if not campaign and len({item["state_sha256"] for item in manifest["seeds"].values()}) != 10:
        raise ValueError("Repeated native state across pilot seeds")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False) as stream:
        try:
            json.dump(manifest, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            os.unlink(stream.name)
            raise
    if args.serial_v2:
        try:
            os.link(stream.name, args.output)
        finally:
            os.unlink(stream.name)
    else:
        os.replace(stream.name, args.output)


if __name__ == "__main__":
    main()
