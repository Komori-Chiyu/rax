"""The paired campaign uses each perturbation's own physical scene, language and public sensors."""
import base64
import json
import uuid

import numpy as np
import pytest

from services.libero_pro import benchmark, sam3, tasks as T
from services.libero_pro.task_rules import task_context


@pytest.mark.parametrize("dev,formal,variant", [(9,10,"swap"),(11,12,"task")])
def test_all_paired_assets_and_boundaries(tmp_path, monkeypatch, dev, formal, variant):
    monkeypatch.setenv("LIBERO_PRO_DATA", str(tmp_path))
    for task in T.task_names():
        suite, _, name = T.official_task(task)
        for coll, seeds in ((dev, range(51,56)), (formal, range(1,6))):
            assert T.suite_directory(task, coll) == f"{suite}_{variant}"
            assert T.bddl_path(task, coll) == tmp_path/"bddl_files"/f"{suite}_{variant}"/f"{name}.bddl"
            assert T.fair_snapshot_path(task, coll) == tmp_path/"paired-campaign"/variant/f"{task}.json"
            assert T.native_step_limit(task, coll) == 1000 and T.camera_size(coll) == (800, 512)
            assert [T.layout(task, coll, seed)["seed"] for seed in seeds] == list(seeds)
            with pytest.raises(ValueError):
                T.layout(task, coll, seeds.stop)
        assert benchmark.exploration_seeds(task, dev, 51, 5) == tuple(range(51,56))


def test_task_instruction_available_before_reset_and_no_leak(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from services.libero_pro.backend import LiberoProBackend
    monkeypatch.setenv("LIBERO_PRO_DATA", str(tmp_path))
    task = "libero_goal_0"
    bddl = T.bddl_path(task, 11)
    bddl.parent.mkdir(parents=True)
    bddl.write_text("(:language Open the bottom drawer of the cabinet)")
    config = SimpleNamespace(root=tmp_path, task=task, benchmark="libero_pro",
                             eval_seed=11, formal_collection=12, observation_profile="rgbd",
                             sam3=True, external_perception=False)
    benchmark.validate_config(SimpleNamespace(task=task, eval_seed=11, formal_collection=12,
                                             agent_formal=False, task_rules="public"))
    with pytest.raises(ValueError, match="match"):
        benchmark.validate_config(SimpleNamespace(task=task, eval_seed=11, formal_collection=10))
    backend = LiberoProBackend(config)
    status = backend._status()
    assert "bottom drawer" in status["instruction"]
    assert status["image_size"] == [800, 512]
    for text in (json.dumps(status), task_context(task, collection=11)):
        assert "bottom drawer" in text
        assert "middle" not in text and task not in text
        assert not any(word in text.lower() for word in ("seed", "collection", "perturbation"))
    oid = uuid.uuid4().hex
    backend.sim.episode_id = oid
    fields = backend._observation_fields({"state": list(range(8)), "arm_joint_positions_rad": list(range(7)),
                                         "collection": 11, "layout_id": 51, "operator_score": 0}, [], {})
    assert fields["arm_joint_positions_rad"] == list(range(7))
    assert not {"collection", "layout_id", "operator_score"} & fields.keys()


def test_sam3_stable_top_five_including_low_confidence(monkeypatch):
    mask = {"shape":[1,2], "box":[0,0,1,1], "mask_base64":base64.b64encode(bytes([0,1])).decode()}
    scores = [0.01,0.02,0.0,0.6,0.9,0.015]
    monkeypatch.setattr(sam3, "_request", lambda image, text: {"results":[dict(mask,score=s) for s in scores]})
    image = np.zeros((1,2,3), dtype=np.uint8)
    capped, bits = sam3.segment(image, "handle", max_masks=5)
    assert [m["confidence"] for m in capped["masks"]] == sorted(scores, reverse=True)[:5]
    assert len(bits) == 5
    scores[:] = [0.]
    assert sam3.segment(image, "handle", max_masks=5)[0]["masks"][0]["confidence"] == 0
