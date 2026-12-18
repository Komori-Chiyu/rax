"""LIBERO-PRO task catalog, layout collections and budgets (stdlib only; Python 3.8 compatible).

Each task of LIBERO's four ten-task suites (spatial, object, goal, libero_10) is one harness task,
``<suite>_<index>`` in the official suite order. LIBERO-PRO's perturbations are not separate tasks:
they are formal layout collections of the same task, so one exploration session is scored on the
official LIBERO layouts and, by post-hoc formal batches, under each perturbation.

- Collection 0 (exploration): the original BDDL, ``env.seed(1000 + i)`` then ``env.reset()``: fresh
  samples of the official placement distribution, never one of the stored evaluation states.
- Collection 1 (official LIBERO): the original BDDL and its 50 official init states.
- Collections 2-5 (LIBERO-PRO): the perturbed BDDL and its 50 init states from the official
  perturbation release: 2 swap (objects exchange initial regions), 3 object (object appearance and
  size variants), 4 language (paraphrased instruction), 5 task (a new goal in the same scene).

- Collections 7/8 are the paired ASPIRE drawer pilot: post-settle snapshots of seeded swap resets,
  seeds 51–55 for development and seeds 1–5 for evaluation. They are specific to Goal 0.

Collections 9/10 (swap) and 11/12 (task) pair the same procedural seeds across all 40 base tasks.
Collections 13/14 (swap) and 15/16 (task) use the serial campaign's 2,000-step episodes.

The environment perturbation was never released and has no collection.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

EXPLORATION_COLLECTION, OFFICIAL_COLLECTION = 0, 1
SWAP_COLLECTION, OBJECT_COLLECTION, LANGUAGE_COLLECTION, TASK_COLLECTION = 2, 3, 4, 5
# Optional second stage (adaptation to the swap perturbation): exploration on fresh seeded layouts of
# the swap BDDL, never its official init states, which formal collection 2 holds out.
SWAP_EXPLORATION_COLLECTION = 6
ASPIRE_SWAP_EXPLORATION_COLLECTION, ASPIRE_SWAP_FORMAL_COLLECTION = 7, 8
ASPIRE_SWAP_COLLECTIONS = (ASPIRE_SWAP_EXPLORATION_COLLECTION, ASPIRE_SWAP_FORMAL_COLLECTION)
ASPIRE_SEEDS = {ASPIRE_SWAP_EXPLORATION_COLLECTION: range(51, 56), ASPIRE_SWAP_FORMAL_COLLECTION: range(1, 6)}
ASPIRE_TASK = "libero_goal_0"
ASPIRE_SNAPSHOT_SCHEMA = "rax_aspire_goal_swap_reset_v1"
ASPIRE_CAMERA_SIZE = (800, 512)  # width, height
ASPIRE_HORIZON = 1000
FAIR_SWAP_DEVELOPMENT, FAIR_SWAP_FORMAL = 9, 10
FAIR_TASK_DEVELOPMENT, FAIR_TASK_FORMAL = 11, 12
SERIAL_SWAP_DEVELOPMENT, SERIAL_SWAP_FORMAL = 13, 14
SERIAL_TASK_DEVELOPMENT, SERIAL_TASK_FORMAL = 15, 16
SERIAL_PAIRS = {SERIAL_SWAP_DEVELOPMENT: SERIAL_SWAP_FORMAL, SERIAL_TASK_DEVELOPMENT: SERIAL_TASK_FORMAL}
SERIAL_COLLECTIONS = (*SERIAL_PAIRS, *SERIAL_PAIRS.values())
SERIAL_HORIZON = 2000
SERIAL_SNAPSHOT_SCHEMA = "rax_libero_paired_reset_v2"
FAIR_PAIRS = {FAIR_SWAP_DEVELOPMENT: FAIR_SWAP_FORMAL, FAIR_TASK_DEVELOPMENT: FAIR_TASK_FORMAL, **SERIAL_PAIRS}
FAIR_VARIANTS = {FAIR_SWAP_DEVELOPMENT: "swap", FAIR_SWAP_FORMAL: "swap",
                 FAIR_TASK_DEVELOPMENT: "task", FAIR_TASK_FORMAL: "task",
                 SERIAL_SWAP_DEVELOPMENT: "swap", SERIAL_SWAP_FORMAL: "swap",
                 SERIAL_TASK_DEVELOPMENT: "task", SERIAL_TASK_FORMAL: "task"}
FAIR_SNAPSHOT_SCHEMA = "rax_libero_paired_reset_v1"
PAIRED_COLLECTIONS = (*ASPIRE_SWAP_COLLECTIONS, *FAIR_VARIANTS)
DEVELOPMENT_SEEDS = range(51, 56)
HELDOUT_SEEDS = range(1, 6)
# Formal collection -> suffix of the official suite directory (bddl_files/<suite><suffix>).
COLLECTION_SUFFIX = {OFFICIAL_COLLECTION: "", SWAP_COLLECTION: "_swap", OBJECT_COLLECTION: "_object",
                     LANGUAGE_COLLECTION: "_lan", TASK_COLLECTION: "_task"}
COLLECTION_NAMES = {EXPLORATION_COLLECTION: "exploration", OFFICIAL_COLLECTION: "official",
                    SWAP_COLLECTION: "swap", OBJECT_COLLECTION: "object", LANGUAGE_COLLECTION: "language",
                    TASK_COLLECTION: "task", SWAP_EXPLORATION_COLLECTION: "swap exploration",
                    ASPIRE_SWAP_EXPLORATION_COLLECTION: "paired swap exploration",
                    ASPIRE_SWAP_FORMAL_COLLECTION: "paired swap evaluation",
                    FAIR_SWAP_DEVELOPMENT: "swap development", FAIR_SWAP_FORMAL: "swap evaluation",
                    FAIR_TASK_DEVELOPMENT: "task development", FAIR_TASK_FORMAL: "task evaluation",
                    SERIAL_SWAP_DEVELOPMENT: "serial swap development", SERIAL_SWAP_FORMAL: "serial swap evaluation",
                    SERIAL_TASK_DEVELOPMENT: "serial task development", SERIAL_TASK_FORMAL: "serial task evaluation"}
# Exploration collection -> (suite directory suffix, reset seed base); its layouts are fresh resets.
EXPLORATION_COLLECTIONS = {EXPLORATION_COLLECTION: ("", 1000), SWAP_EXPLORATION_COLLECTION: ("_swap", 2000),
                           ASPIRE_SWAP_EXPLORATION_COLLECTION: ("_swap", 0),
                           FAIR_SWAP_DEVELOPMENT: ("_swap", 0), FAIR_TASK_DEVELOPMENT: ("_task", 0),
                           SERIAL_SWAP_DEVELOPMENT: ("_swap", 0), SERIAL_TASK_DEVELOPMENT: ("_task", 0)}
FORMAL_COLLECTIONS = tuple(COLLECTION_SUFFIX)  # All-task collections of the 50 official stored init states.
# The task perturbation changes the goal: a frozen bundle written for the original goal fails it by
# construction, so it is scored only by agent formal copies, which read the new instruction.
AGENT_FORMAL_ONLY = frozenset({TASK_COLLECTION})
FORMAL_LAYOUTS = 50  # Official init states per task and collection.
EXPLORATION_SEED_BASE = EXPLORATION_COLLECTIONS[EXPLORATION_COLLECTION][1]
COLLECTIONS_ERROR = ("LIBERO-PRO exploration collections: 0, 6, 7, 9, 11, 13, 15; "
                     "formal collections: 1, 2, 3, 4, 5, 8, 10, 12, 14, 16")
MAX_EXPLORATION_LAYOUTS = 1000

# Official suite order (libero/libero/benchmark/libero_suite_task_map.py) and the step limits the
# public evaluation runner uses per suite (openvla-oft run_libero_eval.py TASK_MAX_STEPS).
SUITES = {
    "libero_spatial": (220, (
        "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate")),
    "libero_object": (280, (
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
        "pick_up_the_cream_cheese_and_place_it_in_the_basket",
        "pick_up_the_salad_dressing_and_place_it_in_the_basket",
        "pick_up_the_bbq_sauce_and_place_it_in_the_basket",
        "pick_up_the_ketchup_and_place_it_in_the_basket",
        "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
        "pick_up_the_butter_and_place_it_in_the_basket",
        "pick_up_the_milk_and_place_it_in_the_basket",
        "pick_up_the_chocolate_pudding_and_place_it_in_the_basket",
        "pick_up_the_orange_juice_and_place_it_in_the_basket")),
    "libero_goal": (300, (
        "open_the_middle_drawer_of_the_cabinet",
        "put_the_bowl_on_the_stove",
        "put_the_wine_bottle_on_top_of_the_cabinet",
        "open_the_top_drawer_and_put_the_bowl_inside",
        "put_the_bowl_on_top_of_the_cabinet",
        "push_the_plate_to_the_front_of_the_stove",
        "put_the_cream_cheese_in_the_bowl",
        "turn_on_the_stove",
        "put_the_bowl_on_the_plate",
        "put_the_wine_bottle_on_the_rack")),
    "libero_10": (520, (
        "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
        "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
        "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
        "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
        "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
        "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
        "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
        "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
        "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it")),
}
# The public runners' 10 no-op steps (gripper open) before the policy acts, for objects to settle.
WAIT_STEPS = 10
WAIT_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)
CONTROL_HZ = 20  # robosuite control_freq of LIBERO's OffScreenRenderEnv.
IMAGE_SIZE = 256  # The public runners render 256x256.
CAMERAS = ("agentview", "robot0_eye_in_hand")
ACTION_DIM, STATE_DIM = 7, 8
# Every FRAME_STRIDE-th executed step is saved as a frame (plus the final step).
FRAME_STRIDE = 5
# robosuite OSC_POSE (osc_pose.json): an input of 1 moves 0.05 m or turns 0.5 rad.
POSITION_SCALE_M, ROTATION_SCALE_RAD = 0.05, 0.5


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def runtime_root() -> Path:
    base = os.environ.get("LIBERO_PRO_RUNTIME_ROOT") or os.environ.get("RAX_RUNTIME_ROOT")
    return Path(base or project_root() / "runtime").resolve()


def source_root() -> Path:
    """The pinned official checkout (scripts/bootstrap_sources.sh)."""
    return Path(os.environ.get("LIBERO_PRO_SOURCE") or project_root() / "LIBERO-PRO").resolve()


def data_root() -> Path:
    """The runtime-owned LIBERO config and data tree (scripts/setup_libero_pro_data.py)."""
    return Path(os.environ.get("LIBERO_PRO_DATA") or runtime_root() / "libero-pro").resolve()


def task_names():
    return [f"{suite}_{index}" for suite, (_, tasks) in SUITES.items() for index in range(len(tasks))]


def official_task(task):
    """Harness task -> (suite, index, official task name)."""
    match = re.fullmatch(r"(libero_(?:spatial|object|goal|10))_(\d)", str(task))
    if match and match.group(1) in SUITES and int(match.group(2)) < len(SUITES[match.group(1)][1]):
        suite, index = match.group(1), int(match.group(2))
        return suite, index, SUITES[suite][1][index]
    raise ValueError(f"Unknown LIBERO-PRO task: {task!r}; tasks are <suite>_<0-9> for suites "
                     f"{', '.join(SUITES)}")


def _check_aspire_task(task):
    if task != ASPIRE_TASK:
        raise ValueError(f"The paired swap pilot supports only {ASPIRE_TASK}")


def camera_size(collection):
    """Width and height of the two native cameras."""
    return ASPIRE_CAMERA_SIZE if collection in PAIRED_COLLECTIONS else (IMAGE_SIZE, IMAGE_SIZE)


def aspire_snapshot_path():
    return data_root() / "aspire_goal_swap" / "seeded_initial_states.json"


def fair_snapshot_path(task, collection):
    official_task(task)
    directory = "serial-campaign-v2" if collection in SERIAL_COLLECTIONS else "paired-campaign"
    return data_root() / directory / FAIR_VARIANTS[collection] / f"{task}.json"


def fair_snapshot_profile(task, collection):
    """Native parameters attested by the operator's paired snapshot."""
    if collection in SERIAL_COLLECTIONS:
        return {"schema": SERIAL_SNAPSHOT_SCHEMA, "native_step_limit": SERIAL_HORIZON, "control_frequency_hz": CONTROL_HZ,
                "image_size": list(camera_size(collection)), "cameras": list(CAMERAS)}
    return {"schema": FAIR_SNAPSHOT_SCHEMA}


def native_step_limit(task, collection=None):
    if collection in FAIR_VARIANTS:
        official_task(task)
        return SERIAL_HORIZON if collection in SERIAL_COLLECTIONS else ASPIRE_HORIZON
    if collection in ASPIRE_SWAP_COLLECTIONS:
        _check_aspire_task(task)
        return ASPIRE_HORIZON
    return SUITES[official_task(task)[0]][0]


def suite_directory(task, collection):
    """The official suite directory of a collection (exploration uses the original suite, swap
    exploration the swap suite)."""
    suite = official_task(task)[0]
    if collection in FAIR_VARIANTS:
        return suite + "_" + FAIR_VARIANTS[collection]
    if collection in ASPIRE_SWAP_COLLECTIONS:
        _check_aspire_task(task)
        return suite + "_swap"
    if collection in EXPLORATION_COLLECTIONS:
        return suite + EXPLORATION_COLLECTIONS[collection][0]
    if collection not in COLLECTION_SUFFIX:
        raise ValueError(COLLECTIONS_ERROR)
    return suite + COLLECTION_SUFFIX[collection]


def bddl_path(task, collection):
    suite, _, name = official_task(task)
    return data_root() / "bddl_files" / suite_directory(task, collection) / f"{name}.bddl"


def init_states_path(task, collection):
    if collection in PAIRED_COLLECTIONS:
        raise ValueError("Paired swap layouts use post-settle snapshots of seeded resets")
    if collection in EXPLORATION_COLLECTIONS:
        raise ValueError("Exploration layouts are fresh resets, not stored init states")
    _, _, name = official_task(task)
    return data_root() / "init_files" / suite_directory(task, collection) / f"{name}.pruned_init"


def bddl_language(text):
    """The instruction a BDDL file defines in ``(:language ...)`` exactly as LIBERO reads it
    (``ControlEnv.language_instruction``: bddl's scan_tokens drops comments and lowercases, and the
    tokens are joined by single spaces)."""
    text = re.sub(r";.*$", "", text, flags=re.MULTILINE).lower()
    match = re.search(r"\(\s*:language\s+([^()]*)\)", text)
    if not match:
        raise ValueError("BDDL file has no (:language ...) entry")
    return " ".join(match.group(1).split())


def instruction(task, collection=EXPLORATION_COLLECTION):
    """The task's instruction in a collection, from its BDDL (not the file name: the public runners'
    file-name instruction misses the language and task perturbations)."""
    return bddl_language(bddl_path(task, collection).read_text())


def task_info(task, collection=None):
    suite, index, name = official_task(task)
    return {"task": task, "suite": suite, "index": index, "official_name": name,
            "native_step_limit": native_step_limit(task, collection)}


def layout(task, collection, layout_id):
    """A harness layout -> how the simulator builds it."""
    official_task(task)
    if not isinstance(layout_id, int) or isinstance(layout_id, bool) or layout_id < 0:
        raise ValueError(f"layout ids are nonnegative integers, got {layout_id!r}")
    if collection in PAIRED_COLLECTIONS:
        if collection in ASPIRE_SWAP_COLLECTIONS:
            _check_aspire_task(task)
        valid = DEVELOPMENT_SEEDS if collection in EXPLORATION_COLLECTIONS else HELDOUT_SEEDS
        if layout_id not in valid:
            raise ValueError(f"Paired collection {collection} uses seeds {valid.start}..{valid.stop - 1}")
        return {"kind": "paired_seeded_snapshot", "seed": layout_id}
    if collection in EXPLORATION_COLLECTIONS:
        if layout_id >= MAX_EXPLORATION_LAYOUTS:
            raise ValueError(f"exploration layouts are 0..{MAX_EXPLORATION_LAYOUTS - 1}")
        return {"kind": "reset", "seed": EXPLORATION_COLLECTIONS[collection][1] + layout_id}
    if collection in COLLECTION_SUFFIX:
        if layout_id >= FORMAL_LAYOUTS:
            raise ValueError(f"formal layout {layout_id} is outside the {FORMAL_LAYOUTS} official init states "
                             f"(0..{FORMAL_LAYOUTS - 1})")
        # As the public runner: env.seed(0), reset, then the official init state.
        return {"kind": "init_state", "seed": 0, "init_index": layout_id}
    raise ValueError(COLLECTIONS_ERROR)


def validate_layouts(task, collection, layout_ids):
    for layout_id in layout_ids:
        layout(task, collection, layout_id)


# Wall-clock model: steps are synchronous and fast; agents think between calls.
STARTUP_SECONDS = 300
EPISODE_BASE_SECONDS = 600
SECONDS_PER_STEP = 5


def task_timeouts(task, collection=None):
    steps = native_step_limit(task, collection)
    # New paired sessions use the adapter's native horizon for author interaction,
    # candidate scoring and held-out evaluation. The startup watchdog is independent.
    seconds = None if collection in FAIR_VARIANTS else EPISODE_BASE_SECONDS + steps * SECONDS_PER_STEP
    return {"native_step_limit": steps, "episode_seconds": seconds,
            "startup_seconds": STARTUP_SECONDS}
