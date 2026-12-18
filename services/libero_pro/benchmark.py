"""LIBERO-PRO (Franka Panda + parallel gripper, LIBERO's official environment) hooks for the shared
harness; see services/benchmarks.py.

Import-light: the host never imports libero, robosuite or mujoco, and task, rule and demonstration
modules load inside the hooks.
"""
from pathlib import Path


def tool_definitions():
    from services.libero_pro.tools import tool_definitions
    return tool_definitions()


def backend(config):
    from services.libero_pro.backend import LiberoProBackend
    return LiberoProBackend(config)


def collection_robot(collection):
    from services.libero_pro.tasks import FAIR_VARIANTS, camera_size
    width, height = camera_size(collection)
    return {'image_size': f'{width}x{height}', 'measured_arm_joints': collection in FAIR_VARIANTS}


def task_names():
    from services.libero_pro.tasks import task_names
    return task_names()


def task_timeouts(task, collection=None):
    from services.libero_pro.tasks import task_timeouts
    return task_timeouts(task, collection)


def validate_config(config):
    from services.libero_pro.tasks import (AGENT_FORMAL_ONLY, ASPIRE_SWAP_EXPLORATION_COLLECTION,
                                           ASPIRE_SWAP_FORMAL_COLLECTION, COLLECTION_NAMES, EXPLORATION_COLLECTION,
                                           FAIR_PAIRS, FAIR_VARIANTS, FORMAL_COLLECTIONS, SWAP_EXPLORATION_COLLECTION, official_task)
    from services.libero_pro.task_rules import TASK_RULES
    official_task(config.task)
    if config.eval_seed in FAIR_VARIANTS or config.formal_collection in FAIR_VARIANTS:
        if FAIR_PAIRS.get(config.eval_seed) != config.formal_collection:
            raise ValueError('Paired LIBERO development and formal collections must match the same perturbation')
    elif (config.eval_seed == ASPIRE_SWAP_EXPLORATION_COLLECTION
            or config.formal_collection == ASPIRE_SWAP_FORMAL_COLLECTION):
        if (config.task, config.eval_seed, config.formal_collection) != (
                'libero_goal_0', ASPIRE_SWAP_EXPLORATION_COLLECTION, ASPIRE_SWAP_FORMAL_COLLECTION):
            raise ValueError('The ASPIRE swap pilot requires Goal 0, development collection 7 and formal collection 8')
    elif config.eval_seed not in (EXPLORATION_COLLECTION, SWAP_EXPLORATION_COLLECTION):
        raise ValueError('LIBERO-PRO explores fresh layouts of the original task (collection 0) or, in the '
                         'optional second stage, of the swap perturbation (collection 6)')
    elif config.formal_collection not in FORMAL_COLLECTIONS:
        raise ValueError('LIBERO-PRO formal collections are 1 (official LIBERO), 2 (swap), 3 (object), '
                         '4 (language) and 5 (task)')
    if config.formal_collection in AGENT_FORMAL_ONLY and not config.agent_formal:
        raise ValueError(f'The LIBERO-PRO {COLLECTION_NAMES[config.formal_collection]} perturbation changes the goal; '
                         'it is scored only with agent formal copies, which read the new instruction')
    if config.task_rules not in TASK_RULES:
        raise ValueError(f"LIBERO-PRO task_rules must be one of {', '.join(TASK_RULES)}")


def validate_settings(values):
    """Dashboard setup values (fixed fields already applied): formal plays official init states."""
    from services.libero_pro.tasks import FORMAL_LAYOUTS
    if values['formal_seed'] + values['formal_episodes'] > FORMAL_LAYOUTS:
        raise ValueError(f'LIBERO-PRO has {FORMAL_LAYOUTS} official init states per task and collection: '
                         'first formal layout + formal episodes must be at most that')


def validate_layouts(config):
    from services.libero_pro.tasks import validate_layouts as libero_layouts
    libero_layouts(config.task, config.formal_collection,
                   range(config.formal_seed, config.formal_seed + config.formal_episodes))
    libero_layouts(config.task, config.eval_seed, config.exploration_seeds)


def exploration_seeds(task, collection, start, episodes, **_):
    """Exploration layouts are fresh seeded resets, never a stored official init state."""
    from services.libero_pro.tasks import ASPIRE_SWAP_EXPLORATION_COLLECTION, DEVELOPMENT_SEEDS, FAIR_PAIRS
    if collection in FAIR_PAIRS:
        if start != DEVELOPMENT_SEEDS.start or episodes != len(DEVELOPMENT_SEEDS):
            raise ValueError('The paired campaign has five development scenes starting at 51')
        return tuple(DEVELOPMENT_SEEDS)
    if collection == ASPIRE_SWAP_EXPLORATION_COLLECTION:
        # One interactive trial, then one rehearsal on each matched development scene.
        schedule = (51, 51, 52, 53, 54, 55)
        if start != schedule[0] or not 1 <= episodes <= len(schedule):
            raise ValueError('The Goal 0 pilot starts at 51 and supports up to six development episodes')
        return schedule[:episodes]
    return tuple(range(start, start + episodes))


def task_context(config, demonstration, *, live_formal):
    from services.libero_pro.task_rules import task_context
    from services.libero_pro.tasks import ASPIRE_SWAP_EXPLORATION_COLLECTION, FAIR_PAIRS, SERIAL_PAIRS
    context = task_context(config.task, task_rules=config.task_rules, live_formal=live_formal,
                        evaluation=not config.agent_formal,
                        collection=config.formal_collection if live_formal else config.eval_seed)
    if config.eval_seed == ASPIRE_SWAP_EXPLORATION_COLLECTION and not live_formal and not config.agent_formal:
        context += ("\n## Single-candidate pilot\n\nUse the first episode for interactive development. "
                    "Register one controller, rehearse that exact bundle on each remaining development episode, "
                    "then submit it even if its task success is zero. If a software error prevents a clean "
                    "rehearsal, fix it within the remaining budget and report which bundle ran.\n")
        if config.sam3:
            context += ("Use libero_segment on a live camera frame during development to test the SAM3 interface. "
                        "Choose whether and how the autonomous controller uses segmentation.\n")
    if config.eval_seed in SERIAL_PAIRS and not live_formal:
        context += ("\n## Shared development experience\n\nRead memory/CAMPAIGN_LIBRARY.md for development "
                    "lessons from earlier completed conditions. The first condition starts with an empty library. "
                    "Before submitting, you may record one portable, development-tested lesson as plain text in "
                    "memory/SHARED_LESSON.md (at most 2000 UTF-8 bytes). Omit task or seed identifiers, scene "
                    "coordinates, paths, and code. The library advances after each completed condition.\n")
    elif config.eval_seed in FAIR_PAIRS and not live_formal:
        context += ("\n## Shared development experience\n\nRead memory/CAMPAIGN_LIBRARY.md for portable "
                    "experience from earlier completed batches. The first batch starts empty. "
                    "Before submitting, you may write one portable, development-tested lesson as plain text "
                    "in memory/SHARED_LESSON.md (at most 2000 UTF-8 bytes). Omit task or seed identifiers, "
                    "scene coordinates, paths, and code. Each worker in a batch receives the same library.\n")
    return context


def refresh_workspace(config, workspace):
    from services.libero_pro.campaign_memory import INPUT, install_workspace
    from services.libero_pro.tasks import FAIR_PAIRS
    if config.eval_seed in FAIR_PAIRS and (config.root / INPUT).is_file():
        install_workspace(config.root, workspace)


def reference_mounts(config):
    """No expert episodes are mounted for LIBERO-PRO."""
    return []


def fetch_demonstration(demos_root, task, kind):
    if kind != 'none':
        from services.libero_pro.demonstrations import cached_experts
        cached_experts(Path(demos_root)/'libero_pro', task)  # installed by setup_libero_pro_demos.py


def provision_demonstration(config, target, demos_root):
    from services.libero_pro.demonstrations import provision_trial_demonstration
    return provision_trial_demonstration(cache_root=Path(demos_root)/'libero_pro', target=target,
                                         task=config.task, context_kind=config.demonstration_context)


def episode_reviewer(root):
    """LIBERO-PRO has no episode reviews (fixed off)."""
    return None


def review_analysis():
    return None


def unscoped_call(name, arguments):
    raise ValueError(f'{name!r} is not a LIBERO-PRO unscoped tool')
