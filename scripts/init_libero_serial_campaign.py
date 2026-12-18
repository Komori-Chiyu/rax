#!/usr/bin/env python3
"""Initialize the empty serial campaign from the installed official LIBERO-Pro assets."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import libero_fair_campaign as runner
from services.libero_pro import tasks
from services.libero_pro.campaign_memory import pin


def main():
    root = runner.DEFAULT_ROOT
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / "manifest.json"
    if not path.exists():
        runner.require(not any((root / "conditions").glob("*")) and not (root / "manifest-binding.json").exists(),
                       "A campaign exists without its manifest")
    conditions = []
    for family in ("object", "goal", "spatial", "10"):
        for index in range(10):
            task = f"libero_{family}_{index}"
            for variant, (dev, formal) in runner.SERIAL_PAIRS.items():
                asset = tasks.bddl_path(task, dev)
                suite = f"libero_{family}_{variant}"
                runner.require(asset == tasks.bddl_path(task, formal) and asset.parent.name == suite,
                               "Development and formal assets do not match the official suite")
                conditions.append(dict(id=f"{task}_{variant}", task=task, perturbation=variant,
                                       suite=suite, task_id=index, batch=len(conditions), dev_collection=dev,
                                       formal_collection=formal, bddl_sha256=runner.sha(asset),
                                       instruction=tasks.instruction(task, dev)))
    manifest = dict(schema=2, source_revision=runner.SERIAL_SOURCE, conditions=conditions,
                    source_repo="wenbin08/sym-ex-on-liberopro",
                    task_order_sha256=runner.sha(runner.PROJECT/"proof/tasks_80.json"),
                    aspire_archive="wenbin08/aspire-on-liberopro@eb0adb4844cca9408b928c5a36b1531d65b72fd9",
                    protocol=dict(method="RAX", model=runner.MODEL, reasoning_effort="high", development_seeds=runner.DEV,
                                  heldout_seeds=runner.TEST, observation_episodes=15, physics_episodes=8,
                                  choose_development_probe_seed=True, max_versions=3, step_limit=2000,
                                  control_hz=20, wall_seconds=None, conditions_parallel=1, seed_workers=1,
                                  memory="empty_then_update_after_each_condition",
                                  selection="highest_development_success_then_earliest"))
    if not path.exists():
        assert runner.sha(runner.PROJECT/"proof/tasks_80.json")=="eee8f1e394bbc4b3a96af76e5e836b05c853ac744489395c6b45ad9a99adca3c"
        assert [dict(benchmark="libero-pro",suite=c["suite"],task_id=c["task_id"])for c in conditions] == runner.read(runner.PROJECT/"proof/tasks_80.json")
    pin(path, manifest)
    runner.checked_manifest(path)
    digest = runner.sha(path)
    context = {'accounting_window_source': 'https://api-docs.deepseek.com/quick_start/pricing/#model-details', 'effective_from_condition': 'libero_object_0_swap', 'effective_from_ordinal': 1, 'gateway_context_limit': None, 'model': 'deepseek-v4.1-flash-1017', 'previous': {'compact_at_tokens': 32768, 'window_tokens': 98304}, 'schema': 1, 'updated': {'compact_at_tokens': 250000, 'window_tokens': 1000000}, 'wire_output_limit': 'provider-default'}
    pin(root/"author-context-policy.json", dict(context, manifest_sha256=digest))
    pin(root/"candidate-recovery-policy.json", dict(schema=2, scope="current_candidate", threshold=3,
        count_content_refusals=True, max_restarts=None, manifest_sha256=digest))
    pin(root/"task-restart-policy.json", dict(schema=1, scope="condition_attempt", max_rounds=15,
        threshold=3, action="restart_task", manifest_sha256=digest))
    pin(root/"response-headers-policy.json", dict(schema=1, activation="same_conversation_natural_resume",
        endpoint=runner.URL + "/chat/completions", model=runner.MODEL, headers_timeout_ms=600000,
        manifest_sha256=digest))
    print(json.dumps(dict(conditions=len(conditions), first=conditions[0]["id"], last=conditions[-1]["id"],
                          manifest_sha256=digest)))


if __name__ == "__main__":
    main()
