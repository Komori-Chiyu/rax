from dataclasses import replace

from bench import BENCH, TASK


def test_every_task_has_a_native_horizon_and_an_episode_wall():
    for task in BENCH.task_names():
        timeouts = BENCH.task_timeouts(task)
        assert timeouts['native_step_limit'] > 0 and timeouts['episode_seconds'] > 0


def test_research_timeouts_apply_to_both_phases(tmp_path):
    from local_tests.unit.test_controller_backend import configuration
    from services.controller.config import with_task_timeouts
    config = replace(configuration(tmp_path), task=TASK)
    scaled = with_task_timeouts(config)
    seconds = BENCH.task_timeouts(TASK)['episode_seconds']
    assert scaled.formal.wall_seconds == scaled.development.wall_seconds == seconds
    assert scaled.formal.memory_mb == config.formal.memory_mb


def test_new_matched_configs_use_native_step_horizon_and_preserve_old_sessions(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from pathlib import Path

    import pytest

    from scripts import configure_auto_research as configure
    from services.controller.frontend import load_configuration
    from services.controller.supervisor import Supervisor

    monkeypatch.setattr(configure, 'PROJECT', tmp_path)
    monkeypatch.setattr(configure.subprocess, 'check_output', lambda *args, **kwargs: '0, GPU-aaaa\n')
    for legacy_collection in (7, 8):
        assert BENCH.task_timeouts('libero_goal_0', legacy_collection)['episode_seconds'] == 5600
    for dev, formal in [(9, 10), (11, 12)]:
        monkeypatch.setattr(sys, 'argv', ['configure_auto_research', '--task', TASK, '--sim-gpu', '0',
            '--exploration-collection', str(dev), '--formal-eval-seed', str(formal),
            '--exploration-start-seed', '51', '--episodes', '5', '--formal-seed', '1',
            '--formal-episodes', '5', '--formal-workers', '1', '--external-perception', 'off',
            '--demonstration-context', 'none'])
        configure.main()
        path = Path(capsys.readouterr().out.strip())
        values = json.loads(path.read_text())
        assert values['development']['wall_seconds'] is None and values['formal']['wall_seconds'] is None
        fresh = load_configuration(path)
        assert fresh.formal.wall_seconds is None and fresh.development.wall_seconds is None
        for collection in (dev, formal):
            limits = BENCH.task_timeouts(TASK, collection)
            assert limits['native_step_limit'] == 1000 and limits['startup_seconds'] == 300

        # Stop at the native-launch boundary: observe/physical and candidate use the
        # development collection, while the sealed evaluation uses the held-out one.
        from services.libero_pro.backend import LiberoProBackend
        native = LiberoProBackend(fresh)
        launches = []
        class CapturedLaunch(Exception):
            pass
        def capture(**kwargs):
            launches.append((kwargs['collection'], kwargs['episode_timeout_seconds'], kwargs['startup_timeout']))
            raise CapturedLaunch
        monkeypatch.setattr(native.sim, 'start', capture)
        for heldout, seed in ((False, 51), (True, 1)):
            with pytest.raises(CapturedLaunch):
                native.start(formal=heldout, seed=seed)
        assert launches == [(dev, 0, 300), (formal, 0, 300)]

        # Simulate an older saved operator input and ledger under the patched launcher.
        for phase in ('development', 'formal', 'training'):
            values[phase]['wall_seconds'] = 5600
        path.write_text(json.dumps(values))
        historical = load_configuration(path)
        assert historical.formal.wall_seconds == historical.development.wall_seconds == 5600
        old_native = LiberoProBackend(historical)
        monkeypatch.setattr(old_native.sim, 'start', capture)
        with pytest.raises(CapturedLaunch):
            old_native.start(formal=False, seed=51)
        assert launches[-1] == (dev, 5600, 300)
        Supervisor(historical, None).close()
        Supervisor(load_configuration(path), None).close()
        # Even an explicit edit to a session input cannot convert a previously started trial.
        with pytest.raises(ValueError, match='saved configuration cannot change'):
            Supervisor(fresh, None)
        assert json.loads((fresh.root/'state.json').read_text())['configuration']['formal']['wall_seconds'] == 5600
