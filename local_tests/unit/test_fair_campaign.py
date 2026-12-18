"""Matched development through the same frontend, ledger and native-runner entry points as DSH."""
from copy import deepcopy
from dataclasses import replace
import json
import uuid

import pytest

from bench import STEP
from services.controller import fair_campaign as campaign
from services.controller.frontend import ResearchFrontend
from services.controller.supervisor import Supervisor
from services.agent_formal.checkpoint import freeze_exploration
from test_controller_backend import Backend, Runner, configuration, packet


class Native(Backend):
    def __init__(self, starts):
        super().__init__()
        self.starts = starts

    def start(self, *, formal, seed):
        self.ident = uuid.uuid4().hex
        self.seed = seed
        return super().start(formal=formal, seed=seed)

    def call(self, name, arguments):
        value, images = super().call(name, arguments)
        value['episode_id'] = self.ident
        return value, images

    def evaluate(self):
        return {'task_complete': self.success, 'episode_id': self.ident, 'step_id': self.step}

    def verify_fair_close(self, evaluation, *, seed, collection):
        assert self.closed and seed == self.seed
        assert collection == (10 if self.starts[-1][0] else 9)
        assert evaluation == {'task_complete': self.success, 'episode_id': self.ident, 'step_id': self.step}


@pytest.fixture
def lab(tmp_path):
    config = replace(configuration(tmp_path), eval_seed=9, formal_eval_seed=10, formal_seed=1, formal_episodes=5,
                     exploration_seeds=campaign.SEEDS, external_perception=False,
                     agent_cli='dsh', agent_provider='custom-chat')
    starts = []
    s = Supervisor(config, lambda: Native(starts), runner_factory=Runner)
    f = ResearchFrontend(s, config.root/'agent-workspace')
    project = f.workspace/'code/test'
    project.mkdir(parents=True)
    (project/'controller.py').write_text('def main(ctx): pass\n')
    yield f, starts
    Runner.hook = None
    f.close()


def text(f, name, **args):
    return json.loads(f.call(name, args)['content'][0]['text'])


def register(f, variant):
    (f.workspace/'code/test/controller.py').write_text(f'def main(ctx): return {variant}\n')
    return text(f, 'register', source='code/test')['bundle']


def scoring(successes, *, crash=False, crash_on_success=False):
    def run(bundle, kw):
        backend = kw['gateway'].backend
        assert kw['mode'] == 'controller' and kw['frames'].parent.name.startswith('controller-')
        malformed = kw['gateway'].handle(kw['token'], packet('unavailable'))
        assert malformed['error']['data']['budget'] is None
        backend.success = backend.seed in successes
        if crash_on_success and backend.success or crash and not backend.success:
            return {'reason': 'exit', 'returncode': 1}
        return {'reason': 'exit', 'returncode': 0}
    Runner.hook = run


def test_read_only_gateway_every_route_independent_budgets_and_no_private_seeds(lab):
    f, starts = lab
    assert next(t for t in f.tools() if t['name'] == 'start_episode')['inputSchema']['required'] == ['kind']
    with pytest.raises(ValueError):
        f.call('start_episode', {})
    with pytest.raises(ValueError):
        f.call('start_episode', {'kind': 'observe', 'seed': 51})
    for i in range(15):
        f.call('start_episode', {'kind': 'observe'})
        assert f.call(STEP, {'actions': [[0]*7]}).get('isError')
        assert 'error' in f.s.gateway.handle(f.s._interactive_token, packet(STEP, actions=[[0]*7]))
        with pytest.raises(PermissionError):
            f.s.gateway.call(STEP, {'actions': [[0]*7]})
        assert f.s.backend.step == 0
    with pytest.raises(RuntimeError, match='observe'):
        f.call('start_episode', {'kind': 'observe'})
    assert f.s.state['active']['fair_kind'] == 'observe'
    for i in range(6):
        f.call('start_episode', {'kind': 'physical'})
        assert not f.call(STEP, {'actions': [[0]*7]}).get('isError')
    f.call('finish', {})
    assert starts == [(False, seed) for seed in campaign.SEEDS*4 + (51,)]
    assert not f.exploration_closed()
    assert text(f, 'status')['matched_development']['interactive_remaining'] == {'observe': 0, 'physical': 0}
    assert not (f.s.config.root/'exploration-complete.json').exists()
    assert all('fair_seed' not in p.read_text() for p in f.s.published_root.glob('runs/*/result.json'))
    with pytest.raises(RuntimeError, match='physical'):
        f.call('start_episode', {'kind': 'physical'})


def test_fixed_five_selection_ties_skips_replay_and_freeze(lab):
    f, starts = lab
    candidates = []
    for index, seeds in enumerate([{51}, {51, 52}, {51, 52}]):
        bundle = register(f, index)
        candidates.append(bundle)
        with pytest.raises((ValueError, RuntimeError)):
            text(f, 'submit', bundle=bundle)
        scoring(seeds, crash=index == 1)
        report = text(f, 'rehearse', bundle=bundle)
        assert report['success_count'] == len(seeds)
        if index == 1:
            assert report['outcomes'].count('controller_error') == 3
        assert report == text(f, 'rehearse', bundle=bundle)
        if index < 2:
            with pytest.raises(ValueError, match='Early'):
                text(f, 'submit', bundle=bundle)
    assert starts == [(False, seed) for seed in campaign.SEEDS*3]
    assert f.s.state['exploration_started'] == 0
    for wrong in [candidates[0], candidates[2]]:
        with pytest.raises(ValueError, match='highest'):
            text(f, 'submit', bundle=wrong)
    assert text(f, 'submit', bundle=candidates[1])['status'] == 'submitted'
    for name, args in [('start_episode', {'kind':'physical'}), ('rehearse', {'bundle': candidates[1]}),
                       ('register', {'source':'code/test'})]:
        with pytest.raises(RuntimeError):
            f.call(name, args)
    # The real launcher also adds an exploration checkpoint to the same bundle registry.
    home = f.s.config.root/'dsh-home'
    home.mkdir()
    freeze_exploration(f.s.config, f.s, {'workspace': f.workspace, 'dsh_home': home})
    assert campaign.selection_receipt(f.s.state) == f.s.state['submission']['selection']
    scoring({1}, crash=True, crash_on_success=True)
    f.s.run_submission()
    assert starts[15:] == [(True, seed) for seed in range(1,6)]
    assert f.s.state['formal_batch']['success_count'] == 1
    assert f.s.state['formal_batch']['controller_error_count'] == 5
    assert f.s.state['formal_batch']['error_count'] == 0
    assert f.s.run_submission() is None
    assert campaign.selection_receipt(f.s.state)['winner'] == candidates[1]
    state = deepcopy(f.s.state)
    state['results'][0]['fair_finished_at'] = state['submission']['at'] + 1
    with pytest.raises(ValueError, match='before submission'):
        campaign.selection_receipt(state)


def test_perfect_early_stop_no_pool_reuse_and_tamper_detection(lab):
    f, starts = lab
    bundle = register(f, 0)
    with pytest.raises(RuntimeError, match='previous'):
        register(f, 1)
    scoring(set(campaign.SEEDS), crash_on_success=True)
    report = text(f, 'rehearse', bundle=bundle)
    assert report['success_count'] == 5 and report['outcomes'] == ['success_with_controller_error']*5
    with pytest.raises(RuntimeError, match='Perfect'):
        register(f, 2)
    with pytest.raises(RuntimeError, match='scoring is complete'):
        f.call('start_episode', {'kind':'physical'})
    assert text(f, 'submit', bundle=bundle)['status'] == 'submitted'
    state = deepcopy(f.s.state)
    state['results'][0]['fair_seed'] += 1
    with pytest.raises(ValueError, match='schedule'):
        campaign.selection_receipt(state)


def test_no_infrastructure_score_or_restart_refund(lab, monkeypatch):
    f, starts = lab
    bundle = register(f, 0)
    monkeypatch.setattr(Native, 'evaluate', lambda self: {})
    report = text(f, 'rehearse', bundle=bundle)
    assert report['outcomes'] == ['infrastructure_error'] and len(starts) == 1
    assert text(f, 'rehearse', bundle=bundle) == report
    with pytest.raises(RuntimeError):
        register(f, 2)
    assert len(starts) == 1
    with pytest.raises(RuntimeError):
        f.call('start_episode', {'kind':'physical'})
    config = f.s.config
    f.close()
    reopened = Supervisor(config, lambda: Native(starts), runner_factory=Runner)
    f.s = reopened
    assert reopened.run(bundle, formal=False)['outcomes'] == ['infrastructure_error']
    assert len(starts) == 1
    with pytest.raises((RuntimeError, ValueError)):
        reopened.submit(bundle)


def test_matched_config_cannot_relax_isolation_or_change_native_schedule(lab):
    f, _ = lab
    for change in [{'exploration_seeds': (51,52)}, {'formal_seed': 2}, {'formal_episodes': 4},
                   {'formal_workers': 2}, {'exploration_envs': 2}, {'subagents': 1},
                   {'external_perception': True}, {'agent_formal': True}, {'demonstration_context':'terminal_state'}]:
        with pytest.raises(ValueError):
            replace(f.s.config, **change)


def test_handled_native_failure_still_pauses_before_next_seed(lab, monkeypatch):
    from services.simulator.io import SimulatorError
    f, starts = lab
    original = Native.call

    def fail_motion(self, name, args):
        if name == STEP:
            raise SimulatorError("fixture-only private diagnostic")
        return original(self, name, args)

    def handle_error(bundle, kw):
        reply = kw['gateway'].handle(kw['token'], packet(STEP, actions=[[0]*7]))
        assert reply['error'] and 'fixture-only' not in json.dumps(reply)
        # A program may catch a failed tool and then exit normally.
        return {'reason': 'exit', 'returncode': 0}

    monkeypatch.setattr(Native, 'call', fail_motion)
    Runner.hook = handle_error
    bundle = register(f, 0)
    assert text(f, 'rehearse', bundle=bundle)['outcomes'] == ['infrastructure_error']
    assert len(starts) == 1 and f.status()['matched_development']['paused_for_infrastructure']
    row = f.s.state['results'][0]
    assert row['task_complete'] is False and row['infrastructure_errors'][0]['type'] == 'SimulatorError'
    assert 'fixture-only' not in (f.s.published_root/'runs'/row['run_id']/'result.json').read_text()


def test_closed_native_invalidates_heldout_without_manufacturing_remaining_results(lab, monkeypatch):
    f, starts = lab
    bundle = register(f, 0)
    scoring(set(campaign.SEEDS))
    assert text(f, 'rehearse', bundle=bundle)['success_count'] == 5
    text(f, 'submit', bundle=bundle)

    def reject(self, evaluation, *, seed, collection):
        raise RuntimeError('The native terminal evidence failed validation')

    monkeypatch.setattr(Native, 'verify_fair_close', reject)
    with pytest.raises(RuntimeError, match='evaluation paused'):
        f.s.run_submission()
    assert starts == [(False, s) for s in campaign.SEEDS] + [(True,1)]
    batch = f.s.state['formal_batch']
    assert (batch['status'], batch['error_count'], batch['infrastructure_error_count']) == ('interrupted', 1, 1)
    assert batch['success_rate'] is None and f.s.run_submission() is None
