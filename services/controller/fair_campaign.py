"""Operator-owned development schedule and selection evidence for matched collections.

V2 allows authors to choose among five development seeds for interactive probes.
Scored candidates always use the fixed schedule. Each reservation is persisted before
environment creation, and its terminal record moves to results atomically.
"""
from services.benchmarks import BENCHMARKS, for_config

SEEDS = tuple(range(51, 56))
INTERACTIVE_LIMITS = {'observe': 15, 'physical': 6}
SELECTABLE_LIMITS = {'observe': 15, 'physical': 8}
MAX_CANDIDATES = 3
PROTOCOL = 'matched-development-v1'
SELECTABLE_PROTOCOL = 'matched-development-v2'
SUCCESS_OUTCOMES = {'success', 'success_with_controller_error'}
AUTHOR_ERRORS = {'controller_error', 'success_with_controller_error'}


def enabled(config):
    return (getattr(config, 'eval_seed', None), getattr(config, 'formal_collection', None)) in (
        for_config(config).robot.get('fair_campaign_collections', ()))


def selectable_probes(config):
    return (getattr(config, 'eval_seed', None), getattr(config, 'formal_collection', None)) in (
        for_config(config).robot.get('selectable_probe_collections', ()))


def interactive_limits(state):
    cfg = state['configuration']
    bench = BENCHMARKS.get(cfg.get('benchmark'))
    pairs = bench.robot.get('selectable_probe_collections', ()) if bench else ()
    selected = (cfg.get('eval_seed'), cfg.get('formal_eval_seed')) in pairs
    if state['fair_campaign']['protocol'] != (SELECTABLE_PROTOCOL if selected else PROTOCOL):
        raise ValueError('Development protocol differs from its configuration')
    return SELECTABLE_LIMITS if selected else INTERACTIVE_LIMITS


def validate_config(config):
    if (config.exploration_seeds != SEEDS or config.exploration_envs != 1 or config.subagents
            or config.agent_formal or config.adaptation_source or config.formal_workers != 1):
        raise ValueError('Matched development requires the five common development layouts, one exploration '
                         'environment, one formal worker, independent author and bundle-only evaluation')
    if config.formal_seed != 1 or config.formal_episodes != len(SEEDS):
        raise ValueError('Matched evaluation requires the five held-out layouts starting at one')
    if (config.demonstration_context != 'none' or config.expert_demonstrations or config.external_perception):
        raise ValueError('Matched development requires no demonstrations and Gemini disabled')


def new_ledger(config=None):
    protocol = SELECTABLE_PROTOCOL if config is not None and selectable_probes(config) else PROTOCOL
    return {'protocol': protocol, 'interactive_started': {kind: 0 for kind in INTERACTIVE_LIMITS},
            'registration_order': []}


def interactive_slot(state, kind, seed=None):
    limits = interactive_limits(state)
    if not isinstance(kind, str) or kind not in INTERACTIVE_LIMITS:
        raise ValueError('Select kind observe or physical')
    if seed is not None and (state['fair_campaign']['protocol'] != SELECTABLE_PROTOCOL
                             or type(seed) is not int or seed not in SEEDS):
        raise ValueError('Choose a supported development seed from 51 through 55')
    order = state['fair_campaign']['registration_order']
    if order:
        previous = candidate_evidence(state, order[-1])
        if any(row['outcome'] == 'infrastructure_error' for row in previous['trials']):
            raise RuntimeError('Development paused after an infrastructure error')
        if previous['success_count'] == len(SEEDS) or (
                len(order) == MAX_CANDIDATES and len(previous['trials']) == len(SEEDS)):
            raise RuntimeError('Development scoring is complete; submit the selected candidate')
    index = state['fair_campaign']['interactive_started'][kind]
    if index >= limits[kind]:
        raise RuntimeError(f'No {kind} episode remains')
    return index, SEEDS[index % len(SEEDS)] if seed is None else seed


def rows_for(state, bundle):
    return [row for row in state['results'] if row.get('mode') == 'rehearsal' and row.get('bundle') == bundle]


def trial_outcome(row):
    """Keep true task failure, author exit and an invalid/missing native verdict distinct."""
    from .supervisor import formal_outcome
    native = row.get('evaluation') or {}
    if (row.get('fair_native_verified') is not True
            or not row.get('episode_id') or native.get('episode_id') != row['episode_id']
            or type(native.get('step_id')) is not int or native['step_id'] != row.get('end_step_id')
            or type(native.get('task_complete')) is not bool or native['task_complete'] is not row.get('task_complete')
            or row.get('infrastructure_errors') or row.get('session_stopped') or row.get('simulator_exited')
            or row.get('evaluation_error') or row.get('output_error') or row.get('recording_errors')):
        return 'infrastructure_error'
    outcome = formal_outcome(row)
    if outcome != 'error':
        return outcome
    if (row.get('reason') in ('exit', 'episode_ended') and type(row.get('returncode')) is int
            and row['returncode'] != 0 and type(row.get('task_complete')) is bool):
        return 'success_with_controller_error' if row['task_complete'] else 'controller_error'
    return 'infrastructure_error'


def candidate_evidence(state, bundle):
    """Validate each reserved slot against its native run, freeze and registration identity."""
    sha = state['bundles'][bundle]['sha256']
    trials = []
    episodes = set()
    for index, row in enumerate(rows_for(state, bundle)):
        if (index >= len(SEEDS) or row.get('sha256') != sha or row.get('fair_trial') != index + 1
                or row.get('fair_seed') != SEEDS[index]
                or row.get('fair_collection') != state['configuration']['eval_seed']):
            raise ValueError('Candidate development schedule or fingerprint does not match its reservation')
        episode = row.get('episode_id')
        outcome = trial_outcome(row)
        if outcome != 'infrastructure_error' and (not episode or episode in episodes):
            raise ValueError('Candidate has a missing or repeated native episode identity')
        episodes.add(episode)
        trials.append({'trial': index + 1, 'seed': SEEDS[index], 'episode_id': episode,
                       'run_id': row.get('run_id'), 'native_task_complete': row.get('task_complete'),
                       'reason': row.get('reason'), 'returncode': row.get('returncode'), 'outcome': outcome})
    return {'bundle': bundle, 'sha256': sha, 'trials': trials,
            'success_count': sum(row['outcome'] in SUCCESS_OUTCOMES for row in trials)}


def interactive_counts(state):
    limits = interactive_limits(state)
    counts = dict.fromkeys(limits, 0)
    selectable = state['fair_campaign']['protocol'] == SELECTABLE_PROTOCOL
    records = state['results'] + ([state['active']] if state.get('active') else [])
    for row in records:
        if row.get('mode') != 'interactive':
            continue
        kind = row.get('fair_kind')
        if kind not in counts or counts[kind] >= limits[kind]:
            raise ValueError('Invalid interactive reservation or quota exceeded')
        index = counts[kind]
        expected_seed = SEEDS[index % len(SEEDS)]
        if selectable:
            if 'fair_requested_seed' not in row:
                raise ValueError('Missing development seed reservation')
            requested = row['fair_requested_seed']
            if requested is not None:
                if type(requested) is not int or requested not in SEEDS:
                    raise ValueError('Invalid development seed reservation')
                expected_seed = requested
        if (row.get('fair_trial') != index + 1 or type(row.get('fair_seed')) is not int
                or row['fair_seed'] != expected_seed
                or row.get('fair_collection') != state['configuration']['eval_seed']):
            raise ValueError('Interactive schedule does not match its reservation')
        if kind == 'observe' and any(step not in (None, 0) for step in (
                row.get('start_step_id'), row.get('end_step_id'), (row.get('evaluation') or {}).get('step_id'))):
            raise ValueError('Read-only observation contains a robot step')
        counts[kind] += 1
    if counts != state['fair_campaign']['interactive_started'] or sum(counts.values()) != state['exploration_started']:
        raise ValueError('Interactive ledger disagrees with the per-episode records')
    return counts


def best_candidate(candidates):
    """Compare native success totals. Python max retains the earliest registration on ties."""
    return max(candidates, key=lambda candidate: candidate['success_count'])


def selection_receipt(state):
    """Recompute the only permissible winner using private, pre-submission native results."""
    ledger = state['fair_campaign']
    order = ledger['registration_order']
    # freeze_exploration archives the author's transcript and workspace in a separate
    # agent_checkpoint package before it starts the selected program. It is not a controller.
    controllers = set(state['bundles'])
    checkpoint = (state.get('exploration_checkpoint') or {}).get('bundle')
    if checkpoint and state['bundles'].get(checkpoint, {}).get('kind') == 'agent_checkpoint':
        controllers.discard(checkpoint)
    if (not 1 <= len(order) <= MAX_CANDIDATES
            or len(set(order)) != len(order) or set(order) != controllers):
        raise ValueError('Invalid candidate registration ledger')
    candidates = [candidate_evidence(state, bundle) for bundle in order]
    if len({candidate['sha256'] for candidate in candidates}) != len(candidates):
        raise ValueError('A frozen candidate was scored more than once')
    episode_ids = set()
    for candidate in candidates:
        if len(candidate['trials']) != len(SEEDS):
            raise ValueError('Each registered candidate must complete all five development trials')
        if any(row['outcome'] == 'infrastructure_error' for row in candidate['trials']):
            raise ValueError('Development evidence has an infrastructure error; operator review required')
        for trial in candidate['trials']:
            if trial['episode_id'] in episode_ids:
                raise ValueError('Development candidates reused a native episode')
            episode_ids.add(trial['episode_id'])
    winner = best_candidate(candidates)
    if len(order) < MAX_CANDIDATES and winner['success_count'] != len(SEEDS):
        raise ValueError('Early selection requires five successes; otherwise score three candidates')
    if any(candidate['success_count'] == len(SEEDS) for candidate in candidates[:-1]):
        raise ValueError('Candidate registered after the first perfect score')
    submission = state.get('submission')
    if submission and any(row.get('fair_finished_at', float('inf')) > submission['at']
                          for candidate in order for row in rows_for(state, candidate)):
        raise ValueError('Development evidence was not finalized before submission')
    return {'protocol': ledger['protocol'], 'winner': winner['bundle'], 'sha256': winner['sha256'],
            'success_count': winner['success_count'], 'interactive_started': interactive_counts(state),
            'candidates': candidates}


def public_status(state):
    ledger = state['fair_campaign']
    limits = interactive_limits(state)
    values = []
    for bundle in ledger['registration_order']:
        evidence = candidate_evidence(state, bundle)
        values.append({'bundle': bundle, 'sha256': evidence['sha256'], 'ordinal': len(values) + 1,
                       'outcomes': [row['outcome'] for row in evidence['trials']],
                       'runs': [row['run_id'] for row in evidence['trials']],
                       'success_count': evidence['success_count']})
    best = best_candidate(values) if values else None
    ready = (values and all(len(value['outcomes']) == len(SEEDS) and 'infrastructure_error' not in value['outcomes']
                            for value in values) and (len(values) == MAX_CANDIDATES or best['success_count'] == len(SEEDS)))
    return {'protocol': ledger['protocol'], 'eligible_bundle': best['bundle'] if ready else None,
            'paused_for_infrastructure': any('infrastructure_error' in value['outcomes'] for value in values),
            'interactive_remaining': {kind: limit - ledger['interactive_started'][kind]
                                      for kind, limit in limits.items()},
            'candidate_limit': MAX_CANDIDATES, 'trials_per_candidate': len(SEEDS), 'candidates': values}
