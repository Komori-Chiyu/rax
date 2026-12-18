"""Candidate-level scheduling for the paired LIBERO study; frozen formal runs are final."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from services.controller.storage import persist


POLICY = "candidate-recovery-policy.json"
CHECKPOINT_RESUME = "candidate_checkpoint_pending"
REWIND = "candidate_rewind_required"
ROUND_POLICY = "task-restart-policy.json"


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def enable(study, condition, session):
    """Attach the operator's manifest-bound decision to newly prepared author sessions."""
    campaign = study / POLICY
    if not campaign.is_file():
        return False
    expected = dict(schema=1, scope="current_candidate", threshold=3, max_restarts=None,
                    manifest_sha256=fingerprint(study / "manifest.json"))
    configured = read(campaign)
    amended = dict(expected, schema=2, count_content_refusals=True)
    if configured not in (expected, amended):
        raise ValueError("Candidate recovery policy does not match this manifest")
    policy = session / "candidate-policy.json"
    value = dict(schema=1, enabled=True, threshold=3, condition=condition["id"])
    if configured == amended:
        value.update(schema=2, count_content_refusals=True)
    if policy.exists():
        if read(policy) != value:
            raise ValueError("Candidate recovery session policy changed")
    else:
        persist(policy, value)
    return True


def attempts_in_generation(attempts):
    for index in range(len(attempts) - 1, -1, -1):
        if attempts[index].get("kind") == CHECKPOINT_RESUME:
            return len(attempts) - index
    return len(attempts)


def round_limit_receipt(session, folder, directory):
    """Count sealed threshold windows for this original condition session. No locks or writes."""
    from harness.deepseek_cli import candidate_frontier as frontier, gateway_errors
    from services.controller import candidate_restore as restore, fair_campaign
    from services.controller.candidate_checkpoint import require

    if directory is None:
        return None
    session, folder, directory = map(Path, (session, folder, directory))
    study = folder.parent.parent
    policy_file = study/ROUND_POLICY
    if not policy_file.exists():
        return None
    require(folder.parent.name == 'conditions' and folder == folder.resolve()
            and policy_file == policy_file.resolve(), 'Invalid round limit policy location')
    manifest = study/'manifest.json'
    contract = dict(schema=1, scope='condition_attempt', max_rounds=15, threshold=3,
                    action='restart_task', manifest_sha256=fingerprint(manifest))
    require(read(policy_file) == contract and sum(c['id'] == folder.name for c in read(manifest)['conditions']) == 1,
            'Round limit does not match the manifest and condition')
    maximum = contract['max_rounds']
    if len(list((session/'candidate-generations').glob('*/*/threshold.json'))) < maximum:
        return None
    bound, _ = restore.bound_root(folder)
    require(bound == session and frontier.current(session) == directory, 'Round limit session or generation changed')
    state = read(session/'state.json')
    if (frontier.protected(state) or state.get('active') or (folder/'result.json').exists()
            or (session/'exploration-complete.json').exists() or (session/'agent.pid').exists()
            or ((session/'formal.json').exists() and read(session/'formal.json') != {'status':'exploration_incomplete'})):
        return None
    ordinal, generation = int(directory.parent.name), int(directory.name)
    order = state['fair_campaign']['registration_order']
    require(len(order) in (ordinal-1, ordinal), 'Registered candidates differ from the last opportunity')
    if len(order) == ordinal and len(fair_campaign.candidate_evidence(state, order[-1])['trials']) == len(fair_campaign.SEEDS):
        return None
    native_sid = read(session/'dsh-home/rax-session.json')['session_id']
    require(native_sid.startswith('session-') and gateway_errors.UUID.fullmatch(native_sid[8:]), 'Invalid native SID')
    used = set()
    native_events = set()
    totals = Counter()
    rounds = []
    previous_end = dict(wire=0, http=0)
    for candidate in range(1, ordinal+1):
        cp_dir = session/'candidate-checkpoints'/f'{candidate:02d}'
        checkpoint_path = restore.preserve_path(cp_dir, 'receipt.json')
        checkpoint = read(checkpoint_path)
        digest = fingerprint(checkpoint_path)
        require(checkpoint['native_sid'] == native_sid and checkpoint['identity']['next_ordinal'] == candidate
                and checkpoint['identity']['run_root'] == str(session)
                and checkpoint['identity']['condition'] == folder.name, 'Candidate checkpoint binding changed')
        gen_base = session/'candidate-generations'/f'{candidate:02d}'
        latest = max(int(p.parent.name) for p in gen_base.glob('*/start.json'))
        previous_proof = None
        for number in range(1, latest+1):
            gen = frontier.generation_path(session, candidate, number)
            start = read(restore.preserve_path(gen, 'start.json'))
            ident = dict(ordinal=candidate, generation=number, native_sid=native_sid, checkpoint_sha256=digest)
            require(all(start.get(k) == v for k,v in ident.items()), 'Historical generation identity changed')
            marks = start['watermarks']
            if number > 1:
                # Early v1 starts predate the optional predecessor digest.
                require(previous_proof is not None and start.get('prior_threshold_sha256', previous_proof) == previous_proof
                        and marks == previous_end, 'Missing or changed predecessor threshold')
            require(all(type(marks[k]) is int and marks[k] >= previous_end[k] for k in previous_end),
                    'Overlapping generation watermarks')
            path = restore.preserve_path(gen, 'threshold.json')
            if not path.exists():  # A completed candidate's last generation may have no gateway failure.
                previous_proof = None
                previous_end = marks
                continue
            raw = path.read_bytes()
            proof = json.loads(raw)
            rows = proof['requests']
            end = proof['watermarks']['end']
            require(all(proof.get(k) == v for k,v in ident.items()) and proof['watermarks']['start'] == marks
                    and proof['status'] in ('candidate_restart_pending','requires_provider_review')
                    and type(proof['count']) is int and len(rows) == proof['count'] >= contract['threshold']
                    and all(type(end[k]) is int and end[k] > marks[k] for k in previous_end),
                    'Invalid sealed gateway threshold')
            previous_proof = hashlib.sha256(raw).hexdigest()
            previous_end = end
            _check_round_requests(session, folder, checkpoint, previous_proof, rows, marks, end,
                                  used, native_events, totals)
            rounds.append(dict(ordinal=candidate, generation=number, threshold_sha256=previous_proof,
                               checkpoint_sha256=digest, count=len(rows)))
    if len(rounds) < maximum:
        return None
    require(read(session/'state.json') == state and frontier.current(session) == directory,
            'Candidate state changed during round audit')
    chain = hashlib.sha256(json.dumps(rounds, sort_keys=True, separators=(',',':')).encode()).hexdigest()
    return dict(status='candidate_round_limit_reached', condition=folder.name, session=str(session), sid=session.name,
                native_sid=native_sid, ordinal=ordinal, generation=generation, max_rounds=maximum,
                threshold=contract['threshold'], total_failed_rounds=len(rounds), checkpoint_sha256=digest,
                evidence_sha256=chain, manifest_sha256=contract['manifest_sha256'],
                rounds=rounds[:maximum], categories=dict(totals))


def _check_round_requests(session, folder, checkpoint, proof_hash, rows, marks, end, used, native_events, totals):
    """Check each sealed request against the corresponding HTTP, wire and native evidence."""
    from harness.deepseek_cli import gateway_errors as errors
    from harness.deepseek_cli.fair_idle import LIMIT
    from services.controller.candidate_checkpoint import require
    from services.controller.candidate_restore import STORE, preserve_path

    home = session/'dsh-home'
    replies = {}
    with preserve_path(home, 'rax-gateway-http.jsonl').open('rb') as http:
        http.seek(marks['http'])
        while http.tell() < end['http']:
            raw = http.readline()
            require(raw.endswith(b'\n') and http.tell() <= end['http'], 'Incomplete HTTP audit window')
            event = json.loads(raw)
            if event.get('session_id') in (None, checkpoint['native_sid']):
                replies.setdefault(event.get('request_id'), set()).add(
                    (event.get('http_status'), errors.milliseconds(event.get('at'))))
    archived = preserve_path(folder, f'{STORE}/{proof_hash}/before/session.v4.jsonl')
    native = archived if archived.is_file() else preserve_path(session, checkpoint['journal'])
    with preserve_path(home, 'request-audit.jsonl').open('rb') as wire:
        multiplicity = Counter()
        times = {}
        wire.seek(marks['wire'])
        while wire.tell() < end['wire']:
            raw = wire.readline()
            require(raw.endswith(b'\n') and wire.tell() <= end['wire'], 'Incomplete wire audit window')
            entry = json.loads(raw)
            multiplicity[entry.get('request_id')] += 1
            times[wire.tell()] = errors.milliseconds(entry.get('at'))
        next_time = dict(zip(times, list(times.values())[1:]))
        for row in rows:
            ident, tag = row['request_id'], row['category']
            require(isinstance(ident,str) and errors.UUID.fullmatch(ident) and ident not in used
                    and tag in errors.RETRYABLE | {'HTTP_400_CONTENT'}, 'Repeated or unconfirmed gateway error')
            expected = 400 if tag == 'HTTP_400_CONTENT' else int(tag[5:])
            when = row['request_at_ms']
            responses = replies.get(ident, ())
            require(responses and all(status == expected and at is not None and at >= when for status,at in responses)
                    and multiplicity[ident] == 1
                    and marks['wire'] <= row['wire_offset'] < end['wire'],
                    'Request lies outside its HTTP or wire window')
            wire.seek(row['wire_offset'])
            raw = wire.readline()
            event = json.loads(raw)
            require(raw.endswith(b'\n') and wire.tell() <= end['wire']
                    and hashlib.sha256(raw).hexdigest() == row['wire_sha256']
                    and event.get('request_id') == ident and event.get('session_id') in (None, checkpoint['native_sid'])
                    and type(when) is int and when == times[wire.tell()]
                    and (event.get('endpoint'),event.get('model')) == (errors.ENDPOINT+'/chat/completions',errors.MODEL)
                    and event.get('output_limit_mode') == 'provider-default' and event.get('output_limit_fields') == []
                    and not {'max_completion_tokens', 'max_output_tokens'}.intersection(event)
                    and 'max_tokens' in event and event['max_tokens'] is None, 'Wire evidence changed')
            if tag == 'HTTP_400_CONTENT':
                with native.open('rb') as stream:
                    header = json.loads(stream.readline())
                    require((header.get('type'), header.get('id'), header.get('cwd')) ==
                            ('session', checkpoint['native_sid'], str(session/'agent-workspace')), 'Wrong native journal')
                    stream.seek(row['native_offset'])
                    raw = stream.readline(LIMIT+1)
                require(len(raw) <= LIMIT and raw.endswith(b'\n'), 'Incomplete native failure event')
                item = json.loads(raw)
                kind, data = item.get('type'), item['data']
                digest = hashlib.sha256(raw).hexdigest()
                require(digest == row['native_sha256'] and digest not in native_events
                        and type(item.get('time')) is int and when <= item['time']
                        and (wire.tell() not in next_time or item['time'] < next_time[wire.tell()])
                        and item['seq'] == row['native_seq']
                        and kind == row['native_event'] and kind in ('assistant/attempt','compaction/end'),
                        'Native content refusal evidence changed')
                if kind == 'compaction/end':
                    failure = dict(message=data.get('error'))
                else:
                    tail = data['stream'][-1]
                    reason = tail['chunk']['reason']
                    require(tail['type'] == 'chunk' and tail['chunk']['type'] == 'finish' and reason['kind'] == 'error',
                            'Invalid native failure event')
                    failure = reason['failure']
                require(errors.classify(failure,400,summary=kind=='compaction/end') == tag,
                        'Unconfirmed native content refusal')
                native_events.add(digest)
            used.add(ident)
            totals[tag] += 1


def action(session, folder, attempts, *, settle=False):
    """Describe the next action for a stopped author. Ordinary launches need no checkpoint ticket."""
    if not (session / "candidate-policy.json").exists():
        return {}
    from harness.deepseek_cli import candidate_frontier as frontier

    directory = frontier.current(session)
    if directory is None:
        return {}
    start_path = directory / "start.json"
    start = read(start_path)
    ordinal, generation = start["ordinal"], start["generation"]
    if directory != frontier.generation_path(session, ordinal, generation):
        raise ValueError("Recovery directory and candidate generation disagree")
    threshold_file = directory / "threshold.json"
    decision = frontier.threshold(session, directory) if threshold_file.is_file() or settle else None
    if decision:
        if any(decision.get(k) != start.get(k) for k in ("ordinal", "generation", "native_sid", "checkpoint_sha256")):
            raise ValueError("Gateway decision belongs to a different candidate")
        disposition = frontier.effective_status(session, decision)
        if disposition == "requires_provider_review":
            return dict(status="needs_review", reason="gateway_refusal", ordinal=ordinal, generation=generation)
        if disposition != "candidate_restart_pending" or decision.get("count", 0) < 3:
            raise ValueError("Invalid candidate recovery decision")
        return dict(status=REWIND, ordinal=ordinal, generation=generation,
                    checkpoint_sha256=start["checkpoint_sha256"], evidence_sha256=fingerprint(threshold_file))

    token = fingerprint(start_path)
    if any(a.get("candidate_start_sha256") == token for a in attempts):
        return {}
    if generation == 1:
        # A candidate normally begins within the running author. Only the independently
        # authorized, pre-checkpoint historical drawer can resume its first generation here.
        approval = folder / "operator-candidate-resume.json"
        if not approval.is_file():
            return {}
        grant = read(approval)
        if grant.get("candidate_start_sha256") != token:
            return {}
        if (grant.get("session") != str(session) or grant.get("attempts_sha256") != fingerprint(folder/"attempts.json")
                or grant.get("checkpoint_sha256") != start["checkpoint_sha256"]):
            raise ValueError("Historical candidate resume receipt or launcher history changed")
    return dict(status=CHECKPOINT_RESUME, ordinal=ordinal, generation=generation,
                checkpoint_sha256=start["checkpoint_sha256"], candidate_start_sha256=token)


def rewind(folder, session, row):
    """Install a stopped candidate snapshot before creating the next request-counting window."""
    from harness.deepseek_cli import candidate_frontier as frontier
    from services.controller.candidate_restore import restore_candidate, verify_restoration

    result = restore_candidate(folder, row["ordinal"], checkpoint_sha256=row["checkpoint_sha256"],
                               recovery_id=row["evidence_sha256"])
    if result.get("status") != "restored":
        raise ValueError("Candidate restoration was not verified")
    verify_restoration(folder, row["ordinal"], checkpoint_sha256=row["checkpoint_sha256"],
                       recovery_id=row["evidence_sha256"], current=True)
    frontier.begin_generation(session, row["ordinal"], row["generation"] + 1,
                              checkpoint_sha256=row["checkpoint_sha256"], restored_from=row["evidence_sha256"])
