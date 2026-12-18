"""Operator-only, prospective checkpoints between native DSH turns in a paired LIBERO run.

capture() must be explicitly invoked at the next candidate's intended starting boundary.
materialize() prepares a private recovery tree. It never installs a history, launches an
author, modifies a native journal, or writes the live supervisor state. In particular the
saved state is audit evidence, not a state file to restore. The caller retains the live
interactive ledger, published artifacts, and all transport and provider audit records.
"""
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

from harness.deepseek_cli.fair_idle import ENDPOINT, MODEL, fair_variant
from services.controller import fair_campaign
from services.controller.storage import persist, verify
from services.libero_pro.campaign_memory import INPUT, canonical, digest


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def file_hash(path, limit=None):
    with path.open('rb') as stream:
        if limit is None:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
        result = hashlib.sha256()
        while limit:
            block = stream.read(min(2**20, limit))
            require(block, 'Native journal became shorter than the captured prefix')
            result.update(block)
            limit -= len(block)
        return result.hexdigest()


def provider_failure_message(event):
    data = event.get('data') or {}
    kind = event.get('type')
    if kind == 'turn/end':
        error = (data.get('reason') or {}).get('error')
    elif kind == 'compaction/end':
        error = data.get('error')
    elif kind == 'assistant/attempt':
        stream = data.get('stream') or []
        tail = stream[-1] if stream and isinstance(stream[-1], dict) else {}
        error = ((tail.get('chunk') or {}).get('reason') or {}).get('failure')
    else:
        return None
    return error.get('message') if isinstance(error, dict) else error


def provider_rejection(event):
    message = provider_failure_message(event)
    return isinstance(message, str) and 'may contain inappropriate content' in message.lower()


def private_dir(path):
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and not info.st_mode & 0o077, 'Operator directory is not private')
    return path


def native_journal(root):
    home = root/'dsh-home'
    sid = read(home/'rax-session.json')['session_id']
    require(isinstance(sid, str) and re.fullmatch(r'session-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', sid),
            'Missing a root native DSH session')
    logs = list((home/'sessions').glob('*/*/session.v*.jsonl*'))
    require(len(logs) == 1 and logs[0].parent.name == sid and logs[0].name == 'session.v4.jsonl'
            and logs[0] == logs[0].resolve(), 'Expected a single root DSH v4 journal')
    return sid, logs[0]


@contextmanager
def exclusive(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), 'Invalid native/host lock')
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('The author or supervisor is still active') from exc
        yield


@contextmanager
def boundary(root):
    # Existing locks only. The caller cannot make a live writer harmless by toggling a flag.
    with ExitStack() as stack:
        for lock in ('launch.lock', 'owner.lock'):
            stack.enter_context(exclusive(root/lock))
        require(not (root/'agent.pid').exists(), 'Author process has not been reaped')
        sid, journal = native_journal(root)
        stack.enter_context(exclusive(journal.parent/'session.lock'))
        yield sid, journal


def attachment_paths(item):
    if isinstance(item, list):
        for obj in item:
            yield from attachment_paths(obj)
    elif isinstance(item, dict):
        if 'attachmentId' in item:
            raw = item['attachmentId']
            require(isinstance(raw, str) and re.fullmatch('sha256:[0-9a-f]{64}', raw)
                    and type(item.get('bytes')) is int and item['bytes'] >= 0,
                    'Unsupported native attachment reference')
            sha = raw[7:]
            base = Path('dsh-home/attachments/v1')
            if 'mediaType' in item:
                yield base/'objects'/sha[:2]/sha, (sha, item['bytes'])
            else:
                name = item.get('name')
                require(isinstance(name, str) and name not in ('', '.', '..') and Path(name).name == name,
                        'Invalid native attachment filename')
                yield base/'files'/sha[:2]/sha/name, (sha, item['bytes'])
                yield base/'file-objects'/sha[:2]/sha, (sha, item['bytes'])
        for val in item.values():
            yield from attachment_paths(val)


class RequestFrontier:
    """Prove that the flushed log ends at an unanswered request, with prior tool calls settled."""
    def __init__(self):
        self.turn = self.step = None
        self.pending = {}
        self.delivered = {}
        self.prune_target = None
        self.compacting = False
        self.before_dispatch = False
        self.previous_reply = False
        self.closed_step = None

    def add(self, kind, data, *, seq=None, sources=None, surface_op=None):
        prune_target, self.prune_target = self.prune_target, None
        if kind != 'agent/inbox/spliced':
            self.closed_step = None
        if kind == 'turn/start':
            self.turn = data['turn']
        elif kind == 'turn/end':
            self.turn = self.step = None
            self.before_dispatch = False
        elif kind == 'step/start':
            require(self.turn == data['turn'] and not self.pending, 'Open tool call at request boundary')
            self.step = data['step']
            self.before_dispatch = True
        elif kind == 'step/end':
            require((self.turn, self.step) == (data['turn'], data['step']), 'Unmatched native step end')
            self.closed_step = self.step
            self.step = None
            self.before_dispatch = False
        elif kind == 'tool/call':
            key = (data['turn'], data['step'], data['callId'])
            require(type(seq) is int and type(key[0]) is int and type(key[1]) is int and key[:2] == (self.turn, self.step)
                    and isinstance(key[2], str) and key[2] and key not in self.pending and key not in self.delivered,
                    'Repeated or unsequenced native tool call')
            self.pending[key] = seq
            self.before_dispatch = False
        elif kind == 'compaction/prune':
            targets = data.get('shadowedSeqs')
            if isinstance(targets, list) and len(targets) == 1 and type(targets[0]) is int:
                target = targets[0]
                span = data.get('shadowedRange')
                if (isinstance(span, dict) and type(span.get('start')) is int and type(span.get('end')) is int
                        and span == {'start': target, 'end': target}):
                    self.prune_target = target
            # A prune cannot prove an unanswered request inside a step.
            if self.step is not None:
                self.before_dispatch = False
        elif kind == 'tool/result':
            msg = data['message']
            key = (data['turn'], data['step'], msg['toolCallId'])
            require(type(seq) is int and type(key[0]) is int and type(key[1]) is int
                    and isinstance(key[2], str) and key[2] and isinstance(sources, list) and len(sources) == 1
                    and type(sources[0]) is int and 0 <= sources[0] < seq, 'Invalid native tool-result source')
            source = sources[0]
            # The DSH pruner only changes message.content. Keep a digest of the
            # remaining fields and a size, never the tool output or its metadata.
            meta = digest(canonical({**data, 'message': {k:v for k,v in msg.items() if k != 'content'}}))
            chars = sum(len(b['text']) for b in msg['content'] if b.get('type') == 'text')
            if surface_op == 'append':
                require(self.pending.get(key) == source, 'Native tool result does not settle an open call')
                del self.pending[key]
            else:
                previous = self.delivered.get(key)
                require(isinstance(surface_op, dict) and type(surface_op.get('startSeq')) is int
                        and type(surface_op.get('endSeq')) is int
                        and surface_op == {'op': 'replace', 'startSeq': source, 'endSeq': source}
                        and prune_target == source and previous is not None
                        and previous[:2] == (source, meta) and chars < previous[2],
                        'Invalid native pruned tool-result replacement')
            self.delivered[key] = (seq, meta, chars)
        elif kind == 'compaction/start':
            self.compacting = True
            self.before_dispatch = False
        elif kind == 'compaction/end':
            self.compacting = False
        elif kind in ('assistant/attempt', 'assistant/message'):
            self.previous_reply = True
            self.before_dispatch = False
        elif self.step is not None and kind not in ('system/message', 'user/message', 'request/header',
                'request/context', 'session/title', 'agent/inbox/spliced'):
            self.before_dispatch = False


def journal_info(root, sid, journal, *, boundary_kind=None, frontier=None):
    """Read native records, preserving the original bytes, and index only referenced binary objects."""
    refs = {}
    last = None
    count = 0
    provider_review = False
    with journal.open('rb') as source:
        for index, line in enumerate(source):
            require(line.endswith(b'\n'), 'Incomplete native journal line')
            event = json.loads(line)
            kind = event.get('type')
            if index == 0:
                require((kind, event.get('version'), event.get('id'), event.get('cwd')) ==
                        ('session', 4, sid, str(root/'agent-workspace')) and
                        not any(event.get(key) is not None for key in ('parentSession', 'agentPreset')) and
                        event.get('origin') != 'subagent', 'Native journal is not adoptable at the same workspace')
                continue
            require(type(event.get('seq')) is int and event['seq'] == index - 1,
                    'Noncontiguous native journal')
            data = event['data']
            if frontier is not None:
                frontier.add(kind, data, seq=event['seq'], sources=event.get('sourceEventSeqs'),
                             surface_op=event.get('surfaceOp'))
            # Keep the original provider disposition in the captured checkpoint.
            if provider_rejection(event):
                provider_review = True
            for path, ref in attachment_paths(data):
                require(refs.setdefault(path, ref) == ref, 'Conflicting native attachment references')
            last = event
            count += 1
    require(count > 0, 'Empty native session')
    reason = (last['data'].get('reason') or {}).get('kind') if last['type'] == 'turn/end' else None
    if boundary_kind == 'completed_turn':
        require(reason == 'completed', 'Candidate capture requires a durably completed native turn')
    elif boundary_kind == 'operator_paused':
        require(reason in ('completed', 'error', 'aborted', 'blocked', 'max-tokens', 'interrupted'),
                'Paused checkpoint requires an actual native terminal event')
    http = root/'dsh-home/rax-gateway-http.jsonl'
    if http.exists():
        require(http == http.resolve(), 'Invalid gateway journal')
        with http.open('rb') as stream:
            for line in stream:
                require(line.endswith(b'\n'), 'Truncated gateway status receipt')
                row = json.loads(line)
                if row.get('session_id') in (None, sid) and row.get('http_status') == 400:
                    provider_review = True
    return count, refs, provider_review, reason


def abandoned_bundle(base, live):
    """The single new registration of an unfinished opportunity, or None for an unregistered draft."""
    original = base['fair_campaign']['registration_order']
    order = live['fair_campaign']['registration_order']
    rows = live['results']
    n = len(base['results'])
    require(not any(live.get(k) for k in ('active', 'submission', 'formal_reserved', 'formal_batch',
                                          'exploration_checkpoint')), 'Development is active or closed')
    require(original == order[:len(original)] and len(order) - len(original) in (0, 1)
            and len(original) < fair_campaign.MAX_CANDIDATES and len(set(order)) == len(order)
            and set(base['bundles']) == set(original) and set(live['bundles']) == set(order)
            and all(live['bundles'][b] == base['bundles'][b] for b in original)
            and rows[:n] == base['results'] and base['configuration'] == live['configuration'],
            'Prior candidates, registration order or score evidence changed')
    current = order[-1] if len(order) > len(original) else None
    require(all(row.get('mode') == 'interactive' or
                (current and row.get('mode') == 'rehearsal' and row.get('bundle') == current)
                for row in rows[n:]), 'Suffix is outside the current candidate')
    if current:
        trials = fair_campaign.candidate_evidence(live, current)['trials']
        require(len(trials) < len(fair_campaign.SEEDS) and
                all(t['outcome'] != 'infrastructure_error' for t in trials),
                'A complete or unverified development score is protected')
    return current


def ledger(root, *, restoring_ordinal=None):
    state = read(root/'state.json')
    cfg = read(root/'configuration.json')
    lib = read(root/INPUT)
    # This record contains credential *paths*. Only the public provider binding is retained,
    # and we never open or copy any credential, auth home, profile or environment.
    routing = read(root/'agent-login.json')
    require((routing.get('agent_cli'), routing.get('provider'), routing.get('model'), routing.get('base_url')) ==
            ('dsh', 'custom-chat', MODEL, ENDPOINT), 'Unexpected author model or endpoint')
    pair = (cfg.get('eval_seed'), cfg.get('formal_eval_seed'))
    task = cfg['task']
    suffix = fair_variant(cfg.get('benchmark'), *pair)
    require(suffix and cfg['agent_cli'] == 'dsh'
            and cfg['root'] == str(root) and state['configuration'] == cfg
            and lib['condition'] == f'{task}_{suffix}' and type(lib['batch']) is int
            and lib['library_sha256'] == digest(canonical(lib['entries'])),
            'Mismatched run, paired condition or batch library')
    require(not any(state.get(key) for key in ('active', 'submission', 'formal_reserved', 'formal_batch',
                                              'exploration_checkpoint')), 'Development is active or closed')
    book = state['fair_campaign']
    order = book['registration_order']
    ordinal = len(order) + 1 if restoring_ordinal is None else restoring_ordinal
    limits = fair_campaign.interactive_limits(state)
    if book['protocol'] == fair_campaign.SELECTABLE_PROTOCOL:
        study = root.parent.parent/'fair-campaign'
        manifest = read(study/'manifest.json')
        position = lib['batch']
        require(manifest['schema'] == lib.get('schema') == 2 and 0 <= position < len(manifest['conditions'])
                and lib.get('ordinal') == position + 1 and lib.get('entry_count') == len(lib['entries']),
                'Invalid serial library receipt')
        row = manifest['conditions'][position]
        previous = manifest['conditions'][position - 1]['id'] if position else None
        before = study/'memory'/'before'/f"{position+1:02d}-{lib['condition']}.json"
        prior_record = study/'memory'/f"batch-{position-1:02d}.json"
        require((row['id'], row['task'], row['dev_collection'], row['formal_collection'])
                == (lib['condition'], task, *pair) and row['batch'] == position
                and lib['previous_condition'] == previous
                and lib['previous_record_sha256'] == (file_hash(prior_record) if position else None)
                and file_hash(before) == file_hash(root/INPUT), 'Serial library input changed')
    else:
        require(lib.get('schema') == 1, 'Invalid batch library receipt')
    require(1 <= ordinal <= fair_campaign.MAX_CANDIDATES
            and len(order) in (ordinal-1, ordinal)
            and len(order) == len(set(order)) and set(order) == set(state['bundles']),
            'No new candidate opportunity')
    require(all(r['mode'] in ('interactive', 'rehearsal') for r in state['results'])
            and all(r.get('bundle') in order for r in state['results'] if r['mode'] == 'rehearsal'),
            'Unknown trial in development evidence')
    hashes, episodes = set(), set()
    for bundle in order:
        manifest = state['bundles'][bundle]
        require(re.fullmatch('[0-9a-f]{32}', bundle) and manifest['directory'] == bundle,
                'Invalid prior controller identity')
        frozen = {k: manifest[k] for k in ('files', 'bytes', 'runtime_sha256', 'workspace_path')}
        require(digest(json.dumps(frozen, sort_keys=True).encode()) == manifest['sha256']
                and manifest['sha256'] not in hashes, 'Registered controller fingerprint changed or repeated')
        hashes.add(manifest['sha256'])
        verify(root/'bundles'/bundle, manifest)
        ev = fair_campaign.candidate_evidence(state, bundle)
        candidate_episodes = {t['episode_id'] for t in ev['trials']}
        require(episodes.isdisjoint(candidate_episodes), 'Registered candidates reused native evidence')
        episodes.update(candidate_episodes)
        healthy = all(t['outcome'] != 'infrastructure_error' for t in ev['trials'])
        if restoring_ordinal is not None and len(order) == ordinal and bundle == order[-1]:
            require(len(ev['trials']) < len(fair_campaign.SEEDS) and healthy,
                    'A complete or unverified development score is protected')
        else:
            require(len(ev['trials']) == len(fair_campaign.SEEDS) and ev['success_count'] < len(ev['trials'])
                    and healthy, 'Earlier candidate is incomplete, perfect, or needs operator review')
    used = fair_campaign.interactive_counts(state)
    return state, {'condition': lib['condition'], 'batch': lib['batch'], 'input_sha256': file_hash(root/INPUT),
                   'library_sha256': lib['library_sha256'], 'model': MODEL, 'base_url': ENDPOINT,
                   'configuration_sha256': file_hash(root/'configuration.json'), 'run_root': str(root),
                   'next_ordinal': ordinal, 'used': used, 'remaining': {
                       k: v - used[k] for k, v in limits.items()}}


def inventory(path, *, single_links=False):
    """Never traverse a workspace symlink. Preserve file content, access modes, and empty dirs."""
    records = {}
    def onerror(error):
        raise error

    for parent, dirs, files in os.walk(path, followlinks=False, onerror=onerror):
        for name in sorted(dirs + files):
            p = Path(parent)/name
            mode = p.lstat().st_mode
            key = p.relative_to(path).as_posix()
            if stat.S_ISLNK(mode):
                records[key] = {'link': os.readlink(p)}
            elif stat.S_ISDIR(mode):
                records[key] = {'directory': stat.S_IMODE(mode)}
            else:
                require(stat.S_ISREG(mode), 'Special files cannot be safely captured')
                if single_links:
                    require(p.stat().st_nlink == 1, 'Workspace contains a multiply linked regular file')
                records[key] = {'sha256': file_hash(p), 'mode': stat.S_IMODE(mode), 'size': p.stat().st_size}
    return records


def safe_workspace(root):
    workspace = root/'agent-workspace'
    require(workspace == workspace.resolve() and workspace.is_dir(), 'Invalid workspace root')
    records = inventory(workspace, single_links=True)
    for key, record in records.items():
        path = workspace/key
        if 'link' in record:
            target = path.resolve()
            require(target.is_relative_to(workspace) or
                    (key == 'runtime/autonomous_controller' and target == root/'published'),
                    'Workspace contains an unapproved external symlink')
    return records


def validate_copy(path, receipt):
    require(path.is_dir() and not path.is_symlink() and path.parent == path.parent.resolve()
            and (path/'receipt.json').resolve() == path/'receipt.json',
            'Invalid checkpoint location')
    actual = inventory(path)
    actual.pop('receipt.json', None)
    require(actual == receipt['files'] and read(path/'receipt.json') == receipt, 'Checkpoint integrity failed')


def publish(staging, dest, receipt):
    # Serialized by the launcher + supervisor locks. A pre-existing destination, including a
    # partial directory, must verify byte for byte and is never an implicit replacement.
    if os.path.lexists(dest):
        validate_copy(dest, receipt)
        return dest
    persist(staging/'receipt.json', receipt)
    for parent, _, names in os.walk(staging, topdown=False):
        for name in names:
            path = Path(parent)/name
            if not path.is_symlink():
                with path.open('rb') as stream:
                    os.fsync(stream.fileno())
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    staging.rename(dest)
    fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return dest


def capture(root, *, boundary_kind='completed_turn'):
    require(boundary_kind in ('completed_turn', 'operator_paused'), 'Unknown capture boundary')
    root = Path(root).resolve(strict=True)
    with boundary(root) as (sid, journal):
        return _capture_locked(root, sid, journal, boundary_kind)


def episode_roots(root):
    levels = {'native/results': 1, 'published/runs': 1, 'native/workspace/runtime/frames': 2}
    result = {}
    for name, depth in levels.items():
        base = root/name
        require(base == base.resolve(), 'Indirect episode directory')
        paths = sorted(base.glob('/'.join(['*'] * depth)))
        require(all(not p.is_symlink() and p == p.resolve() for p in paths), 'Indirect episode artifact')
        result[name] = [p.relative_to(base).as_posix() for p in paths if p.is_dir()]
    return result


def gateway_watermark(root):
    path = root/'dsh-home/rax-gateway-http.jsonl'
    require(path == path.resolve(), 'Indirect gateway audit path')
    if not path.exists():
        return {'bytes': 0, 'sha256': digest(b'')}
    return {'bytes': path.stat().st_size, 'sha256': file_hash(path)}


def capture_live(root, *, sid, event_count, ordinal, stopped):
    """Called only by the exclusive frontend dispatcher before acknowledgment of a real native flush."""
    from harness.deepseek_cli.candidate_frontier import LiveCut
    require(type(stopped) is LiveCut and type(event_count) is int and type(ordinal) is int,
            'A live frontend checkpoint requires the verified native freeze')
    root = Path(root).resolve(strict=True)
    stopped.verify(root, sid, event_count, ordinal)
    current, journal = native_journal(root)
    require(current == sid, 'Live native sender differs from the pinned journal')
    return _capture_locked(root, sid, journal, 'pre_dispatch', live=(event_count, ordinal, stopped))


def capture_stopped_score_boundary(root, ordinal=2):
    """Seal a stopped author's unmodified journal immediately after the grading step.

    This operator capture holds the launcher, supervisor and native journal writer locks.
    It does not simulate a live handshake or start a generation.
    """
    require(type(ordinal) is int and 2 <= ordinal <= fair_campaign.MAX_CANDIDATES,
            'A stopped grading boundary requires a previous frozen candidate')
    root = Path(root).resolve(strict=True)
    with boundary(root) as (sid, journal):
        formal = root/'formal.json'
        require(formal == formal.resolve() and not (root/'exploration-complete.json').exists()
                and (not formal.exists() or read(formal) == {'status':'exploration_incomplete'}),
                'Formal work has begun')
        return _capture_locked(root, sid, journal, 'stopped_score_boundary', stopped_ordinal=ordinal)


def stopped_score_proof(root, sid, journal, state, identity, ordinal, frontier):
    from harness.deepseek_cli.candidate_frontier import score_delivered

    require(identity['next_ordinal'] == ordinal and frontier.turn is not None and frontier.step is None
            and type(frontier.closed_step) is int and not frontier.pending and not frontier.compacting,
            'No settled native score step for this candidate')
    score = fair_campaign.public_status(state)['candidates'][-1]
    require(score['ordinal'] == ordinal-1 and len(score['runs']) == len(fair_campaign.SEEDS)
            and len(set(score['runs'])) == len(fair_campaign.SEEDS) and
            all(isinstance(run,str) and run for run in score['runs']) and
            state['results'][-1].get('mode') == 'rehearsal' and state['results'][-1].get('bundle') == score['bundle']
            and state['results'][-1].get('fair_trial') == len(fair_campaign.SEEDS),
            'The previous frozen candidate has no complete set of distinct scoring runs')
    tail = []
    step_time = None
    with journal.open('rb') as stream:
        for line in stream:
            event = json.loads(line)
            kind, data = event['type'], event.get('data',{})
            if kind == 'step/start':
                step_time = event['time']
                tail.clear()
            if kind == 'assistant/message':
                tail.clear()
            if step_time is not None:
                # Keep only metadata for the final four records; never copy message or tool bodies.
                tail.append((kind,event['seq'],event['time'],data.get('turn'),data.get('step')))
                if len(tail) > 4:
                    tail.pop(0)
    require([v[0] for v in tail] == ['assistant/message','tool/call','tool/result','step/end']
            and all((v[3],v[4]) == (frontier.turn,frontier.closed_step) for v in tail)
            and type(step_time) is int and all(type(v[2]) is int for v in tail)
            and [step_time,*[v[2] for v in tail]] == sorted([step_time,*[v[2] for v in tail]])
            and score_delivered(journal,score), 'The final native step does not uniquely deliver the ledger score')
    wire = root/'dsh-home/request-audit.jsonl'
    require(wire == wire.resolve() and wire.is_file(), 'Missing request audit at the scoring boundary')
    last = None
    offset = 0
    audit_hash = hashlib.sha256()
    with wire.open('rb') as stream:
        for raw in stream:
            require(raw.endswith(b'\n'), 'Incomplete wire receipt')
            row = json.loads(raw)
            when = row.get('at')
            require(type(when) in (int,float) and 0 < when*1000 < tail[0][2]
                    and row.get('session_id') in (None,sid),
                    'A model request is unbound or occurred after the grading reply')
            audit_hash.update(raw)
            last = (row, offset, hashlib.sha256(raw).hexdigest())
            offset += len(raw)
    require(last is not None and step_time <= last[0]['at']*1000 and
            (last[0].get('endpoint'),last[0].get('model'),last[0].get('output_limit_mode'),
             last[0].get('output_limit_fields'),last[0].get('max_tokens')) ==
            (ENDPOINT+'/chat/completions',MODEL,'provider-default',[],None),
            'Last audited model request does not belong to the closing scoring step')
    return dict(native_phase='between_steps', writer_state='stopped', native_turn=frontier.turn,
                native_step=frontier.closed_step+1, closed_native_step=frontier.closed_step,
                score_result_seq=tail[2][1], score_result_time_ms=tail[2][2], score_sha256=digest(canonical(score)),
                closed_step_seq=tail[3][1], wire_watermark={'bytes':offset,'sha256':audit_hash.hexdigest()},
                last_wire_offset=last[1], last_wire_sha256=last[2], last_wire_at=last[0]['at'])


def _capture_locked(root, sid, journal, boundary_kind, live=None, *, stopped_ordinal=None):
    state, identity = ledger(root)
    frontier = RequestFrontier() if live or stopped_ordinal is not None else None
    count, refs, provider_review, reason = journal_info(root, sid, journal, boundary_kind=boundary_kind,
                                                       frontier=frontier)
    stopped_proof = (stopped_score_proof(root,sid,journal,state,identity,stopped_ordinal,frontier)
                     if stopped_ordinal is not None else None)
    if live:
        event_count, ordinal, stopped = live
        phase = getattr(stopped, 'phase', 'before_wire')
        require(count == event_count and identity['next_ordinal'] == ordinal and not frontier.compacting
                and not frontier.pending and frontier.turn is not None,
                'Native pre-dispatch checkpoint does not match the handshake')
        if phase == 'between_steps':
            require(ordinal > 1 and frontier.step is None and type(frontier.closed_step) is int,
                    'Missing a settled grading step at the between-steps boundary')
            upcoming_step = frontier.closed_step + 1
        else:
            require(phase == 'before_wire' and frontier.before_dispatch and frontier.step is not None,
                    'Missing an unanswered native step')
            upcoming_step = frontier.step
        if ordinal == 1:
            require(not state['results'] and not frontier.previous_reply and (frontier.turn, frontier.step) == (1, 1),
                    'The first live boundary must precede the first author response')
    records = safe_workspace(root)
    store = private_dir(root/'candidate-checkpoints')
    dest = store/f"{identity['next_ordinal']:02d}"
    with tempfile.TemporaryDirectory(dir=store) as tmp:
        stage = Path(tmp)/'copy'
        stage.mkdir(mode=0o700)
        shutil.copytree(root/'agent-workspace', stage/'agent-workspace', symlinks=True)
        require(inventory(stage/'agent-workspace') == records, 'Workspace changed during copy')
        for path in [journal.relative_to(root), Path('dsh-home/rax-session.json'), *refs]:
            source = root/path
            require(source.resolve() == source and source.is_file(), 'Native material missing or indirect')
            target = stage/path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if path in refs:
                require((file_hash(target), target.stat().st_size) == refs[path],
                        'Invalid DSH attachment content')
        shutil.copyfile(root/'state.json', stage/'operator-state.json')
        require(read(stage/'operator-state.json') == state, 'Supervisor state changed during copy')
        receipt = dict(schema=1, identity=identity, native_sid=sid, events=count, last_seq=count-1,
                       boundary_kind=boundary_kind, terminal_reason=reason, provider_review=provider_review,
                       workspace_sha256=digest(canonical(records)), attachment_paths=len(refs),
                       journal=str(journal.relative_to(root)), files=inventory(stage))
        if live:
            stopped.verify(root, sid, event_count, ordinal)
            require((root/'state.json').read_bytes() == (stage/'operator-state.json').read_bytes()
                    and file_hash(journal) == receipt['files'][receipt['journal']]['sha256'],
                    'Native journal or supervisor state moved during the live capture')
            receipt.update(native_turn=frontier.turn, native_step=upcoming_step, episode_roots=episode_roots(root),
                           gateway_http_watermark=gateway_watermark(root))
            if phase == 'between_steps':
                receipt.update(live_phase=phase, closed_native_step=frontier.closed_step)
        if stopped_proof is not None:
            wire = root/'dsh-home/request-audit.jsonl'
            require(file_hash(wire) == stopped_proof['wire_watermark']['sha256']
                    and file_hash(journal) == receipt['files'][receipt['journal']]['sha256']
                    and file_hash(root/'state.json') == receipt['files']['operator-state.json']['sha256'],
                    'The stopped authority changed during checkpoint capture')
            receipt.update(stopped_proof, episode_roots=episode_roots(root),gateway_http_watermark=gateway_watermark(root))
        return publish(stage, dest, receipt)


def verified(root, ordinal, sid, journal, expected_sha256=None):
    require(type(ordinal) is int and 1 <= ordinal <= fair_campaign.MAX_CANDIDATES, 'Invalid candidate ordinal')
    state, identity = ledger(root, restoring_ordinal=ordinal)
    source = root/'candidate-checkpoints'/f'{ordinal:02d}'
    require(source == source.resolve() and (source/'receipt.json').resolve() == source/'receipt.json',
            'Indirect checkpoint path')
    if expected_sha256 is not None:
        require(file_hash(source/'receipt.json') == expected_sha256, 'Checkpoint receipt digest changed')
    old = read(source/'receipt.json')
    validate_copy(source, old)
    require(old['schema'] == 1 and old['native_sid'] == sid and old['journal'] == str(journal.relative_to(root))
            and identity['next_ordinal'] == ordinal and
            old['identity'] == dict(identity, used=old['identity']['used'], remaining=old['identity']['remaining']),
            'Checkpoint does not match this session, opportunity or batch input')
    base = read(source/'operator-state.json')
    require(len(base['fair_campaign']['registration_order']) + 1 == ordinal, 'Invalid checkpoint opportunity')
    abandoned_bundle(base, state)
    info = old['files'][old['journal']]
    require(file_hash(journal, info['size']) == info['sha256'], 'Native journal prefix changed')
    return source, old, identity


def verify_checkpoint(root, ordinal, *, expected_sha256=None):
    """Verify the complete private archive and its link to the live operator and native identities."""
    root = Path(root).resolve(strict=True)
    with boundary(root) as (sid, journal):
        _, receipt, _ = verified(root, ordinal, sid, journal, expected_sha256)
        return receipt


def last_native_time(journal, prefix_size):
    """Time of the last complete event included in an already digest-verified native prefix."""
    with journal.open('rb') as stream:
        for line in stream:
            position = stream.tell()
            if position == prefix_size:
                require(line.endswith(b'\n'), 'Native watermark splits an event')
                when = json.loads(line).get('time')
                require(type(when) is int and when > 0, 'Missing native cutoff time')
                return when
            require(position < prefix_size, 'Native watermark splits an event')
    raise ValueError('Native cutoff is missing')


def check_recovery_suffix(root, sid, journal, receipt, *, audit_watermark=None, generation_window=None):
    """Account for native and HTTP errors before archiving the full stopped generation."""
    require(receipt['native_sid'] == sid and journal == root/receipt['journal']
            and journal.resolve() == journal, 'Wrong native recovery journal')
    prefix = receipt['files'][receipt['journal']]
    require(file_hash(journal, prefix['size']) == prefix['sha256'], 'Native journal prefix changed')
    confirmations = {} if generation_window is None else {
        r['native_seq']: r for r in generation_window['requests'] if r['category'] == 'HTTP_400_CONTENT'}
    content_ids = {row['request_id'] for row in confirmations.values()}
    terminal_errors = {}
    seen = set()
    with journal.open('rb') as stream:
        stream.seek(prefix['size'])
        count = receipt['events']
        for line in stream:
            require(line.endswith(b'\n'), 'Incomplete native suffix')
            event = json.loads(line)
            require(type(event.get('seq')) is int and event['seq'] == count, 'Noncontiguous native suffix')
            if provider_rejection(event):
                data = event['data']
                failure = provider_failure_message(event)
                if event['type'] == 'turn/end':
                    require(terminal_errors.pop(data.get('turn'), None) == failure,
                            'New provider rejection requires operator review')
                else:
                    proof = confirmations.get(count)
                    require(proof and proof['native_sha256'] == hashlib.sha256(line).hexdigest()
                            and proof['native_event'] == event['type'], 'New provider rejection requires operator review')
                    terminal_errors[data.get('turn')] = failure
                    seen.add(count)
            count += 1
    require(seen == set(confirmations), 'Counted refusal missing from the native generation')
    mark = receipt.get('gateway_http_watermark')
    require(mark is None or audit_watermark is None or mark == audit_watermark, 'Conflicting HTTP watermarks')
    mark = mark or audit_watermark or {'bytes': 0, 'sha256': digest(b'')}
    length = mark['bytes']
    require(type(length) is int and length >= 0 and re.fullmatch('[0-9a-f]{64}', mark['sha256']),
            'Invalid pinned gateway watermark')
    http = root/'dsh-home/rax-gateway-http.jsonl'
    require(http == http.resolve(), 'Invalid gateway journal')
    if not http.exists():
        require(length == 0 and mark['sha256'] == digest(b''), 'Missing pinned gateway history')
        return
    require(file_hash(http, length) == mark['sha256'], 'Gateway audit prefix changed')
    if generation_window is not None:
        # Earlier windows were already settled and archived at their own cutoffs.
        window = generation_window['start']
        offset = window['watermarks']['http']
        require(offset >= length and file_hash(http, offset) == window['watermark_sha256']['http'],
                'Gateway generation prefix changed')
        length = offset
    with http.open('rb') as stream:
        # Historical snapshots did not bind an HTTP prefix. A later generation-start
        # watermark alone cannot establish that a response had arrived at capture time.
        legacy = (generation_window is None and 'gateway_http_watermark' not in receipt and audit_watermark is not None)
        if not legacy:
            stream.seek(length)
        native_cut = None
        for line in stream:
            require(line.endswith(b'\n'), 'Truncated gateway status receipt')
            row = json.loads(line)
            if row.get('session_id') not in (None, sid) or row.get('http_status') not in (400, 401, 403):
                continue
            status = row['http_status']
            if status == 400 and row.get('request_id') in content_ids:
                continue
            if legacy and stream.tell() <= length:
                if native_cut is None:
                    native_cut = last_native_time(journal, prefix['size'])
                when = row.get('at')
                require(type(when) in (int, float) and 0 < when <= native_cut / 1000,
                        f'HTTP {status} cannot be placed before the saved native checkpoint')
                continue
            raise ValueError(f'New or unresolved HTTP {status} requires operator review')


def materialize(root, ordinal, *, expected_sha256=None):
    """Verify the captured prefix and stage its author files, never its old operator state."""
    root = Path(root).resolve(strict=True)
    with boundary(root) as (sid, journal):
        source, old, identity = verified(root, ordinal, sid, journal, expected_sha256)
        check_recovery_suffix(root, sid, journal, old)
        store = private_dir(root/'candidate-recovery')
        dest = store/f'{ordinal:02d}'
        with tempfile.TemporaryDirectory(dir=store) as tmp:
            stage = Path(tmp)/'copy'
            stage.mkdir(mode=0o700)
            for name in ('agent-workspace', 'dsh-home'):
                shutil.copytree(source/name, stage/name, symlinks=True)
            expected = {k: v for k, v in old['files'].items() if k != 'operator-state.json'}
            require(inventory(stage) == expected, 'Recovery files differ from the checkpoint')
            receipt = dict(schema=1, checkpoint_sha256=file_hash(source/'receipt.json'),
                           native_sid=sid, identity=identity, files=expected)
            return publish(stage, dest, receipt)
