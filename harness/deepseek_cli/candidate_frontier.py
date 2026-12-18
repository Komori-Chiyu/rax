"""Trusted live candidate checkpoints and request watermarks for paired LIBERO sessions."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import select
import socket
import struct
import time

from harness import agent_host
from harness.deepseek_cli import docker_shell, gateway_errors
from harness.deepseek_cli.fair_idle import ENDPOINT, MODEL, fair_variant
from services.controller import candidate_checkpoint as cp, fair_campaign
from services.controller.storage import persist

METHOD = 'rax/native-candidate-frontier'
AUDITS = {'wire': 'request-audit.jsonl', 'http': 'rax-gateway-http.jsonl'}


class AuthorBusy(RuntimeError):
    """An existing author-side tool must finish before this request may proceed."""


def policy(root):
    path = root/'candidate-policy.json'
    if not path.exists():
        return False
    cp.require(path.resolve() == path and path.stat().st_uid == os.geteuid()
               and not path.stat().st_mode & 0o022, 'Invalid candidate policy owner')
    item = cp.read(path)
    cfg = cp.read(root/'configuration.json')
    perturbation = fair_variant(cfg.get('benchmark'), cfg.get('eval_seed'), cfg.get('formal_eval_seed'))
    login = cp.read(root/'agent-login.json')
    original = dict(schema=1, enabled=True, threshold=3, condition=f"{cfg['task']}_{perturbation}")
    amended = dict(original, schema=2, count_content_refusals=True)
    cp.require(perturbation and cfg['agent_cli'] == 'dsh'
               and cfg['root'] == str(root) and login.get('provider') == 'custom-chat'
               and (login.get('base_url'), login.get('model')) == (ENDPOINT, MODEL)
               and item in (original, amended),
               'Candidate policy does not match this condition')
    return item['schema']


def effective_status(root, decision):
    """Interpret an immutable v1 threshold under the policy active for this condition."""
    status = decision['status']
    if (status == 'requires_provider_review' and cp.read(root/'candidate-policy.json').get('schema') == 2
            and policy(root) == 2):
        rows = decision.get('requests', [])
        cp.require(len(rows) == decision['count'] >= 3 and
                   len({r['request_id'] for r in rows}) == len(rows) and
                   any(r['category'] == 'HTTP_400_CONTENT' for r in rows) and
                   all(r['category'] in gateway_errors.RETRYABLE | {'HTTP_400_CONTENT'} for r in rows),
                   'Invalid historical gateway threshold')
        return 'candidate_restart_pending'
    return status


def watermarks(root):
    marks = {}
    for key, name in AUDITS.items():
        path = root/'dsh-home'/name
        cp.require(path.resolve() == path, 'Indirect operator audit')
        marks[key] = path.stat().st_size if path.exists() else 0
    return marks


def generation_path(root, ordinal, generation):
    cp.require(type(ordinal) is int and 1 <= ordinal <= fair_campaign.MAX_CANDIDATES
               and type(generation) is int and generation >= 1, 'Invalid candidate generation')
    return root/'candidate-generations'/f'{ordinal:02d}'/f'{generation:04d}'


def current(root):
    base = root/'candidate-generations'
    dirs = [p.parent for p in base.glob('*/*/start.json')]
    for path in dirs:
        cp.require(path == generation_path(root, int(path.parent.name), int(path.name))
                   and path == path.resolve(), 'Invalid generation directory')
    return max(dirs, key=lambda x: (int(x.parent.name), int(x.name)), default=None)


def _begin(root, ordinal, generation, digest, checkpoint):
    folder = generation_path(root, ordinal, generation)
    cp.require(folder == folder.resolve() and checkpoint['identity']['next_ordinal'] == ordinal
               and digest == cp.file_hash(root/'candidate-checkpoints'/f'{ordinal:02d}'/'receipt.json'),
               'Invalid candidate checkpoint identity')
    ident = dict(schema=1, ordinal=ordinal, generation=generation, checkpoint_sha256=digest,
                 native_sid=checkpoint['native_sid'])
    start = folder/'start.json'
    if start.exists():
        existing = cp.read(start)
        cp.require(all(existing.get(k) == v for k, v in ident.items()), 'Generation identity changed')
        return folder
    previous = current(root)
    if generation > 1:
        cp.require(previous == generation_path(root, ordinal, generation-1)
                   and (previous/'threshold.json').is_file()
                   and effective_status(root, cp.read(previous/'threshold.json')) == 'candidate_restart_pending',
                   'Previous generation is not recoverable')
        if policy(root) == 2:
            ident['prior_threshold_sha256'] = cp.file_hash(previous/'threshold.json')
    else:
        cp.require((previous is None and ordinal == 1) or
                   (previous is not None and ordinal == int(previous.parent.name)+1
                    and threshold(root, previous) is None), 'Unexpected candidate order')
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    marks = watermarks(root)
    sums = {k: cp.file_hash(root/'dsh-home'/name, marks[k]) if marks[k] else sha256(b'').hexdigest()
            for k, name in AUDITS.items()}
    persist(start, dict(ident, at=time.time(), watermarks=marks, watermark_sha256=sums))
    return folder


def begin_generation(root, ordinal, generation, *, checkpoint_sha256, restored_from=None):
    """Open an operator-approved generation while both ordinary owners are stopped."""
    root = Path(root).resolve(strict=True)
    cp.require(policy(root), 'Missing candidate policy')
    with cp.boundary(root) as (sid, journal):
        _, checkpoint, _ = cp.verified(root, ordinal, sid, journal, checkpoint_sha256)
        if generation > 1 and policy(root) == 2:
            # The live journal is now the checkpoint prefix. The native records for the
            # failed generation are verified in the restoration transaction before this call.
            previous = generation_path(root, ordinal, generation - 1)
            decision = cp.read(previous/'threshold.json')
            cp.require(restored_from == cp.file_hash(previous/'threshold.json') and
                       decision['watermarks']['end'] == watermarks(root) and
                       cp.file_hash(journal) == checkpoint['files'][checkpoint['journal']]['sha256'] and
                       cp.file_hash(root/'state.json') == checkpoint['files']['operator-state.json']['sha256'],
                       'New generation differs from the verified restoration')
        elif generation > 1:
            first = cp.read(generation_path(root, ordinal, 1)/'start.json')
            initial = dict(bytes=first['watermarks']['http'], sha256=first['watermark_sha256']['http'])
            cp.check_recovery_suffix(root, sid, journal, checkpoint,
                                     audit_watermark=None if 'gateway_http_watermark' in checkpoint else initial)
        return _begin(root, ordinal, generation, checkpoint_sha256, checkpoint)


def protected(state):
    return bool(state.get('submission') or state.get('formal_reserved') or state.get('formal_batch')
                or state.get('exploration_checkpoint'))


def threshold(root, generation_dir):
    """Emit one receipt for three unique, attributable errors at or after this watermark."""
    root, folder = Path(root).resolve(strict=True), Path(generation_dir).resolve(strict=True)
    start = cp.read(folder/'start.json')
    cp.require(folder == generation_path(root, start['ordinal'], start['generation']), 'Wrong generation root')
    state = cp.read(root/'state.json')
    if protected(state):
        return None
    order = state['fair_campaign']['registration_order']
    if len(order) >= start['ordinal']:
        evidence = fair_campaign.candidate_evidence(state, order[start['ordinal']-1])
        if len(evidence['trials']) == len(fair_campaign.SEEDS):
            return None  # A completely scored opportunity is immutable, whatever its score.
    output = folder/'threshold.json'
    if output.exists():
        return cp.read(output)
    marks, now = start['watermarks'], watermarks(root)
    confirmed = counted_requests(root, start, now)
    if len(confirmed) < 3:
        return None
    review = any(r['category'] == 'HTTP_400_CONTENT' for r in confirmed) and policy(root) != 2
    status = 'requires_provider_review' if review else 'candidate_restart_pending'
    result = dict(start, status=status, at=time.time(), count=len(confirmed), requests=confirmed,
                  watermarks={'start': marks, 'end': now})
    persist(output, result)
    return result


def counted_requests(root, start, now):
    marks = start['watermarks']
    cp.require(all(now[key] >= marks[key] for key in AUDITS), 'Operator audit was truncated')
    if now['http'] == marks['http']:
        return []
    possible = set()
    with (root/'dsh-home'/AUDITS['http']).open('rb') as stream:
        stream.seek(marks['http'])
        for line in stream:
            cp.require(line.endswith(b'\n'), 'Incomplete HTTP receipt')
            row = json.loads(line)
            ident = row.get('request_id')
            if (isinstance(ident, str) and gateway_errors.UUID.fullmatch(ident)
                    and row.get('http_status') in (400, 502, 503, 504)
                    and row.get('session_id') in (None, start['native_sid'])):
                possible.add(ident)
    if len(possible) < 3:
        return []
    report = gateway_errors.scan(root/'dsh-home', start['native_sid'])
    cp.require(not report.get('incomplete'), 'Unverifiable native gateway audit')
    confirmed = [row for row in (*report['requests'], *report['content_receipts'])
                 if row.get('request_id') in possible and row['wire_offset'] >= marks['wire']]
    confirmed.sort(key=lambda row: row['wire_offset'])
    return confirmed


def verified_window(root, identity):
    """Rebuild this stopped generation's threshold from the original wire, HTTP and native logs."""
    if not (root/'candidate-policy.json').is_file() or policy(root) != 2:
        return None
    directory = current(root)
    cp.require(directory is not None and cp.file_hash(directory/'threshold.json') == identity['recovery_id'],
               'Wrong stopped generation threshold')
    decision, start = cp.read(directory/'threshold.json'), cp.read(directory/'start.json')
    cp.require(all(start[k] == identity[k] == decision[k] for k in ('ordinal', 'native_sid', 'checkpoint_sha256'))
               and directory == generation_path(root, start['ordinal'], start['generation'])
               and decision['generation'] == start['generation'] and effective_status(root, decision) == 'candidate_restart_pending',
               'Threshold differs from the stopped candidate')
    marks = start['watermarks']
    if start['generation'] > 1:
        prior = generation_path(root, start['ordinal'], start['generation'] - 1)/'threshold.json'
        cp.require(start['prior_threshold_sha256'] == cp.file_hash(prior) and cp.read(prior)['watermarks']['end'] == marks,
                   'Generation windows are discontinuous')
    for key, name in AUDITS.items():
        path = root/'dsh-home'/name
        cp.require(start['watermark_sha256'][key] == cp.file_hash(path, marks[key]), 'Audit prefix changed')
    end = watermarks(root)
    cp.require(decision['watermarks'] == dict(start=marks, end=end), 'Requests changed after threshold')
    rows = counted_requests(root, start, end)
    cp.require(len({r['request_id'] for r in rows}) == len(rows) == decision['count'] >= 3 and rows == decision['requests'],
               'Gateway receipt cannot be reproduced')
    return dict(start=start, requests=rows)


def bounded_argv(pid, count):
    """Read only fixed executable flags, never the task positional or environment."""
    with open(f'/proc/{pid}/cmdline', 'rb', buffering=0) as stream:
        values, field = [], bytearray()
        while len(values) < count:
            byte = stream.read(1)
            cp.require(byte and len(field) < 8192, 'Invalid native agent argv')
            if byte == b'\0':
                values.append(os.fsdecode(bytes(field)))
                field.clear()
            else:
                field.extend(byte)
        return values


def peer_owner(frontend, connection):
    root = frontend.s.config.root.resolve()
    pid, uid, _ = struct.unpack('3i', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    wrapper = agent_host.recorded(frontend.agent_pid_file)
    cp.require(wrapper and uid == os.geteuid() and pid in agent_host.descendants(wrapper), 'Wrong native peer')
    stat = Path(f'/proc/{pid}/stat').read_text()
    cp.require(int(stat[stat.rindex(')')+2:].split()[1]) == wrapper, 'Expected the direct native agent')
    children = Path(f'/proc/{wrapper}/task/{wrapper}/children').read_text().split()
    cp.require(children == [str(pid)], 'Ambiguous native agent ownership')
    login = cp.read(root/'agent-login.json')
    exe, binary, *flags = bounded_argv(pid, 5)
    cp.require(Path(exe).resolve() == Path(login['node']).resolve() == Path(f'/proc/{pid}/exe').resolve()
               and Path(binary).resolve() == Path(login['binary']).resolve()
               and flags == ['--profile', 'headless', '--json']
               and Path(f'/proc/{pid}/cwd').resolve() == root/'agent-workspace', 'Native profile mismatch')
    return pid, wrapper


def holds_writer(pid, path):
    target = path.stat()
    for fd in Path(f'/proc/{pid}/fd').iterdir():
        try:
            info = fd.stat()
            if (info.st_dev, info.st_ino) != (target.st_dev, target.st_ino):
                continue
            lines = Path(f'/proc/{pid}/fdinfo/{fd.name}').read_text().splitlines()
            if any(line.startswith('lock:') and 'FLOCK' in line.split() and 'WRITE' in line.split() for line in lines):
                return True
        except FileNotFoundError:
            continue
    return False


def score_delivered(journal, score):
    """Require the full ledger-backed public report in the just-completed native tool step."""
    calls = set()
    delivered = False
    def includes(node):
        if isinstance(node, list):
            return any(map(includes, node))
        if isinstance(node, dict):
            return node == score or any(map(includes, node.values()))
        if not isinstance(node, str) or len(node) > 2**20 or score['bundle'] not in node:
            return False
        # The public SDK can be called from a shell. Accept only a full serialized score,
        # including the five allocation-specific run IDs. Command text is never evidence.
        for candidate in (node, *node.splitlines()):
            if candidate.lstrip().startswith(('{', '[')) and score['bundle'] in candidate:
                try:
                    if includes(json.loads(candidate)):
                        return True
                except (ValueError, RecursionError):
                    continue
        return False
    with journal.open('rb') as stream:
        for line in stream:
            item = json.loads(line)
            kind, data = item.get('type'), item.get('data', {})
            if kind in ('assistant/message', 'assistant/attempt'):
                delivered = False
            if kind == 'tool/call' and data['name'] in ('mcp__auto_research__rehearse', 'mcp__auto_research__status', 'bash'):
                calls.add(item['seq'])
            if kind != 'tool/result' or not calls.intersection(item.get('sourceEventSeqs', [])):
                continue
            msg = data['message']
            if msg.get('isError'):
                continue
            for block in msg.get('content', []):
                if block.get('type') == 'text':
                    delivered |= includes(block.get('text'))
    return delivered


def dispatch(frontend, connection, request, listener, buffers):
    def quiet():
        queued, _, _ = select.select([listener, *buffers], [], [], 0)
        return (not any(buffers.values()) and listener not in queued and
                not any(peer.recv(1, socket.MSG_PEEK) for peer in queued))
    try:
        peer = peer_owner(frontend, connection)
    except (OSError, ValueError, KeyError, TypeError):
        return 'unverified'
    try:
        return check_frontier(frontend, peer, request, quiet)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        # Only a kernel-authenticated author can create this private operator diagnostic.
        known = {'Previous public score is not at the request boundary',
                 'Development is active or closed', 'Unexpected candidate order',
                 'Historical checkpoint needs an explicit operator generation',
                 'The candidate writer did not remain quiescent', 'Operator audit was truncated',
                 'Unverifiable native gateway audit', 'Incomplete HTTP receipt'}
        reason = str(error)
        root = frontend.s.config.root
        persist(root/'candidate-frontier-paused.json', dict(schema=1, status='requires_operator_review',
                at=time.time(), check=reason if reason in known else 'Candidate frontier verification failed'))
        return 'unverified'


def check_frontier(frontend, peer_identity, request, quiet):
    """Private control plane; called only inside the serial Unix frontend, outside MCP tools."""
    root = frontend.s.config.root.resolve()
    peer, wrapper = peer_identity
    cp.require(policy(root), 'Candidate protocol is disabled')
    params = request['params']
    sid, count = params['sid'], params['event_count']
    phase = params['phase']
    cp.require(set(params) == {'sid', 'event_count', 'phase'} and phase in ('before_wire', 'between_steps')
               and type(count) is int and count > 0
               and sid == cp.read(root/'dsh-home/rax-session.json')['session_id'], 'Native receipt mismatch')
    state = frontend.s.state
    if protected(state):
        return 'allow'
    prev = current(root)
    if prev is not None:
        cp.require(cp.read(prev/'start.json')['native_sid'] == sid, 'Generation SID mismatch')
        if threshold(root, prev):
            cut = LiveCut(root, peer, wrapper, frontend.s, sid, count, int(prev.parent.name), quiet, phase)
            try:
                with cut.freeze():
                    # Same semantics as Supervisor.close, with its native recording and charged
                    # interactive slot durably settled before handing ownership to the launcher.
                    if (state.get('active') or {}).get('mode') == 'interactive':
                        frontend.s.finish_interactive()
                    cp.require(not state.get('active') and not protected(state), 'An execution remains active')
            except AuthorBusy:
                return 'drain'
            return 'handoff'
    candidates = fair_campaign.public_status(state)['candidates']
    ordinal = len(candidates) + 1
    if candidates:
        last = candidates[-1]
        if (len(last['outcomes']) != len(fair_campaign.SEEDS) or 'infrastructure_error' in last['outcomes']
                or last['success_count'] == len(fair_campaign.SEEDS) or len(candidates) >= fair_campaign.MAX_CANDIDATES):
            return 'allow'
    if prev is not None and ordinal == int(prev.parent.name):
        return 'allow'
    archived = root/'candidate-checkpoints'/f'{ordinal:02d}'/'receipt.json'
    cp.require(not archived.exists(), 'Historical checkpoint needs an explicit operator generation')
    if ordinal == 1:
        cp.require(watermarks(root)['wire'] == 0, 'Cannot infer a first boundary after a prior model request')
    cut = LiveCut(root, peer, wrapper, frontend.s, sid, count, ordinal, quiet, phase)
    try:
        with cut.freeze():
            if candidates:
                journal, = (root/'dsh-home/sessions').glob(f'*/{sid}/session.v4.jsonl')
                cp.require(score_delivered(journal, candidates[-1]), 'Previous public score is not at the request boundary')
            path = cp.capture_live(root, sid=sid, event_count=count, ordinal=ordinal, stopped=cut)
            _begin(root, ordinal, 1, cp.file_hash(path/'receipt.json'), cp.read(path/'receipt.json'))
    except AuthorBusy:
        return 'drain'
    return 'allow'


class LiveCut:
    """Capability issued by the authenticated, single-threaded frontend while the writer is stopped."""
    def __init__(self, root, pid, wrapper, supervisor, sid, event_count, ordinal, quiet, phase):
        self.identity = (root, sid, event_count, ordinal)
        self.pid, self.wrapper, self.supervisor = pid, wrapper, supervisor
        self.ticks = agent_host.start_time(pid)
        self.quiet = quiet
        self._phase = phase
        self.held = False

    @property
    def phase(self):
        return self._phase

    def verify(self, root, sid, event_count, ordinal):
        parent = Path(f'/proc/{self.wrapper}/stat').read_text()
        launcher = int(parent[parent.rindex(')')+2:].split()[1])
        _, journal = cp.native_journal(root)
        cp.require(self.held and self.identity == (root, sid, event_count, ordinal)
                   and self.supervisor.config.root.resolve() == root
                   and os.fstat(self.supervisor._lock.fileno()).st_ino == (root/'owner.lock').stat().st_ino
                   and agent_host.recorded(root/'agent.pid') == self.wrapper
                   and agent_host.start_time(self.pid) == self.ticks
                   and self.pid in agent_host.descendants(self.wrapper)
                   and all(agent_host.stopped(p) for p in [self.wrapper, *agent_host.descendants(self.wrapper)])
                   and holds_writer(launcher, root/'launch.lock')
                   and holds_writer(os.getpid(), root/'owner.lock')
                   and holds_writer(self.pid, journal.parent/'session.lock'),
                   'The candidate writer did not remain quiescent')
        if not self.quiet():
            raise AuthorBusy('An author-side RPC is still pending')
        for child in agent_host.descendants(self.wrapper):
            if child != self.pid:
                stat = Path(f'/proc/{child}/stat').read_text()
                if stat[stat.rindex(')')+2] != 'Z':
                    try:
                        argv = bounded_argv(child, 3)
                    except ValueError:
                        argv = []
                    if argv[1:] != ['-I', str(agent_host.BRIDGE)]:
                        raise AuthorBusy('An author tool is still running')

    @contextmanager
    def freeze(self):
        root = self.identity[0]
        worker = cp.read(root/'dsh-home/boundary.json').get('docker_shell')
        from contextlib import nullcontext
        with (docker_shell.gate(worker) if worker else nullcontext()):
            if worker and docker_shell.workers(worker):
                raise AuthorBusy('An author shell worker is still active')
            with agent_host.frozen(root/'agent.pid'):
                self.held = True
                try:
                    self.verify(*self.identity)
                    yield
                finally:
                    self.held = False
