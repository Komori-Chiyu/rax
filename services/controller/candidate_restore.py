"""Stopped-session candidate restoration. All evidence stays private and no process is launched.

The scheduler must check candidate-restore-pending.json before launching an author. A plan
can be resumed only under its original condition, checkpoint digest and recovery_id.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import zlib

from services.controller import candidate_checkpoint as cp
from services.controller.storage import persist

require = cp.require
read = cp.read
hash_file = cp.file_hash
PENDING = 'candidate-restore-pending.json'
STORE = 'candidate-restore-generations'
AUDIT = ('mcp.jsonl', 'provider-errors.jsonl', 'agent-lifecycle.json', 'agent.log', 'frontend.log',
         'dsh-home/rax-error.json', 'dsh-home/usage.jsonl', 'dsh-home/request-audit.jsonl',
         'dsh-home/rax-gateway-http.jsonl', 'dsh-home/rax-headers-dispatch.jsonl', 'dsh-home/rax-headers-outcomes.jsonl',
         'dsh-home/rax-fair-idle-launches.jsonl', 'dsh-home/rax-fair-headers-launches.jsonl')
LEVELS = {'native/results': 1, 'published/runs': 1, 'native/workspace/runtime/frames': 2}


def syncdir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def syncfile(path):
    with path.open('rb') as stream:
        os.fsync(stream.fileno())


def durable_json(path, value):
    persist(path, value)
    syncfile(path)
    syncdir(path.parent)


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    shutil.copy2(source, target)
    syncfile(target)


def inventory(path):
    if path.is_file() and not path.is_symlink():
        return {'file_sha256': hash_file(path), 'bytes': path.stat().st_size}
    require(path.is_dir() and not path.is_symlink(), 'Invalid generation artifact')
    return {'tree_sha256': cp.digest(cp.canonical(cp.inventory(path)))}


def roots(root):
    return {key: set(value) for key, value in cp.episode_roots(root).items()}


def preserve_path(root, name):
    p = root / name
    require(p.resolve() == p and p.parent != root.parent and not Path(name).is_absolute()
            and '..' not in Path(name).parts, 'Indirect generation storage path')
    return p


def old_roots(root, checkpoint, base, live):
    current = roots(root)
    if 'episode_roots' in checkpoint:
        kept = {key: set(value) for key, value in checkpoint['episode_roots'].items()}
        require(set(kept) == set(LEVELS), 'Checkpoint episode catalog differs')
    else:
        # Legacy operator-paused receipts did not list episode directories. Derive their
        # attribution only when every hot directory has one verifiable state record.
        old_ids = {r['episode_id'] for r in base['results'] if r.get('episode_id')}
        new_ids = {r['episode_id'] for r in live['results'][len(base['results']):] if r.get('episode_id')}
        require(not old_ids.intersection(new_ids), 'Native episode identity reused')
        kept = {key: set() for key in LEVELS}
        native_ids = {}
        for name in current['native/results']:
            reset = read(preserve_path(root, 'native/results/'+name+'/sim/reset.json'))
            eid = reset.get('episode_id')
            require(eid in old_ids | new_ids and eid not in native_ids, 'Unattributed native episode')
            native_ids[eid] = name
            if eid in old_ids:
                kept['native/results'].add(name)
        require(set(native_ids) == old_ids | new_ids, 'Native result for a closed episode missing')
        pub = {}
        for row in live['results']:
            path = (row.get('artifacts') or {}).get('directory')
            run = row.get('run_id')
            if path:
                m = re.fullmatch(r'runtime/autonomous_controller/runs/((?:interactive|controller)-[a-f0-9]{32})', path)
                require(m and (not run or m[1] == run), 'Unknown published episode recording')
                run = m[1]
            if run:
                require(run not in pub, 'Duplicate published episode')
                pub[run] = row.get('episode_id')
        require(set(pub) == current['published/runs'], 'Unattributed published recording')
        kept['published/runs'] = {run for run, eid in pub.items() if eid in old_ids}
        for key in current['native/workspace/runtime/frames']:
            run = Path(key).name
            require(run in current['native/results'], 'Unattributed native frames')
            if run in kept['native/results']:
                kept['native/workspace/runtime/frames'].add(key)
    for key in LEVELS:
        require(kept[key] <= current[key], 'Previous episode evidence missing')
    return sorted(f'{key}/{item}' for key in LEVELS for item in current[key] - kept[key]), {k: sorted(v) for k,v in kept.items()}


def audit_snapshot(root, store, folder):
    objs = cp.private_dir(store/'audit-objects')
    captured = {}
    logs = {name: preserve_path(root, name) for name in AUDIT}
    for path in folder.glob('launch-*.log'):
        require(re.fullmatch(r'launch-[0-9]+\.log', path.name), 'Unknown condition launch log')
        logs['condition/'+path.name] = preserve_path(folder, path.name)
    for name, path in logs.items():
        if not path.exists():
            continue
        require(path.is_file(), 'Invalid audit file')
        chunks = []
        with path.open('rb') as stream:
            while block := stream.read(4 * 1024**2):
                sha = hashlib.sha256(block).hexdigest()
                obj = objs/sha
                if not obj.exists():
                    encoded = zlib.compress(block, 3)
                    require(shutil.disk_usage(store).free > len(encoded) + 2**20, 'Insufficient storage for private audit')
                    with tempfile.NamedTemporaryFile(dir=objs, delete=False) as tmp:
                        tmp.write(encoded)
                        tmp.flush()
                        os.fsync(tmp.fileno())
                    os.replace(tmp.name, obj)
                require(hashlib.sha256(zlib.decompress(obj.read_bytes())).hexdigest() == sha, 'Audit object differs')
                chunks.append(sha)
        captured[name] = {'bytes': path.stat().st_size, 'chunks': chunks}
    syncdir(objs)
    return captured


def verify_audit(store, captured):
    for value in captured.values():
        n = 0
        for digest in value['chunks']:
            require(re.fullmatch(r'[a-f0-9]{64}', digest), 'Invalid audit digest')
            block = zlib.decompress(preserve_path(store/'audit-objects', digest).read_bytes())
            require(hashlib.sha256(block).hexdigest() == digest, 'Archived audit object differs')
            n += len(block)
        require(n == value['bytes'], 'Archived audit length differs')


def validate_identity(folder, ordinal, digest, recovery_id):
    require(folder == folder.resolve() and folder.parent.name == 'conditions' and
            type(ordinal) is int and 1 <= ordinal <= 3 and re.fullmatch(r'[a-f0-9]{64}',digest) and
            re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',recovery_id), 'Invalid recovery identity')


def bound_root(folder):
    entry = read(preserve_path(folder,'session.json'))
    root = Path(entry['session'])
    config = root/'operator-input.json'
    require(root == root.resolve() and root.parent == (folder.parents[2]/'auto-research').resolve()
            and re.fullmatch(r'\d{8}T\d{6}Z_[a-f0-9]{10}',root.name) and entry['id'] == folder.name
            and entry.get('config') == str(config) and config == config.resolve()
            and entry['config_sha256'] == hash_file(config), 'Condition or session binding changed')
    return root, entry


@contextmanager
def locked(folder, ordinal, digest, recovery_id):
    folder = Path(folder)
    validate_identity(folder,ordinal,digest,recovery_id)
    with ExitStack() as lock:
        lock.enter_context(cp.exclusive(folder/'worker.lock'))
        root, entry = bound_root(folder)
        sid, journal = lock.enter_context(cp.boundary(root))
        formal = preserve_path(root, 'formal.json')
        require(not (folder/'result.json').exists() and not (root/'exploration-complete.json').exists() and
                (not formal.exists() or read(formal) == {'status':'exploration_incomplete'}),
                'Already submitted or formally evaluated')
        source, checkpoint, identity = cp.verified(root, ordinal, sid, journal, digest)
        require(identity['condition'] == folder.name, 'Wrong checkpoint condition')
        expected = dict(schema=1, recovery_id=recovery_id, condition=folder.name, root=str(root), native_sid=sid,
                        ordinal=ordinal, checkpoint_sha256=digest, config_sha256=entry['config_sha256'])
        yield root, source, checkpoint, journal, expected


def stage_plan(folder, root, source, checkpoint, journal, identity, stage, store):
    from harness.deepseek_cli import candidate_frontier

    window = candidate_frontier.verified_window(root, identity)
    mark = None
    if 'gateway_http_watermark' not in checkpoint:
        first = preserve_path(root, f"candidate-generations/{identity['ordinal']:02d}/0001/start.json")
        if first.exists():
            generation = read(first)
            require(generation['schema'] == 1 and generation['ordinal'] == identity['ordinal'] and
                    generation['generation'] == 1 and generation['native_sid'] == identity['native_sid'] and
                    generation['checkpoint_sha256'] == identity['checkpoint_sha256'],
                    'Invalid first-generation audit binding')
            mark = {'bytes': generation['watermarks']['http'], 'sha256': generation['watermark_sha256']['http']}
    cp.check_recovery_suffix(root, identity['native_sid'], journal, checkpoint, audit_watermark=mark,
                             generation_window=window)
    base = read(source/'operator-state.json')
    live = read(root/'state.json')
    discarded_bundle = cp.abandoned_bundle(base, live)
    discarded, kept = old_roots(root, checkpoint, base, live)
    original_containers = {r.get('container') for r in base['results']}
    for row in live['results'][len(base['results']):]:
        if row['mode'] == 'rehearsal':
            container = row.get('container')
            require(isinstance(container, str) and re.fullmatch(r'rax-controller-[a-f0-9]{32}', container)
                    and container not in original_containers and container not in discarded
                    and row.get('run_id') == container.removeprefix('rax-')
                    and preserve_path(root,container).is_dir(),
                    'Detached or missing private controller output')
            discarded.append(container)
        require(not any(row.get(field) for field in ('start_failure','simulator_exited','infrastructure_errors',
                    'evaluation_error','evaluation_failure','session_stopped','recording_errors','output_error')),
                'Interrupted native trial requires operator review')
    for name in discarded:
        if name.startswith('native/results/'):
            sim = preserve_path(root, name+'/sim')
            for record in ('operator_state.json','evaluation_outcome.json'):
                path = preserve_path(sim,record)
                if path.exists():
                    item = read(path)
                    require(item.get('episode_mode') != 'formal' and item.get('valid_for_score') is not False
                            and not item.get('invalid_reason'), 'Formal or invalid native evidence requires review')
    # The native client can derive this per-session projection entirely from the journal.
    # Retain its abandoned-generation bytes, then let the next native launch rebuild it.
    projection = f"dsh-home/storages/session_projcache/sessions/{identity['native_sid']}.json"
    if preserve_path(root, projection).exists():
        discarded.append(projection)
    if discarded_bundle is not None:
        discarded.append('bundles/'+discarded_bundle)
    _, attached, _, _ = cp.journal_info(root, identity['native_sid'], journal)
    for path, (digest, size) in attached.items():
        actual = preserve_path(root,str(path))
        require(actual.is_file() and actual.stat().st_size == size and hash_file(actual) == digest,
                'Original native attachment differs')
        if str(path) not in checkpoint['files']:
            discarded.append(str(path))
    require(shutil.disk_usage(store).free > sum(v.get('size',0) for k,v in checkpoint['files'].items()
                if k.startswith('agent-workspace/')) + 3*journal.stat().st_size + 8*2**20,
            'Insufficient space to prepare a verified recovery')
    cp.safe_workspace(root)
    saved = stage/'before'
    saved.mkdir(mode=0o700)
    copy(root/'state.json', saved/'state.json')
    copy(journal, saved/'session.v4.jsonl')
    replacement = stage/'replacement'
    replacement.mkdir(mode=0o700)
    shutil.copytree(source/'agent-workspace', replacement/'workspace', symlinks=True)
    require(inventory(replacement/'workspace') == {'tree_sha256':checkpoint['workspace_sha256']},
            'Staged workspace differs from checkpoint')
    for path in (replacement/'workspace').rglob('*'):
        if path.is_file() and not path.is_symlink():
            syncfile(path)
    moves = {name:inventory(preserve_path(root,name)) for name in ['agent-workspace', *sorted(discarded)]}
    require(all(preserve_path(root,name).stat().st_dev == store.stat().st_dev for name in moves),
            'Generation recording spans filesystems')
    required = ['configuration.json','operator-input.json','campaign-library-input.json','dsh-home/rax-session.json']
    optional = ['dsh-home/boundary.json', 'dsh-home/profiles/headless/package.json',
                'dsh-home/profiles/headless/cordis.yml','dsh-home/profiles/headless/cordis.patch.yml']
    protected = {name: hash_file(preserve_path(root, name)) for name in required + optional if (root/name).is_file()}
    plan = dict(identity=identity, kept=kept, moves=moves, discarded_bundle=discarded_bundle, before_state=hash_file(saved/'state.json'),
                before_journal=hash_file(saved/'session.v4.jsonl'), after_state=hash_file(source/'operator-state.json'),
                after_journal=hash_file(source/checkpoint['journal']), after_workspace=checkpoint['workspace_sha256'],
                protected=protected, discarded_rows=len(live['results'])-len(base['results']),
                used_before=live['fair_campaign']['interactive_started'], used_after=base['fair_campaign']['interactive_started'],
                audits=audit_snapshot(root,store,folder), journal=checkpoint['journal'])
    if window is not None:
        plan['gateway_window'] = window
    for subdir, _, _ in os.walk(replacement/'workspace', topdown=False):
        syncdir(subdir)
    for subdir in (saved, replacement, stage):
        syncdir(subdir)
    durable_json(stage/'plan.json', plan)


def move_once(source, archive, expected):
    if archive.exists():
        require(inventory(archive) == expected, 'Archived generation file differs')
        return
    require(inventory(source) == expected, 'Generation source changed since preparation')
    archive.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.rename(source, archive)
    syncdir(source.parent)
    for parent in archive.parents:
        syncdir(parent)
        if parent.name == 'before':
            break


def replace_from_copy(source, target, before, after):
    now = hash_file(target)
    if now == after:
        return
    require(now == before, 'Authoritative file changed during recovery')
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.restore-', delete=False) as tmp:
        tmpname = Path(tmp.name)
    try:
        copy(source, tmpname)
        require(hash_file(tmpname) == after, 'Restored file digest differs')
        os.replace(tmpname, target)
        syncdir(target.parent)
    finally:
        tmpname.unlink(missing_ok=True)


def verify_files(root, transaction, plan, *, current):
    for rel, value in plan['moves'].items():
        require(inventory(preserve_path(transaction/'before'/'paths',rel)) == value, 'Generation archive differs')
    require(hash_file(transaction/'before/state.json') == plan['before_state'] and
            hash_file(transaction/'before/session.v4.jsonl') == plan['before_journal'], 'Archived authority differs')
    verify_audit(transaction.parent, plan['audits'])
    if current:
        require(all(not (root/name).exists() for name in plan['moves'] if name != 'agent-workspace'),
                'A discarded generation path unexpectedly reappeared')
        require(hash_file(root/'state.json') == plan['after_state'] and hash_file(root/plan['journal']) == plan['after_journal']
                and inventory(root/'agent-workspace') == {'tree_sha256':plan['after_workspace']},
                'Restored authority differs')
        require(roots(root) == {k:set(v) for k,v in plan['kept'].items()}, 'Old episodes remain in the live result index')
        require(all(hash_file(root/k) == v for k,v in plan['protected'].items()), 'Bound input changed')


def restore_candidate(folder, ordinal, *, checkpoint_sha256, recovery_id):
    """Install a signed checkpoint at its original paths after retaining this stopped generation."""
    folder = Path(folder)
    with locked(folder,ordinal,checkpoint_sha256,recovery_id) as (root, source, checkpoint, journal, identity):
        store = cp.private_dir(folder/STORE)
        transaction = preserve_path(store,recovery_id)
        gate = folder/PENDING
        require(not gate.exists() or read(gate).get('identity') == identity, 'Other candidate recovery in progress')
        if not transaction.exists():
            with tempfile.TemporaryDirectory(dir=store) as temp:
                stage = Path(temp)/'transaction'
                stage.mkdir(mode=0o700)
                stage_plan(folder,root,source,checkpoint,journal,identity,stage,store)
                os.rename(stage, transaction)
                syncdir(store)
        plan = read(preserve_path(transaction,'plan.json'))
        require(plan['identity'] == identity, 'Recovery identity differs from the existing generation')
        seal = dict(identity=identity, plan_sha256=hash_file(transaction/'plan.json'))
        require(not gate.exists() or read(gate) == seal, 'Prepared recovery plan changed')
        done = transaction/'restored.json'
        if done.exists():
            receipt = read(done)
            require(receipt['plan_sha256'] == hash_file(transaction/'plan.json') and receipt['identity'] == identity,
                    'Invalid existing recovery receipt')
            if gate.exists():
                verify_files(root, transaction, plan, current=True)
                gate.unlink()
                syncdir(folder)
            return receipt
        # Every operation following this durable marker is individually replayable.
        if not gate.exists():
            durable_json(gate,seal)
        require(hash_file(root/'state.json') in (plan['before_state'],plan['after_state']) and
                hash_file(journal) in (plan['before_journal'],plan['after_journal']), 'Late activity after recovery preparation')
        bundle_path = 'bundles/'+plan['discarded_bundle'] if plan['discarded_bundle'] else None
        for name, expected in plan['moves'].items():
            if name == bundle_path:
                continue
            move_once(preserve_path(root,name), preserve_path(transaction/'before'/'paths',name), expected)
        live_workspace = root/'agent-workspace'
        if not live_workspace.exists():
            os.rename(transaction/'replacement/workspace',live_workspace)
            syncdir(root)
        replace_from_copy(source/plan['journal'],journal,plan['before_journal'],plan['after_journal'])
        replace_from_copy(source/'operator-state.json',root/'state.json',plan['before_state'],plan['after_state'])
        if bundle_path:
            # Once state points at the checkpoint, cp.verified can resume even if the
            # old, now unregistered bundle has already been moved into the archive.
            move_once(preserve_path(root,bundle_path), preserve_path(transaction/'before'/'paths',bundle_path),
                      plan['moves'][bundle_path])
        verify_files(root, transaction, plan, current=True)
        receipt = dict(identity=identity,status='restored',plan_sha256=hash_file(transaction/'plan.json'),
                       archive=str(transaction/'before'), discarded_rows=plan['discarded_rows'], discarded_bundle=plan['discarded_bundle'],
                       used_after=plan['used_after'],used_before=plan['used_before'])
        durable_json(done,receipt)
        gate.unlink()
        syncdir(folder)
        return receipt


def verify_restoration(folder, ordinal, *, checkpoint_sha256, recovery_id, current=True):
    """Verify a stopped live install or, with current=False, a sealed archive after later trials."""
    folder = Path(folder)
    validate_identity(folder,ordinal,checkpoint_sha256,recovery_id)
    with ExitStack() as stack:
        if current:
            root, _, _, _, identity = stack.enter_context(locked(folder,ordinal,checkpoint_sha256,recovery_id))
        else:
            # This branch reads immutable evidence only and is independent of later formal work.
            root, entry = bound_root(folder)
            cp_dir = preserve_path(root, f'candidate-checkpoints/{ordinal:02d}')
            require(hash_file(cp_dir/'receipt.json') == checkpoint_sha256, 'Checkpoint receipt digest changed')
            checkpoint = read(cp_dir/'receipt.json')
            cp.validate_copy(cp_dir, checkpoint)
            require(checkpoint['identity']['run_root'] == str(root) and checkpoint['identity']['condition'] == folder.name
                    and checkpoint['identity']['next_ordinal'] == ordinal, 'Invalid archived checkpoint identity')
            identity = dict(schema=1, recovery_id=recovery_id, condition=folder.name, root=str(root),
                            native_sid=checkpoint['native_sid'], ordinal=ordinal, checkpoint_sha256=checkpoint_sha256,
                            config_sha256=entry['config_sha256'])
        dest = preserve_path(folder/STORE,recovery_id)
        receipt = read(dest/'restored.json')
        plan = read(dest/'plan.json')
        require(receipt['identity'] == identity == plan['identity'] and receipt['status'] == 'restored'
                and receipt['plan_sha256'] == hash_file(dest/'plan.json'), 'Candidate restoration receipt differs')
        verify_files(root, dest, plan, current=current)
        return receipt
