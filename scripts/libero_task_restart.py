"""Atomically seal one stopped LIBERO condition attempt and keep its original run immutable.

The old live directory becomes an archived_hold receipt. A seal never opens a new
attempt, changes a provider decision or launches an author. Linux RENAME_EXCHANGE
keeps the live name continuously occupied, including across a process crash.
"""
from contextlib import ExitStack, contextmanager
import ctypes
import fcntl
import os
from pathlib import Path
import re
import stat

from services.controller import candidate_checkpoint as cp
from services.controller import candidate_restore
from services.controller.storage import persist
from services.libero_pro.campaign_memory import canonical, digest

IDENT = re.compile(r'libero_(?:goal|spatial|object|10)_[0-9]_(?:object|swap|task)')
SID = re.compile(r'\d{8}T\d{6}Z_[a-f0-9]{10}')
SHA = re.compile(r'[a-f0-9]{64}')
require = cp.require


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def locations(study, condition, old_session):
    study, session = Path(study), Path(old_session)
    ident = condition['id']
    require(study == study.resolve() and study.is_dir() and isinstance(ident, str) and IDENT.fullmatch(ident)
            and session == session.resolve() and SID.fullmatch(session.name)
            and session.parent == (study.parent/'auto-research').resolve()
            and session.is_dir(), 'Invalid task, study or session identity')
    folder = study/'conditions'/ident
    parent = study/'excluded-attempts'/'task-restarts'/ident
    require(folder.parent == folder.parent.resolve() and parent == parent.resolve(), 'Indirect study directory')
    rows = cp.read(study/'manifest.json')['conditions']
    require([item for item in rows if item.get('id') == ident] == [condition], 'Condition differs from the manifest')
    return study, session, folder, parent, parent/session.name


def private_file(path):
    require(path.is_file() and path.resolve() == path and path.stat().st_uid == os.geteuid()
            and not path.stat().st_mode & 0o022, 'Unsafe archive receipt')
    return cp.read(path)


def exchange(source, destination):
    """Exchange a directory and its receipt in one filesystem transaction (Linux)."""
    libc = ctypes.CDLL(None, use_errno=True)
    swap = getattr(libc, 'renameat2', None)
    require(swap is not None, 'Atomic RENAME_EXCHANGE is unavailable')
    swap.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    swap.restype = ctypes.c_int
    if swap(-100, os.fsencode(source), -100, os.fsencode(destination), 2) != 0:
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number))


@contextmanager
def operation_lock(parent):
    fd = os.open(parent/'.seal.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'rb') as file:
        require(stat.S_ISREG(os.fstat(file.fileno()).st_mode), 'Invalid seal lock')
        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another archive operation is active') from exc
        yield


def verify_rounds(session, folder, threshold_row, native_sid):
    from harness.deepseek_cli.candidate_frontier import current
    from scripts.libero_candidate_recovery import round_limit_receipt

    directory = current(session)
    require(directory is not None, 'Missing current candidate generation')
    evidence = round_limit_receipt(session, folder, directory)
    require(isinstance(evidence, dict) and evidence.get('status') == 'candidate_round_limit_reached'
            and evidence.get('native_sid') == native_sid and evidence.get('session') == str(session)
            and evidence.get('max_rounds') == 15 and evidence.get('total_failed_rounds', 0) >= 15
            and len(evidence.get('rounds', [])) >= 15 and threshold_row.get('status') == evidence['status']
            and all(threshold_row.get(key) == value for key, value in evidence.items()),
            'Failed-round evidence changed or belongs to another attempt')
    # The aggregate covers all completed windows. The current generation can still
    # be open and have no threshold file of its own.
    require(SHA.fullmatch(evidence['evidence_sha256']), 'Invalid aggregate rounds fingerprint')
    return evidence


def tree_digest(path):
    return digest(canonical(cp.inventory(path)))


def source_fingerprints(session):
    """Pin the small authority files for every original window without duplicating native video."""
    paths = [session/name for name in ('configuration.json','operator-input.json','state.json',
             'dsh-home/rax-session.json','dsh-home/request-audit.jsonl',
             'dsh-home/rax-gateway-http.jsonl','campaign-library-input.json') if (session/name).exists()]
    for pattern in ('candidate-generations/*/*/start.json','candidate-generations/*/*/threshold.json',
                    'candidate-checkpoints/*/receipt.json'):
        paths.extend(session.glob(pattern))
    require(all(path.is_file() and path.resolve() == path for path in paths), 'Indirect original authority')
    return {str(path.relative_to(session)): cp.file_hash(path) for path in sorted(paths)}


def baseline(study, folder, session, native_sid, journal, evidence, archive):
    bound, entry = candidate_restore.bound_root(folder)
    require(session == bound, 'Current task binding changed')
    state = cp.read(session/'state.json')
    formal = candidate_restore.preserve_path(session, 'formal.json')
    require(not any(state.get(key) for key in (
        'active', 'submission', 'formal_reserved', 'formal_batch', 'exploration_checkpoint'))
        and not any(row.get('mode') == 'formal' for row in state['results'])
        and not any((folder/name).exists() for name in ('result.json', 'candidate-restore-pending.json'))
        and not (session/'exploration-complete.json').exists()
        and (not formal.exists() or cp.read(formal) == {'status':'exploration_incomplete'}),
        'A live, submitted, formal, verified, or transitioning task cannot be sealed')
    info = folder.stat()
    return dict(schema=2, status='archived_hold', study=str(study), condition=folder.name, old_sid=session.name,
                old_session=str(session), native_sid=native_sid, archive=str(archive),
                manifest_sha256=cp.file_hash(study/'manifest.json'), config_sha256=entry['config_sha256'],
                source_sha256=source_fingerprints(session),
                session_pointer_sha256=cp.file_hash(folder/'session.json'),
                tree_sha256=tree_digest(folder), directory_identity=[info.st_dev, info.st_ino],
                state_sha256=cp.file_hash(session/'state.json'), journal=str(journal.relative_to(session)),
                journal_sha256=cp.file_hash(journal), evidence_sha256=evidence['evidence_sha256'],
                failed_rounds=evidence['total_failed_rounds'], limit_receipt=evidence,
                round_receipt_sha256=digest(canonical(evidence)))


def receipt_path(archive):
    return archive.with_name(archive.name+'.receipt.json')


def verify_archived_attempt(study, condition, old_session, threshold_row):
    """Read-only verification, including after an independently authorized later attempt."""
    study, session, folder, _, archive = locations(study, condition, old_session)
    record = private_file(receipt_path(archive))
    require(archive.resolve() == archive and archive.is_dir(), 'Old condition has not finished archiving')
    require(record['schema'] in (1, 2) and record['status'] == 'archived_hold'
            and record['old_session'] == str(session) and record['old_sid'] == session.name
            and record['study'] == str(study) and record['condition'] == condition['id']
            and record['archive'] == str(archive) and record['evidence_sha256'] == threshold_row['evidence_sha256']
            and record['native_sid'] == threshold_row['native_sid'] and record['old_session'] == threshold_row['session']
            and record['failed_rounds'] == threshold_row['total_failed_rounds']
            and digest(canonical(record['limit_receipt'])) == record['round_receipt_sha256']
            and all(threshold_row.get(k) == v for k,v in record['limit_receipt'].items()),
            'Archive receipt does not match this task and threshold')
    pin = cp.read(archive/'session.json')
    sid, journal = cp.native_journal(session)
    require(cp.file_hash(study/'manifest.json') == record['manifest_sha256']
            and archive.stat().st_dev == record['directory_identity'][0]
            and archive.stat().st_ino == record['directory_identity'][1]
            and tree_digest(archive) == record['tree_sha256']
            and (record['schema'] == 1 or source_fingerprints(session) == record['source_sha256'])
            and cp.file_hash(archive/'session.json') == record['session_pointer_sha256']
            and pin['session'] == str(session) and pin['id'] == condition['id']
            and pin['config_sha256'] == record['config_sha256'] == cp.file_hash(session/'operator-input.json')
            and cp.file_hash(session/'state.json') == record['state_sha256']
            and sid == record['native_sid'] and journal == session/record['journal']
            and cp.file_hash(journal) == record['journal_sha256'], 'Archived condition or original authority changed')
    if folder.is_file():
        require(private_file(folder) == record and not folder.stat().st_mode & 0o222,
                'Original-location hold differs from the archived receipt')
    elif folder.is_dir():
        require(folder == folder.resolve() and cp.read(folder/'session.json')['session'] != str(session),
                'Old attempt unexpectedly reappeared at the live binding')
    else:
        raise ValueError('Old hold or a distinct later binding is missing')
    return record


def archive_failed_attempt(study, condition, old_session, threshold_row):
    """Retain the old condition tree, raw simulator and DSH evidence; never allocate a new session."""
    study, session, folder, parent, archive = locations(study, condition, old_session)
    require(SHA.fullmatch(threshold_row.get('evidence_sha256', '')), 'Missing threshold fingerprint')
    for path in (parent.parent.parent, parent.parent, parent):
        require(path == path.resolve(), 'Indirect archive parent')
        if not path.exists():
            path.mkdir(mode=0o700, exist_ok=True)
            sync_dir(path.parent)
        require(path.is_dir() and path.stat().st_uid == os.geteuid() and not path.stat().st_mode & 0o022,
                'Untrusted archive parent')
    with operation_lock(parent):
        if archive.is_dir():
            sync_dir(parent)
            sync_dir(folder.parent)
            return verify_archived_attempt(study, condition, session, threshold_row)
        require(folder.is_dir() and folder == folder.resolve() and folder.stat().st_dev == parent.stat().st_dev,
                'Missing task directory or a cross-filesystem archive')
        with ExitStack() as locks:
            if (folder/'recordings.lock').exists():
                locks.enter_context(cp.exclusive(folder/'recordings.lock'))
            locks.enter_context(cp.exclusive(folder/'worker.lock'))
            sid, journal = locks.enter_context(cp.boundary(session))
            evidence = verify_rounds(session, folder, threshold_row, sid)
            record = baseline(study, folder, session, sid, journal, evidence, archive)
            sidecar = receipt_path(archive)
            if sidecar.exists():
                require(private_file(sidecar) == record, 'Prepared archive identity changed')
            else:
                persist(sidecar, record)
            if archive.exists():
                require(private_file(archive) == record, 'Archive destination occupied')
            else:
                persist(archive, record)
            os.chmod(archive, 0o400)
            with archive.open('rb') as stream:
                os.fsync(stream.fileno())
            sync_dir(parent)
            exchange(folder, archive)
            sync_dir(folder.parent)
            sync_dir(parent)
            return verify_archived_attempt(study, condition, session, threshold_row)
