"""Shared recording archive checks and restoration for the LIBERO operator."""
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tarfile
import zipfile

from scripts import recording_images as images

EPISODE = re.compile(r'(?:interactive|rehearsal|formal|controller)-[0-9a-f]{32}')
FIXED = ('mcp.jsonl', 'native/workspace/runtime/frames')
PRIVATE_NAMES = {'.env', '.netrc', '.npmrc', 'agent-login.json', 'auth.json', 'credentials.json',
                 'credentials.yaml', '.credentials.yaml', 'id_rsa', 'id_ed25519'}
ARCHIVE = 'recordings.tar.gz'
MANIFEST = 'manifest.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(base, relative):
    """Reject redirected components, even dangling links, before walking below them."""
    rel = PurePosixPath(relative)
    require(bool(rel.parts) and not rel.is_absolute() and '..' not in rel.parts, f'Unsafe path {relative!r}')
    path = base
    for part in rel.parts:
        path = path / part
        require(not path.is_symlink(), f'Symlink refused: {path}')
    return path


def digest(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), f'Expected a regular file: {path}')
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def metadata(folder, filename, data):
    tmp = safe_path(folder, '.' + filename + '.tmp')
    if tmp.exists():
        require(tmp.is_file() and tmp.stat().st_nlink == 1, 'Unexpected metadata scratch file')
        tmp.unlink()
    with tmp.open('x') as stream:
        json.dump(data, stream, separators=(',', ':'), sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, safe_path(folder, filename))
    sync_dir(folder)


def read_json(base, rel):
    return json.loads(safe_path(base, rel).read_bytes())


def lock(stack, path):
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_CREAT, 0o600)
    file = stack.enter_context(os.fdopen(fd, 'r+b'))
    require(stat.S_ISREG(os.fstat(fd).st_mode) and os.fstat(fd).st_nlink == 1, f'Invalid lock: {path}')
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError(f'Active worker or supervisor owns {path}') from None


def allowed_root(name):
    parts = PurePosixPath(name).parts
    return name in FIXED or (len(parts) == 4 and parts[:2] == ('published', 'runs')
                             and EPISODE.fullmatch(parts[2]) and parts[3] in {'frames', 'calls'})


def validate_filename(name):
    # A misplaced credential must not enter cold storage, even inside a recording directory.
    label = name.lower()
    require(label not in PRIVATE_NAMES and not label.startswith('.env.')
            and not label.endswith(('.pem', '.key', '.p12', '.pfx')), f'Private file in recording tree: {name}')


def roots(session):
    candidates = list(FIXED)
    published = safe_path(session, 'published/runs')
    if published.exists():
        for episode in sorted(published.iterdir()):
            require(not episode.is_symlink() and episode.is_dir() and EPISODE.fullmatch(episode.name),
                    f'Unexpected published episode path: {episode.name}')
            candidates.extend(f'published/runs/{episode.name}/{name}' for name in ('frames', 'calls'))
    selected = []
    for name in candidates:
        path = safe_path(session, name)
        if path.exists():
            require(path.is_file() if name == 'mcp.jsonl' else path.is_dir(), f'Unexpected type: {name}')
            selected.append(name)
    return selected


def inventory(session, stamps=None):
    selected = roots(session)
    entries = {}

    def visit(path):
        validate_filename(path.name)
        st = path.lstat()
        name = path.relative_to(session).as_posix()
        mode = stat.S_IMODE(st.st_mode)
        if stat.S_ISDIR(st.st_mode):
            entries[name] = ['dir', mode, st.st_mtime_ns]
            for child in sorted(path.iterdir()):
                visit(child)
        else:
            # Trusted recorder produces regular files, never links to operator or credential files.
            require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, f'Linked or special recording refused: {name}')
            entries[name] = ['file', mode, st.st_mtime_ns, st.st_size, digest(path)]
            if stamps is not None:
                stamps[name] = (st.st_dev, st.st_ino, st.st_ctime_ns)

    for name in selected:
        visit(session/name)
    return selected, entries


def build(session, stage, info, *, deduplicate_images=False):
    selected, entries = inventory(session)
    require(entries, 'No allowlisted recordings in this session')
    if deduplicate_images:
        image = safe_path(stage, images.ARCHIVE)
        manifest = {'schema':2, 'format':images.FORMAT, 'identity':info, 'roots':selected, 'entries':entries,
                    'image_fields':{'count':0, 'base64_bytes':0}}
        images.write(image, manifest, lambda name: safe_path(session, name))
        return finalize(stage, image, manifest)
    image = safe_path(stage, ARCHIVE)
    first = {}
    with tarfile.open(image, 'w:gz', compresslevel=3) as tar:
        for name, row in entries.items():
            kind, mode, mtime_ns = row[:3]
            member = tarfile.TarInfo(name)
            member.mode, member.mtime = mode, mtime_ns // 10**9
            member.pax_headers['RAX.mtime_ns'] = str(mtime_ns)
            if kind == 'dir':
                member.type = tarfile.DIRTYPE
                tar.addfile(member)
            elif row[4] in first:
                member.type, member.linkname = tarfile.LNKTYPE, first[row[4]]
                tar.addfile(member)
            else:
                first[row[4]] = name
                member.size = row[3]
                with safe_path(session, name).open('rb') as source:
                    tar.addfile(member, source)
    return finalize(stage, image, {'schema':1, 'identity':info, 'roots':selected, 'entries':entries})


def finalize(stage, image, manifest):
    with image.open('rb') as stream:
        os.fsync(stream.fileno())
    manifest.update(archive_sha256=digest(image), archive_bytes=image.stat().st_size)
    verify(stage, manifest)
    metadata(stage, MANIFEST, manifest)
    return manifest


def check_scope(manifest):
    root_set = set(manifest['roots'])
    require(root_set and len(root_set) == len(manifest['roots']) and all(allowed_root(p) for p in root_set),
            'Archive root is outside permitted recording scope')
    entries = manifest['entries']
    for name, row in entries.items():
        path = PurePosixPath(name)
        validate_filename(path.name)
        require((name in root_set or any(str(parent) in root_set for parent in path.parents))
                and name == str(path) and not path.is_absolute() and '..' not in path.parts and
                (name in root_set or (str(path.parent) in entries and entries[str(path.parent)][0] == 'dir')),
                f'Invalid archive entry: {name}')
        require(row[0] in {'file','dir'} and list(row[:3]) == [row[0], int(row[1]), int(row[2])]
                and 0 <= row[1] <= 0o7777, f'Invalid recording attributes: {name}')
        require(len(row) == 3 if row[0] == 'dir' else
                len(row) == 5 and row[3] >= 0 and re.fullmatch('[0-9a-f]{64}', row[4]),
                f'Invalid recording digest or size: {name}')
    require(all(r in entries and entries[r][0] == ('file' if r == 'mcp.jsonl' else 'dir') for r in root_set),
            'Archive root type mismatch')


def archive_name(manifest):
    require(type(manifest['schema']) is int and manifest['schema'] in (1, 2), 'Unsupported recording archive schema')
    return images.ARCHIVE if manifest['schema'] == 2 else ARCHIVE


def verify(store, manifest, restore=None):
    image = safe_path(store, archive_name(manifest))
    check_scope(manifest)
    require(image.stat().st_size == manifest['archive_bytes'] and digest(image) == manifest['archive_sha256'],
            'Archive byte digest mismatch')
    if manifest['schema'] == 2:
        return images.verify(image, manifest, restore)
    entries = manifest['entries']
    seen = set()
    with tarfile.open(image, 'r|gz') as tar:
        for item in tar:
            name = item.name
            require(name in entries and name not in seen, f'Unexpected or duplicate archive entry: {name}')
            row = entries[name]
            require(item.mode == row[1] and item.pax_headers.get('RAX.mtime_ns') == str(row[2]),
                    f'Archive metadata mismatch: {name}')
            if row[0] == 'dir':
                require(item.isdir(), f'Archive directory mismatch: {name}')
                if restore:
                    restore(name, row, None, None)
            elif item.islnk():
                target = item.linkname
                require(target in seen and entries[target][0] == 'file' and entries[target][3:] == row[3:],
                        f'Invalid archive content reference: {name}')
                if restore:
                    restore(name, row, None, target)
            else:
                require(item.isreg() and item.size == row[3], f'Archive file type or size mismatch: {name}')
                with tar.extractfile(item) as file:
                    if restore:
                        restore(name, row, file, None)
                    else:
                        require(hashlib.file_digest(file, 'sha256').hexdigest() == row[4], f'Archive file mismatch: {name}')
            seen.add(name)
    require(seen == entries.keys(), 'Archive does not contain the complete inventory')


def compare_live(session, manifest, partial, *, restoring=False, stamps=None):
    _, live = inventory(session, stamps)
    expected = manifest['entries']
    require(live.keys() <= expected.keys() if partial else live.keys() == expected.keys(),
            'Recording inventory changed since archival')
    for name, row in live.items():
        agree = row[:2] == expected[name][:2] if partial and row[0] == 'dir' else row == expected[name]
        if restoring and row[0] == expected[name][0] == 'dir':
            agree |= row[1] == (expected[name][1] | 0o700)
        require(agree, f'Live recording changed since archival: {name}')
    return live


def reclaim(session, store, manifest):
    journal = safe_path(store, 'transaction.json')
    phase = read_json(store, journal.name)['phase'] if journal.exists() else ''
    stamps = {}
    live = compare_live(session, manifest, partial=phase in {'reclaiming','reclaimed'}, stamps=stamps)
    metadata(store, journal.name, {'phase': 'reclaiming'})
    parents = set()
    for name in sorted(live, key=lambda p: (-len(PurePosixPath(p).parts), p)):
        path = safe_path(session, name)
        if live[name][0] == 'dir':
            path.rmdir()  # Never remove unexpected children.
        else:
            st = path.lstat()
            require((st.st_dev, st.st_ino, st.st_ctime_ns) == stamps[name], f'Recording changed during reclaim: {name}')
            path.unlink()
        parents.add(path.parent)
    for parent in parents:
        if parent.is_dir():
            sync_dir(parent)
    metadata(store, journal.name, {'phase': 'reclaimed'})


def restore_all(session, store, manifest):
    journal = safe_path(store, 'transaction.json')
    resuming = journal.exists() and read_json(store, journal.name)['phase'] == 'restoring'
    live = compare_live(session, manifest, partial=True, restoring=resuming)
    # Outside the recorded trees; on the session filesystem for atomic file publication.
    scratch = safe_path(session, '.recordings-restore.tmp')
    if scratch.exists():
        require(resuming, 'Unexpected pre-existing restore scratch file outside the recording inventory')
        require(scratch.is_file() and scratch.stat().st_nlink == 1, 'Invalid interrupted restore scratch file')
        scratch.unlink()
    metadata(store, 'transaction.json', {'phase': 'restoring'})

    def restore(name, row, file, target):
        dest = safe_path(session, name)
        if row[0] == 'dir':
            if not dest.exists():
                dest.mkdir(mode=row[1] | 0o700)
            os.chmod(dest, row[1] | 0o700)
            return
        if name in live:
            return
        source = file if target is None else safe_path(session, target).open('rb')
        try:
            with scratch.open('xb') as output:
                os.fchmod(output.fileno(), 0o600)
                shutil.copyfileobj(source, output, 1024*1024)
                output.flush()
                os.fchmod(output.fileno(), row[1])
                os.utime(output.fileno(), ns=(row[2], row[2]))
                os.fsync(output.fileno())
        finally:
            if target is not None:
                source.close()
        require(digest(scratch) == row[4], f'Restored content mismatch: {name}')
        os.replace(scratch, dest)
        sync_dir(dest.parent)

    # The earlier verification already checked every archived byte, including existing restored files.
    verify(store, manifest, restore)
    entries = manifest['entries']
    for name in sorted(entries, key=lambda p: -len(PurePosixPath(p).parts)):
        row = entries[name]
        if row[0] == 'dir':
            path = safe_path(session, name)
            os.chmod(path, row[1])
            os.utime(path, ns=(row[2], row[2]))
            sync_dir(path)
            sync_dir(path.parent)
    scratch.unlink(missing_ok=True)
    compare_live(session, manifest, partial=False)
    metadata(store, 'transaction.json', {'phase': 'restored'})
