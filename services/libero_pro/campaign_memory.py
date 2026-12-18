"""Batch-synchronous development notes for the paired LIBERO comparison.

The operator freezes one library per batch. Only the author's explicitly nominated
note from the pre-formal checkpoint is eligible to enter the next batch.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

from services.controller.storage import directory_fd, persist

INPUT = 'campaign-library-input.json'
NOTE = 'transfer/memory/SHARED_LESSON.md'
MAX_NOTE_BYTES = 2000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()


def pin(path, value):
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f'Library identity changed at {path}')
    else:
        persist(path, value)


def batch_library(study, batch):
    if batch == 0:
        return []
    prior = json.loads((study/'memory'/f'batch-{batch-1:02d}.json').read_bytes())
    if digest(canonical(prior['entries'])) != prior['library_sha256']:
        raise ValueError('Previous batch library fingerprint differs')
    return prior['entries']


def stage_session(study, manifest, condition, session):
    if condition not in manifest['conditions']:
        raise ValueError('Unknown campaign condition')
    entries = batch_library(study, condition['batch'])
    snapshot = {'schema': 1, 'batch': condition['batch'], 'condition': condition['id'],
                'library_sha256': digest(canonical(entries)), 'entries': entries}
    if manifest.get('schema') == 2:
        directory = study/'memory'/'before'
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        ordinal = condition['batch'] + 1
        prior = manifest['conditions'][ordinal - 2]['id'] if ordinal > 1 else None
        previous_record = study/'memory'/f'batch-{ordinal-2:02d}.json'
        snapshot.update(schema=2, ordinal=ordinal, previous_condition=prior, entry_count=len(entries),
                        previous_record_sha256=digest(previous_record.read_bytes()) if prior else None)
        pin(directory/f"{ordinal:02d}-{condition['id']}.json", snapshot)
    pin(session/INPUT, snapshot)
    return snapshot['library_sha256']


def install_workspace(session, workspace):
    # Runs on fresh deployments and resumes. A writable in-session copy cannot change
    # another worker's copy or the operator's immutable source.
    value = json.loads((session/INPUT).read_bytes())
    entries = value['entries']
    if digest(canonical(entries)) != value['library_sha256']:
        raise ValueError('Shared development library fingerprint differs')
    public = '\n\n'.join(item['text'] for item in entries)
    with directory_fd(workspace/'memory') as parent:
        name = f'.campaign-library-{uuid.uuid4().hex}'
        fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644, dir_fd=parent)
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(public + ('\n' if public else ''))
        os.replace(name, 'CAMPAIGN_LIBRARY.md', src_dir_fd=parent, dst_dir_fd=parent)


def nominated_entry(session, condition):
    state = json.loads((session/'state.json').read_bytes())
    selection = state['submission']['selection']
    checkpoint = state['bundles'][state['exploration_checkpoint']['bundle']]
    package = session/'bundles'/checkpoint['directory']
    metadata = json.loads((package/'package.json').read_bytes())
    if metadata['stage'] != 'exploration_end' or metadata['frozen_at'] > state['formal_batch']['started']:
        raise ValueError('Expected author checkpoint frozen before the held-out evaluation')
    receipt = {'condition': condition['id'], 'controller_sha256': selection['sha256'],
               'development_successes': selection['success_count']}
    expected = checkpoint['files'].get(NOTE)
    if not expected or not selection['success_count']:
        return None, dict(receipt, reason='no nomination or no successful development evidence')
    data = (package/NOTE).read_bytes()
    if digest(data) != expected:
        raise ValueError('Pre-formal nomination differs from its manifest')
    if len(data) > MAX_NOTE_BYTES:
        return None, dict(receipt, reason='nomination exceeds note length')
    try:
        text = data.decode('utf-8').strip()
    except UnicodeDecodeError:
        text = ''
    # Keep task- or scene-indexed advice and private paths out of the shared material.
    if (not text or any(ord(c) < 32 and c not in '\n\t' for c in text)
            or re.search(r'(?i)(?:\b(?:seeds?\s*[:=#-]?\s*\d+|libero_(?:object|goal|spatial|10)_|held[- ]?out)|/home/|/tmp/|/workspace/|```)', text)):
        return None, dict(receipt, reason='empty, invalid or scene-specific nomination')
    return {'sha256': digest(text.encode()), 'text': text}, dict(receipt, nomination_sha256=expected)


def close_batch(study, manifest, batch, sessions):
    group = [row for row in manifest['conditions'] if row['batch'] == batch]
    if not group or set(sessions) != {c['id'] for c in group}:
        raise ValueError('Incomplete group at the library update boundary')
    store = study/'memory'
    store.mkdir(mode=0o700, exist_ok=True)
    entries = list(batch_library(study, batch))
    previous = list(entries)
    parent_hash = digest(canonical(previous))
    seen = {item['sha256'] for item in entries}
    records = []
    for condition in group:
        session = Path(sessions[condition['id']])
        pinned = json.loads((session/INPUT).read_bytes())
        if (pinned['condition'] != condition['id'] or pinned['batch'] != batch
                or pinned['entries'] != previous or pinned['library_sha256'] != parent_hash):
            raise ValueError('Workers in a batch received different campaign history')
        item, evidence = nominated_entry(session, condition)
        if item is not None and item['sha256'] not in seen:
            entries.append(item)
            seen.add(item['sha256'])
        records.append(evidence)
    after = {'schema': 1, 'batch': batch, 'parent_sha256': parent_hash, 'entries': entries,
             'library_sha256': digest(canonical(entries)), 'sources': records}
    pin(store/f'batch-{batch:02d}.json', after)
    return {'batch': batch, 'library_sha256': after['library_sha256'], 'notes': len(entries)}
