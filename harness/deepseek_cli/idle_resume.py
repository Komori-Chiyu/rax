"""Carry one operator-authorized transport setting into a regenerated native session profile."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
import stat
import time

from services.controller.storage import persist

AUTHORIZATION = 'rax-stream-idle-authorization.json'
STARTUP = 'rax-stream-idle-startup.json'
IDLE_MS = 600000


@contextmanager
def profile_lock(home):
    fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stdout_snapshot():
    statbuf = os.fstat(1)
    if stat.S_ISREG(statbuf.st_mode):
        return {'device': statbuf.st_dev, 'inode': statbuf.st_ino, 'bytes': statbuf.st_size}
    return None


def write_profile(path, rows, config, home, session_id):
    """The launcher's shared profile lock prevents a first authorization racing a rewrite."""
    with profile_lock(home):
        authorization = home/AUTHORIZATION
        if not session_id or not authorization.is_file():
            persist(path, rows)
            return
        if authorization.is_symlink():
            raise ValueError('Unexpected DSH transport authorization path')
        auth = json.loads(authorization.read_bytes())
        route = next(item['config']['providers']['rax-model'] for item in rows if item.get('id') == 'llm-pi-ai')
        saved = home/'rax-session.json'
        if 'fair_receipt' in auth:
            origin = home/'rax-fair-idle-evidence.json'
            if (auth['fair_receipt'] != origin.name or not origin.is_file() or origin.is_symlink()
                    or digest(origin) != auth.get('receipt_sha256')):
                raise ValueError('Fair stream watchdog evidence digest differs')
        if (auth.get('schema') != 1 or auth.get('idle_ms') != IDLE_MS or auth.get('session_id') != session_id
                or not re.fullmatch(r'[0-9a-f]{64}', str(auth.get('receipt_sha256', '')))
                or type(auth.get('launcher_attempt')) is not int or auth['launcher_attempt'] < 1
                or not saved.is_file() or json.loads(saved.read_bytes()).get('session_id') != session_id
                or auth.get('run_root') != str(config.root.resolve()) or auth.get('task') != config.task
                or auth.get('model') != route['models'][0]['id'] or auth.get('endpoint') != route['baseURL']
                or route.get('api') != 'openai-completions'
                or auth.get('config_sha256') != digest(config.root/'operator-input.json')):
            persist(path, rows)
            return
        prior_sha = digest(path) if path.is_file() else None
        route['streamIdleTimeoutMs'] = IDLE_MS
        persist(path, rows)
        wire = home/'request-audit.jsonl'
        # No agent child exists yet. Observers can correlate this record with the supervisor's
        # attempt-specific stdout inode and the child's later PID/start time and wire request.
        persist(home/STARTUP, {'schema': 1, 'session_id': session_id, 'run_root': auth['run_root'],
            'authorization_sha256': digest(authorization), 'prior_profile_sha256': prior_sha,
            'profile_sha256': digest(path), 'pid': os.getpid(),
            'written_at_utc': datetime.now(timezone.utc).isoformat(), 'stdout': stdout_snapshot(),
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'boot_ticks': math.ceil(time.clock_gettime(time.CLOCK_BOOTTIME) * os.sysconf('SC_CLK_TCK')),
            'wire_bytes': wire.stat().st_size if wire.exists() else 0})
