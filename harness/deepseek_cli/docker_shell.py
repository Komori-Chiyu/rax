"""Run only the DSH shell command inside an offline, session-owned Docker worker."""
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid


def settings(image, *, workspace, published, references, python_prefix, socket, private, limits, max_seconds):
    if not re.fullmatch(r'(?:[a-zA-Z0-9][a-zA-Z0-9._:/-]*@)?sha256:[0-9a-f]{64}', image):
        raise ValueError('RAX_WORKER_IMAGE must be a local image ID or name pinned by sha256 digest')
    workspace = Path(workspace).resolve()
    readonly = [Path(path).resolve() for path in [published, *references, python_prefix, socket]]
    for mount in [workspace, *readonly]:
        if any(mount.is_relative_to(path) or Path(path).is_relative_to(mount) for path in private):
            raise ValueError('Private operator data overlaps a Docker shell mount')
        if any(ch in str(mount) for ch in (',', '"', '\n', '\r')):
            raise ValueError('Invalid Docker shell mount path')
    session = hashlib.sha256(os.fsencode(workspace)).hexdigest()
    return {'image': image, 'workspace': str(workspace), 'readonly': list(dict.fromkeys(map(str, readonly))),
            'python': str(Path(python_prefix).resolve()/'bin'), 'socket': str(Path(socket).resolve()),
            'label': 'org.rax.dsh-session='+session, 'gate': str(workspace.parent/'dsh-shell.lock'),
            'cpus': limits.cpus, 'memory_mb': limits.memory_mb, 'pids': limits.pids,
            'scratch_mb': limits.scratch_mb, 'seconds': limits.wall_seconds or max_seconds}


def arguments(worker, name, command):
    if not command:
        raise ValueError('Missing Docker shell command')
    workspace = worker['workspace']
    args = ['docker', 'run', '--rm', '--pull=never', '--name', name, '--label', worker['label'],
            '--network=none', '--ipc=private', '--read-only', '--cap-drop=ALL',
            '--security-opt=no-new-privileges', '--user', f'{os.getuid()}:{os.getgid()}',
            '--init', '--log-driver=none', '--pids-limit', str(worker['pids']),
            '--cpus', str(worker['cpus']), '--memory', f"{worker['memory_mb']}m",
            '--memory-swap', f"{worker['memory_mb']}m", '--ulimit', 'core=0', '--tmpfs',
            f"/tmp:rw,nosuid,nodev,size={worker['scratch_mb']}m,mode=1777",
            '--workdir', workspace, '--mount', f'type=bind,src={workspace},dst={workspace}']
    for path in worker['readonly']:
        args += ['--mount', f'type=bind,src={path},dst={path},readonly']
    env = {'HOME': workspace, 'PATH': worker['python']+':/usr/local/bin:/usr/bin:/bin',
           'PYTHONPATH': workspace, 'PYTHONDONTWRITEBYTECODE': '1', 'RAX_MCP_SOCKET': worker['socket'],
           'PIP_NO_INDEX': '1', 'HF_HUB_OFFLINE': '1', 'LANG': 'C.UTF-8'}
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = str(max(1, int(worker['cpus'])))
    for key, value in env.items():
        args += ['--env', f'{key}={value}']
    return [*args, '--interactive', '--entrypoint', '/usr/bin/timeout', worker['image'],
            '--kill-after=5s', '--', str(worker['seconds']), *command]


def docker(*args, check=True):
    return subprocess.run(['docker', *args], env={'PATH': os.defpath, 'HOME': '/nonexistent'}, capture_output=True,
                          text=True, check=check, timeout=20)


def workers(worker, *, all=False):
    flags = ['--all'] if all else []
    return docker('ps', '--quiet', *flags, '--no-trunc', '--filter', 'label='+worker['label']).stdout.split()


@contextmanager
def gate(worker):
    with open(worker['gate'], 'a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def remove(name):
    result = docker('rm', '--force', name, check=False)
    if result.returncode and 'No such container' not in result.stderr:
        raise RuntimeError('Cannot clean up DSH Docker worker: '+result.stderr.strip())


def reap(worker):
    with gate(worker):
        for ident in workers(worker, all=True):
            remove(ident)


def run(worker, command):
    name = 'rax-dsh-'+uuid.uuid4().hex
    def interrupted(number, _frame):
        raise SystemExit(128+number)
    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(number, interrupted)
    child = None
    try:
        with gate(worker):
            child = subprocess.Popen(arguments(worker, name, command), env={'PATH': os.defpath, 'HOME': '/nonexistent'})
            # Docker daemon processes are not descendants of the native CLI. Before opening
            # the gate let the daemon finish startup so a simultaneous freeze can find them.
            deadline = time.monotonic()+30
            while child.poll() is None:
                status = docker('inspect', '--format', '{{.State.Status}}', name, check=False)
                if status.stdout.strip() in ('running', 'exited', 'dead'):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError('Docker shell worker failed to start within 30s')
                time.sleep(.05)
        return child.wait()
    finally:
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if child:
            remove(name)


def change_pause(worker, operation, ident):
    result = docker(operation, ident, check=False)
    if result.returncode:
        # A short command may have exited and been auto-removed between ps and pause.
        if ident in workers(worker):
            raise RuntimeError(f'Cannot {operation} DSH Docker worker: '+result.stderr.strip())
        return False
    return True


@contextmanager
def frozen(root, native_frozen):
    path = Path(root)/'dsh-home/boundary.json'
    worker = json.loads(path.read_text()).get('docker_shell') if path.is_file() else None
    if worker is None:
        with native_frozen:
            yield
        return
    # Acquire before stopping the native runner so it cannot be frozen holding the gate.
    with gate(worker), native_frozen, ExitStack() as thaw:
        for ident in workers(worker):
            if change_pause(worker, 'pause', ident):
                thaw.callback(change_pause, worker, 'unpause', ident)
        yield
