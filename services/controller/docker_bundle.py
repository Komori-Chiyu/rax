"""Local Docker resources used by one offline bundle. The simulator stays in its host process."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid


# Accept a full local image ID or a repository pinned to a SHA-256 manifest digest.
PINNED_IMAGE = re.compile(r'(?:[a-z0-9][a-z0-9._:/-]*@)?sha256:[a-f0-9]{64}')
OWN_NAME = re.compile(r'rax-bundle-[a-f0-9]{32}')
DOCKER_TIMEOUT = 15


def worker_image():
    image = os.environ.get('RAX_WORKER_IMAGE')
    if image is not None and not PINNED_IMAGE.fullmatch(image):
        raise ValueError('RAX_WORKER_IMAGE must be a local sha256 image ID or a repository@sha256 digest')
    return image


def docker_cli():
    binary = shutil.which('docker')
    if not binary:
        raise RuntimeError('A local Docker CLI is required for RAX_WORKER_IMAGE')
    return binary


def cli_environment():
    # The daemon is local. Do not read a login, ambient daemon URL, or credential helper.
    return {'PATH': os.defpath, 'HOME': '/nonexistent'}


def docker(*args, missing_ok=False, timeout=DOCKER_TIMEOUT, liveness_fd=None):
    result = subprocess.run([docker_cli(), *args], env=cli_environment(), stdin=subprocess.DEVNULL, capture_output=True,
                            timeout=timeout, text=True, errors='replace',
                            pass_fds=() if liveness_fd is None else (liveness_fd,))
    if result.returncode:
        if missing_ok and re.search(r'No such (?:container|volume|object)', result.stderr, re.I):
            return ''
        raise RuntimeError(f'Docker {args[0]} failed: {result.stderr.strip()[:2000]}')
    return result.stdout.strip()


def check_image(image):
    volumes = json.loads(docker('image', 'inspect', '--format', '{{json .Config.Volumes}}', image))
    if volumes:
        raise RuntimeError('Worker image declares writable anonymous volumes')


def bind(source, target, *, readonly=True):
    for path in (source, target):
        if not Path(path).is_absolute() or any(c in str(path) for c in ',\r\n"'):
            raise ValueError('Invalid Docker bind path')
    return f'type=bind,src={source},dst={target}' + (',readonly' if readonly else '')


def remove_resources(name):
    """Called by an independent host process when the controller closes its liveness pipe."""
    if not OWN_NAME.fullmatch(name):
        raise ValueError('Invalid private Docker resource name')
    pending = [('rm', '--force', name), ('rm', '--force', name + '-keeper'),
               ('volume', 'rm', name + '-output')]
    for attempt in range(3):
        failed = []
        for args in pending:
            try:
                docker(*args, missing_ok=True, timeout=5)
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                failed.append(args)
        if not failed:
            return
        pending = failed
        time.sleep(0.25 * (attempt + 1))
    raise RuntimeError('Could not remove private Docker resources: ' + name)


class DockerSession:
    def __init__(self, image, limits):
        self.image = image
        self.limits = limits
        self.name = 'rax-bundle-' + uuid.uuid4().hex
        self.volume = self.name + '-output'
        self.keeper = self.name + '-keeper'
        self.guard = None
        self.ready = False

    def __enter__(self):
        check_image(self.image)
        if not os.getuid():
            raise RuntimeError('Run the Docker bundle launcher as its unprivileged workspace owner')
        # Only short-lived resource creation commands inherit a copy of the write end, so the
        # guard waits out any creation already in flight when SIGKILL terminates the caller.
        # The worker, its attach client and sibling simulators never receive this descriptor.
        guard_env = dict(cli_environment(), PATH=str(Path(docker_cli()).parent) + ':' + os.defpath)
        self.guard = subprocess.Popen([sys.executable, '-I', __file__, '--cleanup-on-eof', self.name],
                                      stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, env=guard_env, start_new_session=True)
        return self

    def __exit__(self, *exc):
        self.guard.stdin.close()
        if self.guard.wait(timeout=55):
            raise RuntimeError('Docker bundle cleanup failed for ' + self.name)

    def create(self, *args):
        docker(*args, liveness_fd=self.guard.stdin.fileno())

    def base(self, name, memory_mb, cpus, pids):
        return ['--name', name, '--label', 'rax.bundle=' + self.name, '--pull=never',
                '--network=none', '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                '--ipc=private', '--cgroupns=private', '--runtime=runc', '--user', f'{os.getuid()}:{os.getgid()}',
                '--memory', f'{memory_mb}m', '--memory-swap', f'{memory_mb}m', '--cpus', str(cpus),
                '--pids-limit', str(pids), '--ulimit', 'core=0:0', '--ulimit', 'nofile=128:128',
                '--shm-size', '8m', '--init', '--no-healthcheck', '--log-driver=none', '--entrypoint', '/usr/bin/env']

    def prepare(self, bundle, mode, entrypoint, *, workspace, project, layout, writable, sdk,
                frames, frame_target, environment, variables):
        size = self.limits.artifact_bytes
        # Docker's local volume is a size-limited tmpfs. Keeping it mounted in a separate
        # unprivileged reader preserves it after worker exit until safe, offline snapshotting.
        opts = f'size={2 * size},nr_inodes=20000,uid={os.getuid()},gid={os.getgid()},mode=0700,nosuid,nodev,noexec'
        self.create('volume', 'create', '--driver', 'local', '--label', 'rax.bundle=' + self.name,
               '--opt', 'type=tmpfs', '--opt', 'device=tmpfs', '--opt', 'o=' + opts, self.volume)
        source = Path(__file__).with_name('storage.py').resolve()
        volume = f'type=volume,src={self.volume},volume-nocopy'
        keeper_args = self.base(self.keeper, 96, min(1, self.limits.cpus), 16)
        self.create('run', '--detach', *keeper_args, '--mount', volume + ',dst=/outputs,readonly',
               '--mount', bind(writable, '/export', readonly=False),
               '--mount', bind(source, '/opt/rax/services/controller/storage.py'),
               '--mount', bind(sdk, '/opt/rax/auto_research_agent/api/runtime.py'),
               self.image, '-i', '/usr/bin/python3', '-I', '-c', 'import signal; signal.pause()')
        args = self.base(self.name, self.limits.memory_mb, self.limits.cpus, self.limits.pids)
        args += ['--interactive', '--workdir', str(workspace),
                 '--tmpfs', f'/tmp:rw,nosuid,nodev,size={self.limits.scratch_mb}m,mode=1777',
                 '--ulimit', f'fsize={size}:{size}', '--mount', bind(layout, workspace),
                 '--mount', bind(bundle, project), '--mount', bind(sdk, workspace/'api/runtime.py'),
                 '--mount', volume + f',dst={workspace}/output']
        if frames is not None:
            args += ['--mount', bind(frames, workspace/frame_target)]
        python = '/usr/bin/python3'
        if environment != Path(sys.base_prefix).resolve():
            # Only this release's virtual environment. The base interpreter and OS are in the image.
            args += ['--mount', bind(environment, environment)]
            python = str(environment/'bin/python')
        self.create('create', *args, self.image, '-i', *(f'{k}={v}' for k, v in variables.items()), python,
               '-u', str(workspace/'api/runtime.py'), mode, str(project), entrypoint)
        self.ready = True
        return [docker_cli(), 'start', '--attach', '--interactive', self.name]

    def exitcode(self):
        state = json.loads(docker('inspect', '--format', '{{json .State}}', self.name))
        if state.get('Status') != 'exited' or state.get('Error'):
            raise RuntimeError('Docker failed to start or complete the worker: ' + str(state.get('Error', '')))
        return state['ExitCode']

    def export(self, writable, destination):
        if not self.ready:
            return
        # docker rm -f waits for the writer and its namespace to be removed. Only this helper
        # sees the host staging mount. It executes the same regular-file-only copier as bwrap.
        docker('rm', '--force', self.name)
        copier = ("import runpy,sys; from pathlib import Path; "
                  "snapshot=runpy.run_path('/opt/rax/services/controller/storage.py')['snapshot']; "
                  "snapshot(Path('/outputs'),Path('/export/files'),max_bytes=int(sys.argv[1]))")
        docker('exec', self.keeper, '/usr/bin/python3', '-I', '-c', copier,
               str(self.limits.artifact_bytes), timeout=60)
        os.replace(writable/'files', destination)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--cleanup-on-eof':
        raise SystemExit(2)
    sys.stdin.buffer.read()
    remove_resources(sys.argv[2])
