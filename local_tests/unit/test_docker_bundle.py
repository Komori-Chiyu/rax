"""Exercise the Docker supervisor protocol without a daemon, GPU, simulator or provider."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from services.controller.config import Limits
from services.controller.docker_bundle import bind, worker_image
from services.controller.sandbox import BundleSandbox
from services.controller.storage import RUNTIME_SOURCE


IMAGE = 'sha256:' + 'a' * 64
LIMITS = Limits(20, 256, 1.5, 32, 16, 100000)
FAKE_DOCKER = '''#!/usr/bin/python3
import json, os, pathlib, sys, time
root = pathlib.Path(__file__).parent
args = sys.argv[1:]
with (root/'calls').open('a') as f:
    print(json.dumps(args), file=f, flush=True)
def mount(target, values):
    for value in values:
        fields = dict(part.split('=', 1) for part in value.split(',') if '=' in part)
        if fields.get('dst') == target:
            return pathlib.Path(fields['src'])
def create(name):
    (root/name).touch()
def remove(name):
    (root/name).unlink(missing_ok=True)
scenario = (root/'scenario').read_text()
if args[:2] == ['image', 'inspect']:
    print('{"forbidden": {}}' if scenario == 'volumes' else 'null')
elif args[:2] == ['volume', 'create']:
    create(args[-1])
elif args[0] == 'run':
    create(args[args.index('--name')+1])
    (root/'keeper.json').write_text(json.dumps(args))
elif args[0] == 'create':
    if scenario == 'setup error':
        sys.exit(125)
    if scenario == 'delayed creation':
        time.sleep(.4)
    create(args[args.index('--name')+1])
elif args[0] == 'start':
    if scenario == 'wait':
        sys.stdin.readline()
        sys.exit()
    print(json.dumps({'method': 'tests/ping', 'id': 3}), flush=True)
    assert json.loads(input()) == {'id': 3, 'result': 'pong'}
    print(json.dumps({'method':'logs/write','params':{'text':'round trip'}}), flush=True)
    print('policy stderr', file=sys.stderr)
elif args[0] == 'inspect':
    print('{"Status":"exited","ExitCode":7}')
elif args[0] == 'exec':
    mounts = json.loads((root/'keeper.json').read_text())
    export = mount('/export', mounts)
    storage = mount('/opt/rax/services/controller/storage.py', mounts)
    assert not (root/args[1].removesuffix('-keeper')).exists()
    src = root/'output'; src.mkdir()
    (src/'artifact.txt').write_text('from the worker')
    if scenario == 'invalid artifact':
        (src/'invalid').symlink_to('/etc/hosts')
    code = args[args.index('-c')+1]
    code = code.replace('/outputs', str(src)).replace('/export/files', str(export/'files'))
    code = code.replace('/opt/rax/services/controller/storage.py', str(storage))
    sys.argv = ['helper', args[-1]]
    exec(code)
elif args[0] == 'rm' or args[:2] == ['volume', 'rm']:
    remove(args[-1])
else:
    raise ValueError(args)
'''


@pytest.fixture
def docker_fixture(tmp_path, monkeypatch):
    binary = tmp_path/'docker'
    binary.write_text(FAKE_DOCKER)
    binary.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + ':' + os.environ['PATH'])
    monkeypatch.setenv('RAX_WORKER_IMAGE', IMAGE)
    (tmp_path/'scenario').write_text('normal')
    (tmp_path/'bundle').mkdir()
    return tmp_path


def calls(root):
    return [json.loads(line) for line in (root/'calls').read_text().splitlines()]


def run_fixture(root, **kwargs):
    class Gateway:
        terminal = False
        simulator_exited = False
        def handle(self, token, message):
            assert token == 'fixture' and message == {'method': 'tests/ping', 'id': 3}
            return {'id': 3, 'result': 'pong'}

    return BundleSandbox(LIMITS).run(root/'bundle', mode='formal', entrypoint='controller.py',
                                     workspace=root/'private-workspace', output=root/'run',
                                     token='fixture', gateway=Gateway(), **kwargs)


def test_offline_worker_preserves_protocol_snapshot_and_mount_contract(docker_fixture):
    root = docker_fixture
    frames = root/'runs'/('formal-' + 'a'*32)/'frames'
    frames.mkdir(parents=True)
    outcome = run_fixture(root, frames=frames, workspace_path='code/frozen')
    assert outcome['reason'] == 'exit' and outcome['returncode'] == 7
    assert outcome['output_error'] is None and outcome['worker_image'] == IMAGE
    assert (root/'run/stdout.log').read_text() == 'round trip'
    assert (root/'run/stderr.log').read_text().strip() == 'policy stderr'
    assert (root/'run/files/artifact.txt').read_text() == 'from the worker'
    assert (root/'run/runtime.py').read_bytes() == RUNTIME_SOURCE.read_bytes()
    actions = calls(root)
    worker = next(args for args in actions if args[0] == 'create')
    keeper = next(args for args in actions if args[0] == 'run')
    for cmd in (worker, keeper):
        assert {'--pull=never', '--network=none', '--read-only', '--cap-drop=ALL',
                '--security-opt=no-new-privileges', '--ipc=private', '--runtime=runc'} <= set(cmd)
        assert cmd[cmd.index('--user')+1] == f'{os.getuid()}:{os.getgid()}'
        assert '--privileged' not in cmd and not any('docker.sock' in arg for arg in cmd)
    assert worker[worker.index('--memory')+1] == '256m'
    assert worker[worker.index('--pids-limit')+1] == '32'
    assert worker[worker.index('--cpus')+1] == '1.5'
    assert 'fsize=100000:100000' in worker and 'size=16m' in worker[worker.index('--tmpfs')+1]
    volume = next(args for args in actions if args[:2] == ['volume', 'create'])
    assert any('size=200000' in arg and 'nr_inodes=' in arg for arg in volume)
    workspace = root/'private-workspace'
    assert bind(root/'run/workspace', workspace) in worker
    assert bind(root/'bundle', workspace/'code/frozen') in worker
    assert bind(root/'run/runtime.py', workspace/'api/runtime.py') in worker
    assert bind(frames, workspace/'runtime/autonomous_controller'/frames.relative_to(root)) in worker
    if sys.prefix != sys.base_prefix:
        assert bind(Path(sys.prefix).resolve(), Path(sys.prefix).resolve()) in worker
    assert all(value.endswith(',readonly') for value in worker if value.startswith('type=bind,'))
    assert not (root/'run/writable').exists()
    assert not list(root.glob('rax-bundle-*'))


@pytest.mark.parametrize('bad', ['', 'alpine:latest', '--privileged', 'sha256:a', 'f@sha256:'+'0'*63])
def test_image_must_be_digest_pinned(monkeypatch, bad):
    monkeypatch.setenv('RAX_WORKER_IMAGE', bad)
    with pytest.raises(ValueError, match='sha256'):
        worker_image()


def test_repository_digest(monkeypatch):
    image = 'registry.local:5000/rax/image@' + IMAGE
    monkeypatch.setenv('RAX_WORKER_IMAGE', image)
    assert worker_image() == image


def test_implicit_writable_volume_is_rejected_before_launch(docker_fixture):
    root = docker_fixture
    (root/'scenario').write_text('volumes')
    with pytest.raises(RuntimeError, match='anonymous volumes'):
        run_fixture(root)
    assert len(calls(root)) == 1


def test_resource_cleanup_if_worker_creation_fails(docker_fixture):
    root = docker_fixture
    (root/'scenario').write_text('setup error')
    with pytest.raises(RuntimeError, match='Docker create failed'):
        run_fixture(root)
    assert not list(root.glob('rax-bundle-*'))


def test_helper_rejects_link_and_discards_partial_export(docker_fixture):
    root = docker_fixture
    (root/'scenario').write_text('invalid artifact')
    outcome = run_fixture(root)
    assert 'Links and special files' in outcome['output_error']
    assert not (root/'run/files').exists()
    assert not list(root.glob('rax-bundle-*'))


def test_worker_timeout(docker_fixture):
    root = docker_fixture
    (root/'scenario').write_text('wait')
    result = run_fixture(root, wall_seconds=1.5)
    assert result['reason'] == 'timeout' and result['returncode'] is None
    assert not list(root.glob('rax-bundle-*'))


@pytest.mark.parametrize(('scenario', 'phase', 'created'), [('wait', 'start', 3),
                                                        ('delayed creation', 'create', 2)])
def test_independent_cleanup_after_caller_is_killed(docker_fixture, scenario, phase, created):
    root = docker_fixture
    (root/'scenario').write_text(scenario)
    cmd = textwrap.dedent('''
        from pathlib import Path
        import sys
        from services.controller.config import Limits
        from services.controller.sandbox import BundleSandbox
        root = Path(sys.argv[1])
        BundleSandbox(Limits(90,256,1,32,16,100000)).run(
            root/'bundle', mode='formal', entrypoint='controller.py',
            workspace=root/'work', output=root/'run')
    ''')
    process = subprocess.Popen([sys.executable, '-c', cmd, str(root)])
    try:
        until = time.monotonic() + 10
        while not (root/'calls').exists() or not any(args[0] == phase for args in calls(root)):
            assert process.poll() is None and time.monotonic() < until
            time.sleep(.05)
        assert len(list(root.glob('rax-bundle-*'))) == created
        process.send_signal(signal.SIGKILL)
        assert process.wait(timeout=5) == -signal.SIGKILL
        while not any(args[:2] == ['volume', 'rm'] for args in calls(root)) or list(root.glob('rax-bundle-*')):
            assert time.monotonic() < until
            time.sleep(.05)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
