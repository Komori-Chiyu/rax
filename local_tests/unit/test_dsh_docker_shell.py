from contextlib import nullcontext
import json
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from harness.deepseek_cli import docker_shell


def fixture(tmp_path, *, seconds=30):
    root = tmp_path/'trial'
    for part in ('workspace', 'published', 'host-env/bin', 'dsh-home', 'socket'):
        (root/part).mkdir(parents=True)
    private = root/'operator.key'
    private.write_text('synthetic-secret')
    image = os.environ.get('RAX_TEST_DSH_IMAGE', 'sha256:'+'1'*64)
    worker = docker_shell.settings(image, workspace=root/'workspace', published=root/'published',
        references=[], python_prefix=root/'host-env', socket=root/'socket'/'mcp.sock', private=[private],
        limits=SimpleNamespace(cpus=1, memory_mb=128, pids=32, scratch_mb=16, wall_seconds=seconds),
        max_seconds=60)
    spec = root/'dsh-home/boundary.json'
    spec.write_text(json.dumps({'docker_shell': worker}))
    return root, worker, spec


def test_worker_mounts_only_the_configured_files_and_scopes_resources(tmp_path):
    root, worker, _ = fixture(tmp_path)
    cmd = docker_shell.arguments(worker, 'test-worker', ['/bin/bash', '-c', 'true'])
    for switch in ('--rm', '--read-only', '--cap-drop=ALL', '--network=none', '--ipc=private'):
        assert switch in cmd
    assert cmd[cmd.index('--label')+1] == worker['label']
    mounts = [cmd[i+1] for i, flag in enumerate(cmd) if flag == '--mount']
    assert len(mounts) == 4
    assert mounts[0].endswith(f'dst={root}/workspace')
    for path in ('published', 'host-env', 'socket/mcp.sock'):
        assert f'type=bind,src={root}/{path},dst={root}/{path},readonly' in mounts
    assert cmd[cmd.index('--pids-limit')+1] == '32'
    assert cmd[cmd.index('--memory')+1] == '128m'
    assert '--privileged' not in cmd and not any('docker.sock' in v or 'MODEL_KEY' in v for v in cmd)


@pytest.mark.parametrize('bad_image, private', [('ubuntu:24.04', []), ('sha256:'+'a'*64, ['workspace/key'])])
def test_reject_unpinned_image_and_overlapping_credential(tmp_path, bad_image, private):
    with pytest.raises(ValueError):
        docker_shell.settings(bad_image, workspace=tmp_path/'workspace', published=tmp_path/'published',
            references=[], python_prefix=tmp_path/'host', socket=tmp_path/'socket', private=[tmp_path/p for p in private],
            limits=SimpleNamespace(cpus=1, memory_mb=128, pids=32, scratch_mb=16, wall_seconds=3), max_seconds=10)


class SocketFixture(socketserver.StreamRequestHandler):
    def handle(self):
        assert self.rfile.readline() == b'ping\n'
        self.wfile.write(b'pong\n')


def start(spec, *command):
    runner = Path(docker_shell.__file__).with_name('runner.py')
    return subprocess.Popen([sys.executable, '-I', runner, spec, '--', *command],
                            env={'PATH': os.defpath, 'RAX_MODEL_KEY': 'synthetic-only'},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.mark.skipif(not os.environ.get('RAX_TEST_DSH_IMAGE'), reason='requires a locally available pinned Docker image')
def test_real_docker_shell_socket_frozen_snapshot_signal_and_timeout(tmp_path):
    root, worker, spec = fixture(tmp_path)
    workspace = root/'workspace'
    (workspace/'secret-link').symlink_to(root/'operator.key')
    (root/'published'/'public').write_text('public')
    (workspace/'public-link').symlink_to(root/'published'/'public')
    writer = workspace/'writer.py'
    writer.write_text("""
from pathlib import Path
import os, socket, time
assert os.getuid() != 0 and 'RAX_MODEL_KEY' not in os.environ
assert not Path('secret-link').exists() and not Path('/var/run/docker.sock').exists()
assert Path('public-link').read_text() == 'public' and not os.access('public-link', os.W_OK)
assert socket.if_nameindex() == [(1, 'lo')]
s = socket.socket(socket.AF_UNIX)
s.connect(os.environ['RAX_MCP_SOCKET'])
s.sendall(b'ping\\n')
assert s.recv(20) == b'pong\\n'
while True:
    with open('heartbeat', 'a') as stream: stream.write('.')
    time.sleep(.05)
""")
    with socketserver.UnixStreamServer(worker['socket'], SocketFixture) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            process = start(spec, 'python3', '-I', writer)
            try:
                deadline = time.monotonic()+15
                while not (workspace/'heartbeat').exists() and process.poll() is None and time.monotonic()<deadline:
                    time.sleep(.05)
                if process.poll() is not None:
                    pytest.fail(process.communicate()[1])
                with docker_shell.frozen(root, nullcontext()):
                    count = (workspace/'heartbeat').stat().st_size
                    time.sleep(.25)
                    assert count and (workspace/'heartbeat').stat().st_size == count
            finally:
                process.terminate()
                process.communicate(timeout=15)
            assert not docker_shell.workers(worker, all=True)
            worker['seconds'] = 1
            spec.write_text(json.dumps({'docker_shell': worker}))
            process = start(spec, '/bin/sleep', '30')
            _, stderr = process.communicate(timeout=15)
            assert process.returncode == 124, stderr
            assert not docker_shell.workers(worker, all=True)
        finally:
            server.shutdown()
            docker_shell.reap(worker)
