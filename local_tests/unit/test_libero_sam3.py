"""Run the MCP segmentation path against a local mock of the operator's SAM3 service."""
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import threading
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from services.controller.gateway import Gateway
from services.libero_pro import sam3
from services.libero_pro.backend import LiberoProBackend
from services.mcp_contract import Contract
from services.mcp_reply import _png_data
from services.workspace.contract_files import describe


@pytest.fixture
def segmenter(monkeypatch):
    received, answers = [], []

    class MockService(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == '/segment'
            received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(answers.pop(0)).encode())

        def log_message(self, *args):
            pass

    with HTTPServer(('127.0.0.1', 0), MockService) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv('RAX_SAM3_ENDPOINT', f'http://127.0.0.1:{server.server_port}/segment')
        try:
            yield received, answers
        finally:
            server.shutdown()
            thread.join()


def service_match(mask, box):
    return {'score': 0.75, 'box': box, 'mask_base64': base64.b64encode((mask > 0).tobytes()).decode(),
            'shape': list(mask.shape), 'untrusted': 'excluded'}


@pytest.mark.parametrize('isolated,profile', [(False, 'rgbd'), (True, 'rgb-only')])
def test_segment_both_phases_no_gemini(tmp_path, segmenter, isolated, profile):
    received, answers = segmenter
    cfg = SimpleNamespace(root=tmp_path, task='libero_spatial_0', benchmark='libero_pro',
                          external_perception=False, sam3=True, observation_profile=profile)
    contract = Contract.from_config(cfg, isolated=isolated)
    backend = LiberoProBackend(cfg)
    backend.sim = SimpleNamespace(active=True, step_id=12, episode_id='test')
    image = np.zeros((32, 50, 3), dtype=np.uint8)
    image[:, :, 1] = 31
    backend._raw = ('test', 12, {'agentview': image, 'private_truth': 'must not leave',
                                 'camera_intrinsics': {'must': 'not leave'}})
    gateway = Gateway(backend, None, contract=contract, audit=lambda *_: None, charge=lambda *_: None,
                      refund=lambda *_: None, budget=lambda: {})
    token = gateway.acquire()

    def call(method, arguments=None):
        request = {'jsonrpc': '2.0', 'id': 1, 'method': method}
        if arguments is not None:
            request['params'] = {'name': 'libero_segment', 'arguments': arguments}
        response = gateway.handle(token, request)
        return response if 'error' in response else response['result']

    exposed = {tool['name'] for tool in call('tools/list')['tools']}
    assert 'libero_segment' in exposed and 'gemini_generate' not in exposed
    assert 'libero_segment' in describe(contract)
    args = {'camera': 'agentview', 'observation_step_id': 12, 'text': 'cup'}
    mask = np.zeros((32, 50), dtype=np.uint8)
    mask[5:9, 2:8] = 255
    answers.append({'results': [service_match(mask, [2, 5, 8, 9])]})
    reply = call('tools/call', args)
    data = json.loads(reply['content'][0]['text'])
    assert data['masks'] == [{'confidence': 0.75, 'content_index': 1, 'box_xyxy': [2, 5, 8, 9], 'area_pixels': 24}]
    with Image.open(io.BytesIO(base64.b64decode(reply['content'][1]['data']))) as png:
        np.testing.assert_array_equal(np.asarray(png), mask)
    assert received == [{'text_prompt': 'cup', 'image_base64': _png_data(image)}]
    assert data['step_id'] == backend.sim.step_id == 12
    answers.append({'results': []})
    assert json.loads(call('tools/call', args)['content'][0]['text'])['masks'] == []
    for invalid in [dict(args, observation_step_id=3), dict(args, camera='hidden'), dict(args, text='  '),
                    dict(args, url='http://elsewhere')]:
        assert 'error' in call('tools/call', invalid)
    assert len(received) == 2


def test_default_capability_and_routing():
    for contract in (Contract(), Contract(phase='isolated')):
        assert 'libero_segment' not in contract.robot_names
        with pytest.raises(PermissionError):
            contract.require_robot('libero_segment', {})
    contract = Contract(environments=2, sam3=True, external_perception=False)
    schema = next(t for t in contract.robot_definitions() if t['name'] == 'libero_segment')['inputSchema']
    assert 'env_id' in schema['required']
    assert contract.route('libero_segment', {'env_id': 1, 'camera': 'agentview'}) == (1, {'camera': 'agentview'})


def test_reject_wrong_size_mask(monkeypatch):
    mask = np.ones((2, 5), dtype=np.uint8)
    monkeypatch.setattr(sam3, '_request', lambda *_: {'results': [service_match(mask, [0, 0, 1, 1])]})
    with pytest.raises(ValueError, match='dimensions'):
        sam3.segment(np.zeros((3, 5, 3), np.uint8), 'object')
