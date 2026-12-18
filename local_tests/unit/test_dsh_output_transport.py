"""Exercise the outbound DSH hook with the pinned SDK and an in-process mock fetch."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from harness.deepseek_cli import auto_research as dsh


@pytest.mark.parametrize('provider_default', [True, False])
def test_effective_output_length_on_sdk_agent_and_summary_requests(tmp_path, provider_default):
    try:
        install = dsh.installation(dsh.dsh_binary())
    except RuntimeError:
        pytest.skip('Optional pinned DSH is unavailable')
    sdk = install/'node_modules/@earendil-works/pi-ai/dist/api/openai-completions.js'
    audit = tmp_path/'audit.jsonl'
    endpoint = 'https://custom.example.invalid/v1/chat/completions'
    script = r"""
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
const [hook, sdk, endpoint, audit, mode] = process.argv.slice(1);
const sent = [];
globalThis.fetch = async (input, init) => {
  const request = new Request(input, init);
  sent.push({url: request.url, body: await request.json(), headers: request.headers});
  const delta = {id:'fixture',object:'chat.completion.chunk',created:0,model:'fixture',
                 choices:[{index:0,delta:{content:'ok'},finish_reason:'stop'}]};
  return new Response('data: '+JSON.stringify(delta)+'\n\ndata: [DONE]\n\n',
                      {headers:{'content-type':'text/event-stream'}});
};
await import(hook);
const {streamSimple} = await import(sdk);
const keys = ['max_tokens','max_completion_tokens','max_output_tokens'];
const model = {id:'fixture', name:'fixture', api:'openai-completions', provider:'rax-model',
    baseUrl:endpoint.replace('/chat/completions',''), input:['text','image'], reasoning:false,
    cost:{input:0,output:0,cacheRead:0,cacheWrite:0}, contextWindow:98304, maxTokens:16384,
    compat:{maxTokensField:'max_tokens'}};
const context = {messages:[{role:'user',content:'private-prompt-fixture',timestamp:0}]};
for (const limit of [16384,4096]) {
  const response = await streamSimple(model, context, {apiKey:'private-key-fixture',maxTokens:limit}).result();
  assert.equal(response.stopReason, 'stop', response.errorMessage);
  const {body,headers} = sent.at(-1);
  assert.equal(headers.get('authorization'), 'Bearer private-key-fixture');
  assert.equal(body.model, 'fixture');
  if (mode === 'default') assert.deepEqual(keys.filter(k=>Object.hasOwn(body,k)), []);
  else assert.equal(body.max_tokens,limit);
}
const body = {model:'fixture',messages:[],max_tokens:1,max_completion_tokens:2,max_output_tokens:3};
for (const url of [endpoint, endpoint.replace('custom.','other.'), endpoint+'/alternate']) {
  await fetch(new Request(url, {method:'POST',headers:{'content-type':'application/json','content-length':'99'},
                                body:JSON.stringify(body)}));
  const result = sent.at(-1);
  if (mode === 'default' && url === endpoint) {
    assert.deepEqual(result.body,{model:'fixture',messages:[]});
    assert.equal(result.headers.has('content-length'),false);
  } else assert.deepEqual(result.body,body);
}
const log = readFileSync(audit,'utf8');
assert.ok(!log.includes('private-key-fixture') && !log.includes('private-prompt-fixture'));
const entries = log.trim().split('\n').map(JSON.parse);
for (const [index,cap] of [16384,4096].entries()) {
  assert.equal(entries[index].max_tokens, mode === 'default' ? null : cap);
  if (mode === 'default') {
    assert.equal(entries[index].output_limit_mode,'provider-default');
    assert.deepEqual(entries[index].output_limit_fields,[]);
  } else assert.equal(Object.hasOwn(entries[index],'output_limit_mode'),false);
}
"""
    env = {'PATH': os.defpath, 'RAX_DSH_AUDIT': str(audit)}
    if provider_default:
        env['RAX_DSH_PROVIDER_DEFAULT_URL'] = endpoint
    subprocess.run([shutil.which('node'), '--input-type=module', '-e', script,
                    (dsh.HERE/'request_audit.mjs').as_uri(), Path(sdk).as_uri(), endpoint, audit,
                    'default' if provider_default else 'numeric'], env=env, check=True, timeout=20)
