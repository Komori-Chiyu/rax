"""Native DSH credentials, isolation, resume bookkeeping, and exact usage semantics."""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from harness.backends import get
from harness.deepseek_cli import auto_research as dsh
from harness.deepseek_cli.login import CHAT_CONTEXT, CHAT_OUTPUT, Credential, chat_compaction
from harness.deepseek_cli.runner import arguments
from services.dsh_usage import UsageReader
from test_controller_backend import configuration


def private_key(tmp_path):
    path = tmp_path/'model.key'
    path.write_text('validation-only-key')
    path.chmod(0o600)
    return path


def test_native_dsh_is_a_distinct_backend_and_refuses_live_formal(tmp_path):
    config = replace(configuration(tmp_path), agent_cli='dsh', agent_effort='high')
    assert get(config.agent_cli) is dsh
    for updates in ({'agent_formal': True}, {'subagents': 1}, {'exploration_envs': 2}):
        with pytest.raises(ValueError, match='DSH currently supports code formal'):
            replace(config, **updates)
    with pytest.raises(ValueError, match='agent_provider'):
        replace(config, agent_provider='claude-login')


def test_credentials_are_private_and_never_in_provider_configuration(tmp_path):
    key = private_key(tmp_path)
    credential = Credential('openrouter', key_file=key)
    route, rows = credential.patches('deepseek/deepseek-v4.1-flash-1017', 'high')
    value = rows[0]['config']['providers'][route]
    assert value['reasoning'] == 'high'
    assert value['models'][0]['reasoningEfforts']['high'] == 'high'
    assert value['models'][0]['input'] == ['text','image']
    assert value['api'] == 'openai-completions'
    assert key.read_text() not in json.dumps(rows)
    assert key.read_text() not in json.dumps(credential.record())
    key.chmod(0o644)
    with pytest.raises(ValueError, match='private'):
        Credential('openrouter', key_file=key)


def test_custom_credentials_never_allow_embedded_url_auth(tmp_path):
    key = private_key(tmp_path)
    with pytest.raises(ValueError, match='without embedded credentials'):
        Credential('custom', key_file=key, base_url='https://user:secret@host.invalid')
    credential = Credential('custom', key_file=key, base_url='http://127.0.0.1:8000')
    route, rows = credential.patches('deepseek-flash', 'high')
    assert route == 'rax-private'
    assert rows[0]['insert'][0]['config'] == {'baseURL':'http://127.0.0.1:8000',
        'thinking':'enabled', 'reasoningEffort':'high'}


def test_custom_chat_native_profile_uses_exact_model_and_keeps_key_out_of_settings(tmp_path, monkeypatch):
    monkeypatch.delenv('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS', raising=False)
    monkeypatch.delenv('RAX_DSH_CHAT_CONTEXT_TOKENS', raising=False)
    monkeypatch.delenv('RAX_DSH_CHAT_SUMMARY_TOKENS', raising=False)
    monkeypatch.delenv('RAX_DSH_CHAT_COMPACT_AT_TOKENS', raising=False)
    private = tmp_path/'private'
    private.mkdir()
    key = private_key(private)
    monkeypatch.setenv('RAX_PRIVATE_PATHS', str(private))
    monkeypatch.setenv('RAX_BUNDLE_EMPTY_PROC', '1')
    config = replace(configuration(tmp_path/'trial'), agent_cli='dsh', agent_provider='custom-chat')
    with pytest.raises(ValueError, match='exact --agent-model'):
        dsh.deploy(config)
    endpoint = 'https://models.example.invalid/v1'
    login = Credential(config.agent_provider, key_file=key, base_url=endpoint)
    model = 'provider/CaseSensitive-Revision7'
    login_file = tmp_path/'login.json'
    login_file.write_text(json.dumps({**login.record(), 'model': model}))
    workspace = tmp_path/'workspace'
    workspace.mkdir()
    deployed = {'workspace': workspace, 'login': login_file, dsh.HOME_KEY: tmp_path/'dsh-home'}
    get(config.agent_cli).write_home(config, deployed, tmp_path/'socket-dir'/'mcp.sock')
    home = deployed[dsh.HOME_KEY]
    profile = json.loads((home/'profiles/headless/cordis.patch.yml').read_text())
    rows = {row['id']: row['config'] for row in profile if 'config' in row}
    selected = rows['agent-default-model']
    provider = rows['llm-pi-ai']['providers'][selected['provider']]
    assert provider['api'] == 'openai-completions' and provider['baseURL'] == endpoint
    assert provider['compat']['thinkingFormat'] == 'deepseek' and provider['compat']['maxTokensField'] == 'max_tokens'
    assert provider['apiKeyEnv'] == 'RAX_MODEL_KEY'
    assert selected['model'] == provider['models'][0]['id'] == model
    assert provider['models'][0]['input'] == ['text', 'image']
    assert provider['models'][0]['maxTokens'] == CHAT_OUTPUT
    assert provider['models'][0]['contextWindow'] == CHAT_CONTEXT
    policy = rows['compaction-basic']
    message_budget = CHAT_CONTEXT - CHAT_OUTPUT
    # Effective pressure and retained tail from DSH 0.2.1-rc.2 resolveCompactSpec.
    threshold = int(min(CHAT_CONTEXT * policy['thresholdRatio'],
                        message_budget - policy.get('headroomTokens', 65536)))
    tail = policy.get('retainTokens', int(message_budget * policy.get('retainRatio', .16)))
    assert (tail, threshold) == (9175, 32768)
    assert 0 < tail < threshold
    assert policy['headroomTokens'] == policy['maxTokens'] == 4096
    assert any(plugin['id'] == 'rax-mcp' for row in profile for plugin in row.get('insert', []))
    boundary = json.loads((home/'boundary.json').read_text())
    assert boundary['empty_proc'] and set(boundary['private']) == {str(private), str(key)}
    assert key.read_text() not in json.dumps([profile, boundary])
    # Native launch regenerates the same home before starting a resumed session.
    monkeypatch.setenv('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS', '16384')
    monkeypatch.setenv('RAX_DSH_CHAT_CONTEXT_TOKENS', '98304')
    monkeypatch.setenv('RAX_DSH_CHAT_SUMMARY_TOKENS', '16384')
    get(config.agent_cli).write_home(config, deployed, tmp_path/'socket-dir'/'mcp.sock')
    updated = json.loads((home/'profiles/headless/cordis.patch.yml').read_text())
    model_row = next(row for row in updated if row.get('id') == 'llm-pi-ai')
    resumed_model = model_row['config']['providers'][selected['provider']]['models'][0]
    assert (resumed_model['contextWindow'], resumed_model['maxTokens']) == (98304, 16384)
    policy = next(row['config'] for row in updated if row.get('id') == 'compaction-basic')
    assert int(resumed_model['contextWindow'] * policy['thresholdRatio']) == 32768
    assert policy['retainTokens'] == 7864 and policy['maxTokens'] == 16384
    monkeypatch.setenv('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS', 'provider-default')
    get(config.agent_cli).write_home(config, deployed, tmp_path/'socket-dir'/'mcp.sock')
    assert json.loads((home/'profiles/headless/cordis.patch.yml').read_text()) == updated
    monkeypatch.setenv('RAX_DSH_CHAT_CONTEXT_TOKENS', '1000000')
    monkeypatch.setenv('RAX_DSH_CHAT_COMPACT_AT_TOKENS', '250000')
    get(config.agent_cli).write_home(config, deployed, tmp_path/'socket-dir'/'mcp.sock')
    profile = json.loads((home/'profiles/headless/cordis.patch.yml').read_text())
    rows = {row['id']: row['config'] for row in profile if 'config' in row}
    model = rows['llm-pi-ai']['providers'][selected['provider']]['models'][0]
    assert (model['contextWindow'], model['maxTokens']) == (1000000, 16384)
    assert int(model['contextWindow'] * rows['compaction-basic']['thresholdRatio']) == 250000


def test_provider_default_env_only_reaches_custom_chat_transport(tmp_path, monkeypatch):
    monkeypatch.setattr(dsh, 'installation', lambda binary: tmp_path)
    key = private_key(tmp_path)
    login = tmp_path/'login.json'
    deployed = {'workspace': tmp_path, 'login': login, 'dsh': tmp_path/'dsh', dsh.HOME_KEY: tmp_path}
    monkeypatch.setenv('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS', 'provider-default')
    monkeypatch.setenv('RAX_DSH_CHAT_CONTEXT_TOKENS', '250000')
    monkeypatch.setenv('RAX_DSH_CHAT_COMPACT_AT_TOKENS', '200000')
    for name in ('custom-chat', 'openrouter', 'custom'):
        config = replace(configuration(tmp_path/'trial'), agent_cli='dsh', agent_provider=name)
        value = Credential(name, key_file=key, base_url='https://example.invalid/v1/')
        login.write_text(json.dumps({**value.record(), 'node': '/usr/bin/node', 'model': 'fixture'}))
        env = dsh.agent_environment(config, deployed, tmp_path/'mcp.sock')
        rows = dsh.patches(config, deployed, tmp_path/'mcp.sock')
        policy = next(row['config'] for row in rows if row.get('id') == 'compaction-basic')
        if name == 'custom-chat':
            assert env['RAX_DSH_PROVIDER_DEFAULT_URL'] == 'https://example.invalid/v1/chat/completions'
            assert policy['thresholdRatio'] == 200000 / 250000
        else:
            assert 'RAX_DSH_PROVIDER_DEFAULT_URL' not in env
            assert policy == {'thresholdRatio': 250000 / 1048576}


@pytest.mark.parametrize('window', [65536, 65537, 98304, 131072, 131073, 250000, 1000000, 1048576])
def test_pressure_and_retention_stay_fixed_when_accounting_window_changes(monkeypatch, window):
    monkeypatch.setenv('RAX_DSH_CHAT_CONTEXT_TOKENS', str(window))
    monkeypatch.setenv('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS', '100')
    monkeypatch.delenv('RAX_DSH_CHAT_SUMMARY_TOKENS', raising=False)
    monkeypatch.delenv('RAX_DSH_CHAT_COMPACT_AT_TOKENS', raising=False)
    policy = chat_compaction()
    assert int(window * policy['thresholdRatio']) == 32768
    tail = policy.get('retainTokens', int(.16 * (window - 100)))
    assert tail == (65536 - 100) * 16 // 100
    assert policy['maxTokens'] == 100


@pytest.mark.parametrize('variable,value', [('RAX_DSH_CHAT_CONTEXT_TOKENS', '65535'),
    ('RAX_DSH_CHAT_CONTEXT_TOKENS', '1048577'), ('RAX_DSH_CHAT_CONTEXT_TOKENS', 'bad'),
    ('RAX_DSH_CHAT_SUMMARY_TOKENS', '0'), ('RAX_DSH_CHAT_SUMMARY_TOKENS', '8193')])
def test_reject_invalid_chat_accounting_and_summary_caps(monkeypatch, variable, value):
    monkeypatch.delenv('RAX_DSH_CHAT_CONTEXT_TOKENS', raising=False)
    monkeypatch.delenv('RAX_DSH_CHAT_SUMMARY_TOKENS', raising=False)
    monkeypatch.setenv('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS', '8192')
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match=variable):
        chat_compaction()


@pytest.mark.parametrize('window,threshold', [
    (65536, 7865), (250000, 15627), (250000, 200000), (250000, 229520),
    (1000000, 250000), (1048576, 250000), (1048576, 1028096),
])
def test_custom_chat_absolute_pressure_survives_native_floor(monkeypatch, window, threshold):
    monkeypatch.setenv('RAX_DSH_CHAT_CONTEXT_TOKENS', str(window))
    monkeypatch.setenv('RAX_DSH_CHAT_COMPACT_AT_TOKENS', str(threshold))
    monkeypatch.setenv('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS', 'provider-default')
    policy = chat_compaction()
    assert policy['retainTokens'] == 7864
    assert int(min(window * policy['thresholdRatio'], window - 16384 - policy['headroomTokens'])) == threshold


@pytest.mark.parametrize('output,threshold,bounds', [
    ('provider-default', '229521', (7865, 229520)),
    ('provider-default', '7864', (7865, 229520)),
    ('8192', 'not-an-integer', (9176, 237712)),
    ('24576', '221329', (6554, 221328)),
])
def test_custom_chat_rejects_unachievable_pressure(monkeypatch, output, threshold, bounds):
    monkeypatch.setenv('RAX_DSH_CHAT_CONTEXT_TOKENS', '250000')
    monkeypatch.setenv('RAX_DSH_CHAT_COMPACT_AT_TOKENS', threshold)
    monkeypatch.setenv('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS', output)
    with pytest.raises(ValueError, match=f'RAX_DSH_CHAT_COMPACT_AT_TOKENS must be an integer from {bounds[0]} to {bounds[1]}'):
        chat_compaction()


@pytest.mark.parametrize('value', ['1', '24576', '0', '-1', '24577', 'invalid', ''])
def test_custom_chat_output_override_bounds_and_provider_scope(tmp_path, monkeypatch, value):
    key = private_key(tmp_path)
    monkeypatch.setenv('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS', value)
    route, rows = Credential('openrouter', key_file=key).patches('fixture', 'high')
    assert rows[0]['config']['providers'][route]['models'][0]['maxTokens'] == 393216
    custom = Credential('custom-chat', key_file=key, base_url='https://example.invalid/v1')
    if value in ('1', '24576'):
        route, rows = custom.patches('fixture', 'high')
        reserved = rows[0]['config']['providers'][route]['models'][0]['maxTokens']
        assert reserved == int(value) and CHAT_CONTEXT - reserved - 4096 >= CHAT_CONTEXT * .5
    else:
        with pytest.raises(ValueError, match='RAX_DSH_CHAT_MAX_OUTPUT_TOKENS'):
            custom.patches('fixture', 'high')


@pytest.mark.parametrize('url', ['http://somewhere.invalid/v1', 'https://a:b@somewhere.invalid/v1',
                                  'https://somewhere.invalid/v1?k=unused', 'https://somewhere.invalid/#fragment'])
def test_custom_chat_requires_a_clean_https_url(tmp_path, url):
    with pytest.raises(ValueError, match='HTTPS base URL without embedded credentials'):
        Credential('custom-chat', key_file=private_key(tmp_path), base_url=url)


def test_custom_chat_launcher_requires_its_own_key(tmp_path):
    from services.controller.config import Configuration, Limits
    limits = Limits(4350, 1024, 1, 128, 1024, 2**20)
    config = Configuration(tmp_path/'trial', 'libero_goal_0', (0,), 0, 0, 'GPU-aaaa', limits, limits, limits,
                           benchmark='libero_pro', formal_eval_seed=1, formal_episodes=1,
                           observation_profile='rgb-only', external_perception=False, agent_cli='dsh',
                           agent_provider='custom-chat')
    operator = tmp_path/'operator.json'
    operator.write_text(json.dumps(asdict(config), default=str))
    # Only the general-purpose provider key has been given. It must never go to a custom URL.
    command = [sys.executable, '-m', 'harness.codex_cli.auto_research', '--config', operator,
               '--agent-model', 'synthetic', '--agent-binary', '/usr/bin/true', '--prepare-only',
               '--agent-base-url', 'https://model.invalid/v1', '--key-file', private_key(tmp_path)]
    result = subprocess.run(command, env={'HOME': str(tmp_path), 'PATH': os.defpath,
                                           'RAX_ARTIFACT_ROOT': str(tmp_path)},
                            capture_output=True, text=True)
    assert result.returncode and 'custom-chat requires a nonempty private key file' in result.stderr
    assert not (config.root/'agent-login.json').exists()


@pytest.mark.skipif(not shutil.which('bwrap'), reason='bubblewrap not available')
def test_empty_proc_runner_hides_credentials_below_readable_directory(tmp_path):
    workspace, sockets = tmp_path/'workspace', tmp_path/'sockets'
    workspace.mkdir()
    sockets.mkdir()
    private = workspace/'hidden-directory'
    private.mkdir()
    key = private_key(private)
    single = private_key(workspace)
    spec = {'bwrap': shutil.which('bwrap'), 'workspace': str(workspace), 'socket_directory': str(sockets),
            'empty_proc': True, 'hidden': [], 'private': [str(private), str(key), str(single)], 'reexposed': []}
    boundary = tmp_path/'boundary.json'
    boundary.write_text(json.dumps(spec))
    script = """
import os, pathlib, sys
assert not list(pathlib.Path('/proc').iterdir())
assert 'RAX_MODEL_KEY' not in os.environ
assert not pathlib.Path(sys.argv[1]).exists()
try:
    assert pathlib.Path(sys.argv[2]).read_bytes() == b''
except PermissionError:
    pass
pathlib.Path('output.txt').write_text('passed')
"""
    result = subprocess.run([sys.executable, '-I', dsh.HERE/'runner.py', boundary, '--',
                             '/usr/bin/python3', '-c', script, key, single], capture_output=True,
                            text=True, env={'PATH': os.defpath, 'RAX_MODEL_KEY': 'synthetic-only'})
    if result.returncode and any(s in result.stderr for s in ('No permissions to create new namespace',
                                                              'Creating new namespace failed')):
        pytest.skip(result.stderr)
    assert result.returncode == 0, result.stderr
    assert (workspace/'output.txt').read_text() == 'passed'


def test_native_file_tools_deny_private_key_and_symlinks_in_readable_workspace(tmp_path):
    try:
        install = dsh.installation(dsh.dsh_binary())
    except RuntimeError:
        pytest.skip('Optional DSH npm installation is unavailable')
    private = tmp_path/'private'
    private.mkdir()
    key = private_key(private)
    link = tmp_path/'link'
    link.symlink_to(key)
    public = tmp_path/'public.txt'
    public.write_text('public')
    boundary = tmp_path/'boundary.json'
    boundary.write_text(json.dumps({'file_read_roots': [str(tmp_path)], 'private': [str(private)]}))
    script = """
import { pathToFileURL } from 'node:url';
const {default: FileSystem} = await import(pathToFileURL(process.argv[1]).href);
const context = {reflect: {provide() {}}, sandboxPolicy: {defaultMode: 'workspace-write'}};
const fs = new FileSystem(context, {cwd: process.cwd(), diffBasisMaxBytes: 1024});
await fs.resolve('public.txt');
for (const path of process.argv.slice(2)) {
  try { await fs.resolve(path); }
  catch (error) { if (error.code === 'FS_SANDBOX_DENIED') continue; throw error; }
  throw new Error('A private path was visible');
}
"""
    subprocess.run([shutil.which('node'), '--input-type=module', '-e', script, dsh.HERE/'filesystem.mjs',
                    private, key, link], cwd=tmp_path, env={'PATH': os.defpath, 'RAX_DSH_INSTALL': str(install),
                        'RAX_DSH_BOUNDARY': str(boundary)}, check=True)


def test_account_mode_uses_native_store_and_high_effort_without_api_key(tmp_path):
    (tmp_path/'.credentials.yaml').write_text('fixture-native-store')
    (tmp_path/'.credentials.yaml').chmod(0o600)
    credential = Credential('deepseek-account', auth_home=tmp_path, key_file=tmp_path/'unused-default-api.key')
    route, rows = credential.patches('deepseek-flash', 'high')
    assert route == 'deepseek-account' and credential.environment() == {}
    assert credential.record()['key_file'] is None
    assert rows[0]['config']['reasoningEffort'] == 'high'
    assert {r['id'] for r in rows if r.get('disabled') is False} == {'credentials','authorization','deepseek-account'}
    assert rows[-1]['config']['path'] == str(tmp_path/'.credentials.yaml')
    assert 'fixture-native-store' not in json.dumps(rows)


def test_shell_profile_keeps_network_and_gpu_isolated(tmp_path):
    boundary = {'bwrap':'/usr/bin/bwrap','workspace':str(tmp_path),'socket_directory':str(tmp_path/'socket'),
                'hidden':[],'reexposed':[]}
    result = arguments(boundary, ['/bin/bash','-c','echo OK'])
    assert '--unshare-net' in result and '--unshare-pid' in result
    assert result[result.index('--dev')+1] == '/dev'
    assert result[-3:] == ['/bin/bash','-c','echo OK']
    with pytest.raises(ValueError, match='Missing sandbox command'):
        arguments(boundary, [])


def test_resume_identity_and_usage_keep_native_step_and_cache_semantics(tmp_path):
    dsh.capture_event(tmp_path, json.dumps({'type':'session','sessionId':'session-unique'}))
    native = {'type':'status','phase':'step_end','turn':1,'step':1,
              'usage':{'inputTokens':6454,'outputTokens':256,'totalTokens':6966,'cacheReadTokens':256}}
    dsh.capture_event(tmp_path, json.dumps(native))
    dsh.capture_event(tmp_path, json.dumps(native))  # Replayed projection must not double-charge.
    assert dsh.latest_session(tmp_path) == 'session-unique'
    usage = UsageReader().read(tmp_path)
    assert usage['token_usage']['input_tokens'] == 6710
    assert usage['token_usage']['cached_input_tokens'] == 256
    assert usage['token_usage']['total_tokens'] == 6966
    assert usage['agent_steps'] == 1 and usage['token_usage_complete']
    native.update(step=2)
    native.pop('usage')
    dsh.capture_event(tmp_path, json.dumps(native))
    assert UsageReader().read(tmp_path)['token_usage_complete'] is False


def test_incomplete_usage_record_and_non_events_are_ignored(tmp_path):
    (tmp_path/'usage.jsonl').write_text('{"session_id":')
    dsh.capture_event(tmp_path, '[]')
    dsh.capture_event(tmp_path, 'not-json')
    assert UsageReader().read(tmp_path)['token_usage'] is None


def test_truncated_turn_propagates_a_bounded_diagnostic(tmp_path):
    dsh.capture_event(tmp_path, json.dumps({'type': 'status', 'phase': 'turn_end', 'turn': 1,
        'reason': {'kind': 'max-tokens', 'detail': 'irrelevant' * 1000}}))
    assert dsh.last_error(tmp_path) == 'The model provider reported a token limit and truncated the response.'
    dsh.capture_event(tmp_path, json.dumps({'type': 'final', 'text': ''}))
    assert dsh.last_error(tmp_path) == 'The model provider reported a token limit and truncated the response.'


@pytest.mark.parametrize('reason', [{'kind': 'completed'}, {}, None, 'max-tokens'])
def test_completed_or_unrecognized_turn_reason_does_not_report_an_error(tmp_path, reason):
    dsh.capture_event(tmp_path, json.dumps({'type': 'status', 'phase': 'turn_end', 'turn': 1, 'reason': reason}))
    assert dsh.last_error(tmp_path) is None


def test_top_level_dsh_resume_only_includes_confirmed_driver_diagnostic(tmp_path):
    from harness.codex_cli.auto_research import RESUME_PROMPT
    assert dsh.resume_prompt(tmp_path, RESUME_PROMPT) == RESUME_PROMPT
    dsh.capture_event(tmp_path, json.dumps({'type': 'error', 'message': 'provider-supplied free text'}))
    assert dsh.resume_prompt(tmp_path, RESUME_PROMPT) == RESUME_PROMPT
    dsh.capture_event(tmp_path, json.dumps({'type': 'status', 'phase': 'turn_end', 'reason': {'kind': 'max-tokens'}}))
    assert dsh.resume_prompt(tmp_path, RESUME_PROMPT) == f'{RESUME_PROMPT} {dsh.TRUNCATED_RESPONSE}'


def test_frozen_dsh_package_carries_conversation_without_credentials(tmp_path):
    from services.transfer import pack
    home, workspace = tmp_path/'home', tmp_path/'workspace'
    workspace.mkdir()
    session = home/'sessions/workspace/native-id/session.v3.jsonl'
    session.parent.mkdir(parents=True)
    session.write_text('{"fixture":"native persisted conversation"}\n')
    (home/'.credentials.yaml').write_text('private-account-fixture')
    (home/'profiles').mkdir()
    (home/'profiles/operator.patch.yml').write_text('private-operator-fixture')
    package = tmp_path/'package'
    _, record = pack(package, workspace=workspace, parts=(), home=home,
        session_files=dsh.session_files(home, 'native-id'), home_files=dsh.HOME_FILES)
    assert record['session_files'] == ['sessions/workspace/native-id/session.v3.jsonl']
    assert record['home_files'] == []
    assert (package/'session'/record['session_files'][0]).read_text() == session.read_text()
    assert not (package/'session/.credentials.yaml').exists()


@pytest.mark.parametrize("effort", ["max", "xhigh"])
def test_reject_retired_study_effort(tmp_path, effort):
    custom = Credential("custom-chat", key_file=private_key(tmp_path), base_url="https://fixture.invalid")
    with pytest.raises(ValueError, match="high"):
        custom.patches("deepseek-v4.1-flash-1017", effort)
