"""Native DSH provider configuration; credentials stay outside experiment records."""
import math
import os
from pathlib import Path
from urllib.parse import urlsplit

from harness.backends import PROVIDERS as BACKEND_PROVIDERS
from harness.claude_cli.login import private_text

PROVIDERS = BACKEND_PROVIDERS['dsh']
MODEL = 'deepseek/deepseek-v4.1-flash-1017'
# Client limits for an operator-selected compatible server.
CHAT_CONTEXT = 65536
CHAT_OUTPUT = 8192
CHAT_COMPACT_AT = 32768


def _token_setting(variable, default, minimum, maximum):
    try:
        tokens = int(os.environ.get(variable, default))
    except ValueError:
        tokens = minimum - 1
    if not minimum <= tokens <= maximum:
        raise ValueError(f'{variable} must be an integer from {minimum} to {maximum}')
    return tokens


def chat_context_limit():
    return _token_setting('RAX_DSH_CHAT_CONTEXT_TOKENS', CHAT_CONTEXT, CHAT_CONTEXT, 1048576)


def provider_default_output():
    return os.environ.get('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS') == 'provider-default'


def chat_output_limit():
    if provider_default_output():
        # The native compactor and pi-ai catalog require a numeric reservation.
        # The trusted fetch transport omits all output-limit fields in this mode.
        return 16384
    return _token_setting('RAX_DSH_CHAT_MAX_OUTPUT_TOKENS', CHAT_OUTPUT, 1, 24576)


def chat_compaction():
    context, output = chat_context_limit(), chat_output_limit()
    summary = _token_setting('RAX_DSH_CHAT_SUMMARY_TOKENS', min(4096, output), 1, output)
    headroom = 4096
    retain = (CHAT_CONTEXT - output) * 16 // 100
    threshold = _token_setting('RAX_DSH_CHAT_COMPACT_AT_TOKENS', CHAT_COMPACT_AT,
                               retain + 1, context - output - headroom)
    ratio = threshold / context
    # DSH floors window * ratio. Preserve the threshold even if the division rounded down.
    if context * ratio < threshold:
        ratio = math.nextafter(ratio, 1)
    policy = {'thresholdRatio': ratio, 'headroomTokens': headroom, 'maxTokens': summary}
    if context != CHAT_CONTEXT or threshold != CHAT_COMPACT_AT:
        policy['retainTokens'] = retain
    return policy


class Credential:
    def __init__(self, provider, *, key_file=None, auth_home=None, base_url=None):
        if provider not in PROVIDERS:
            raise ValueError(f'Unknown DSH provider {provider!r}')
        self.provider = provider
        self.key_file = Path(key_file).resolve() if key_file and provider != 'deepseek-account' else None
        self.auth_home = Path(auth_home).resolve() if auth_home else None
        self.base_url = base_url
        if provider == 'deepseek-account':
            if not self.auth_home:
                raise ValueError('deepseek-account requires a dedicated --agent-auth-home')
            self.credentials_file = self.auth_home/'.credentials.yaml'
            private_text(self.credentials_file)  # Check owner/mode without publishing contents.
        else:
            if not self.key_file or not private_text(self.key_file).strip():
                raise ValueError(f'{provider} requires a nonempty private key file')
        if provider in ('custom', 'custom-chat'):
            parsed = urlsplit(base_url or '')
            schemes = ('https',) if provider == 'custom-chat' else ('http', 'https')
            if parsed.scheme not in schemes or not parsed.hostname or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
                scheme = 'HTTPS' if provider == 'custom-chat' else 'HTTP(S)'
                raise ValueError(f'{provider} needs an {scheme} base URL without embedded credentials')

    def record(self):
        return {'provider': self.provider, 'key_file': str(self.key_file) if self.key_file else None,
                'auth_home': str(self.auth_home) if self.auth_home else None, 'base_url': self.base_url}

    def environment(self):
        return {} if self.provider == 'deepseek-account' else {'RAX_MODEL_KEY': private_text(self.key_file).strip()}

    def patches(self, model, effort):
        if effort != 'high':
            raise ValueError('DeepSeek study requires high reasoning effort')
        if self.provider == 'custom':
            return 'rax-private', [{'insert': [{'id': 'rax-private',
                'name': str(Path(__file__).with_name('private_provider.mjs')),
                'config': {'baseURL': self.base_url, 'thinking': 'enabled', 'reasoningEffort': effort}}]}]
        if self.provider in ('openrouter', 'custom-chat'):
            route = 'rax-model'
            custom_chat = self.provider == 'custom-chat'
            provider = {'api': 'openai-completions',
                'baseURL': self.base_url if custom_chat else 'https://openrouter.ai/api/v1',
                'apiKeyEnv': 'RAX_MODEL_KEY', 'reasoning': effort,
                'models': [{'id': model, 'name': model, 'contextWindow': chat_context_limit() if custom_chat else 1048576,
                            'maxTokens': chat_output_limit() if custom_chat else 393216, 'input': ['text', 'image'],
                            'reasoningEfforts': {'high': 'high'}}]}
            if custom_chat:
                provider['compat'] = {'thinkingFormat': 'deepseek', 'maxTokensField': 'max_tokens',
                                      'supportsReasoningEffort': True, 'supportsDeveloperRole': False,
                                      'supportsStore': False}
            return route, [{'id': 'llm-pi-ai', 'config': {'providers': {route: provider}}}]
        route = 'deepseek-account' if self.provider == 'deepseek-account' else 'deepseek-official'
        # Filled from the native adapter's schema, not an emulated account token.
        rows = [{'id': 'llm-deepseek-account' if self.provider == 'deepseek-account' else 'llm-deepseek',
                 'config': {'thinking': 'enabled', 'reasoningEffort': effort,
                            **({'apiKeyEnv': 'RAX_MODEL_KEY'} if self.provider == 'deepseek-api' else {})}}]
        if self.provider == 'deepseek-account':
            rows += [{'id': key, 'disabled': False} for key in ('credentials', 'authorization', 'deepseek-account')]
            rows += [{'id': 'credentials', 'config': {'path': str(self.credentials_file)}}]
        return route, rows
