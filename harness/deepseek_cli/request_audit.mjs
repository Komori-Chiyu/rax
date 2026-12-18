// Apply the selected custom-chat wire policy and audit what goes to the provider.
import { appendFileSync } from 'node:fs';
import { headersWaitAuthorization, recordHeadersDispatch, recordHeadersOutcome, withResponseHeadersTimeout } from './headers_wait.mjs';
import { gatewayRequest, gatewayOutcome } from './gateway_audit.mjs';

const original = globalThis.fetch;
const selected = process.env.RAX_DSH_PROVIDER_DEFAULT_URL;
const endpoint = selected ? new URL(selected) : null;
const home = process.env.DSH_HOME;
// Receipt changes affect only a later natural DSH process, never an in-flight retry.
const headersAuthorization = headersWaitAuthorization(home, process.argv, selected);
const limitFields = ['max_tokens', 'max_completion_tokens', 'max_output_tokens'];
function imageCount(value) {
  if (!value || typeof value !== 'object') return 0;
  if (Array.isArray(value)) return value.reduce((sum, item) => sum + imageCount(item), 0);
  if (['image_url', 'image', 'input_image'].includes(value.type)) return 1;
  // Anthropic images are nested inside tool_result.content; OpenAI uses message.content.
  return Object.values(value).reduce((sum, item) => sum + imageCount(item), 0);
}
globalThis.fetch = async function(input, init) {
  const url = String(input?.url ?? input);
  let effectiveBody, dispatches, gateway;
  if (endpoint && (init?.method ?? input?.method ?? 'GET').toUpperCase() === 'POST') {
    const destination = new URL(url);
    if (destination.origin === endpoint.origin && destination.pathname === endpoint.pathname) {
      const request = new Request(input instanceof Request ? input.clone() : input, init);
      try {
        effectiveBody = await request.json();
      } catch {
        throw new Error('Cannot decode the custom Chat Completions request');
      }
      if (!effectiveBody || typeof effectiveBody !== 'object' || Array.isArray(effectiveBody)) {
        throw new Error('Expected a custom Chat Completions request object');
      }
      if (effectiveBody.model === 'deepseek-v4.1-flash-1017') {
        const levels = [effectiveBody.reasoning_effort, effectiveBody.reasoning?.effort,
          effectiveBody.output_config?.effort];
        if (levels.some(level => level !== undefined && level !== 'high') ||
            effectiveBody.thinking?.type === 'disabled' || effectiveBody.reasoning?.enabled === false) {
          throw new Error('DeepSeek study requires high reasoning effort');
        }
        effectiveBody.reasoning_effort = 'high';
      }
      for (const field of limitFields) delete effectiveBody[field];
      const headers = new Headers(request.headers);
      headers.delete('content-length');
      init = { ...init, headers, body: JSON.stringify(effectiveBody) };
      gateway = gatewayRequest(url, effectiveBody.model);
      if (process.env.RAX_FAIR_CANDIDATE_CHECKPOINTS === '1') {
        const barrier = globalThis[Symbol.for('rax.dsh.candidate-before-wire')];
        if (!gateway || typeof barrier !== 'function') {
          process.stderr.write('RAX candidate checkpoint route or native plugin is unavailable\n');
          process.exit(76);
        }
        await barrier();
      }
      if (headersAuthorization && url === headersAuthorization.endpoint && effectiveBody.model === headersAuthorization.model) {
        // Node 24's built-in fetch initializes its global dispatcher lazily at new Request()
        // above, and reads symbol .1. A Request can carry a private custom dispatcher:
        // preserve that choice when its caller did not supply an explicit override.
        const delegate = init.dispatcher ?? (!(input instanceof Request) && globalThis[Symbol.for('undici.globalDispatcher.1')]);
        if (typeof delegate?.dispatch === 'function') {
          dispatches = [];
          init.dispatcher = withResponseHeadersTimeout(delegate, url, headersAuthorization.headers_timeout_ms,
            started => dispatches.push(recordHeadersDispatch(home, headersAuthorization, started)));
        }
      }
    }
  }
  if (process.env.RAX_DSH_AUDIT && /\/(chat\/completions|responses|messages)(\?|$)/.test(url)) {
    try {
      const body = effectiveBody ?? JSON.parse(init?.body ?? '{}');
      const messages = body.messages ?? body.input ?? [];
      const imageBlocks = imageCount(messages);
      appendFileSync(process.env.RAX_DSH_AUDIT, JSON.stringify({ at: Date.now()/1000,
        ...gateway, endpoint: url.split('?')[0], model: body.model, reasoning: body.reasoning,
        reasoning_effort: body.reasoning_effort, thinking: body.thinking, output_config: body.output_config,
        max_tokens: body.max_tokens ?? body.max_completion_tokens ?? body.max_output_tokens ?? (effectiveBody ? null : undefined),
        ...(effectiveBody ? {output_limit_mode: 'provider-default',
          output_limit_fields: limitFields.filter(field => Object.hasOwn(body, field))} : {}),
        tools: (body.tools ?? []).map(tool => tool.function?.name ?? tool.name), image_blocks: imageBlocks })+'\n', { mode: 0o600 });
    } catch { /* Observability must never change a provider request. */ }
  }
  if (!dispatches && !gateway) return Reflect.apply(original, this, [input, init]);
  try {
    const response = await Reflect.apply(original, this, [input, init]);
    if (dispatches) recordHeadersOutcome(home, headersAuthorization, dispatches, response);
    gatewayOutcome(gateway, response);
    return response;
  } catch (error) {
    if (dispatches) recordHeadersOutcome(home, headersAuthorization, dispatches, null, error);
    gatewayOutcome(gateway, null, error);
    throw error;
  }
};
