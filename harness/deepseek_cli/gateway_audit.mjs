// Passive outcome telemetry for the opt-in, paired LIBERO author campaign.
import { randomUUID } from 'node:crypto';
import { appendFileSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { knownTransportCode } from './headers_wait.mjs';

const endpoint = process.env.RAX_DSH_PROVIDER_DEFAULT_URL;
const model = 'deepseek-v4.1-flash-1017';
const home = process.env.DSH_HOME;
const enabled = process.env.RAX_FAIR_GATEWAY_AUDIT === '1' && home &&
  process.argv[2] === '--profile' && process.argv[3] === 'headless' && process.argv[4] === '--json';
const sidPattern = /^(?:session-)?[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/;

export function gatewayRequest(url, requestedModel) {
  if (!enabled || url !== endpoint || requestedModel !== model) return null;
  let sid = process.argv[5] === '--session-id' ? process.argv[6] : null;
  if (!sid) {
    try { sid = JSON.parse(readFileSync(join(home, 'rax-session.json'), 'utf8')).session_id; }
    catch { /* The native first-session event can precede its launcher copy. */ }
  }
  return { request_id: randomUUID(), ...(sidPattern.test(sid) ? { session_id: sid } : {}) };
}

export function gatewayOutcome(request, response, error) {
  if (!request) return;
  try {
    const outcome = response ? { http_status: response.redirected ? null : response.status,
      ...(response.redirected ? { redirected: true } : {}) } : { error_code: knownTransportCode(error) };
    appendFileSync(join(home, 'rax-gateway-http.jsonl'), JSON.stringify({
      ...request, at: Date.now() / 1000, ...outcome
    }) + '\n', { mode: 0o600 });
  } catch { /* Missing telemetry is an unconfirmed outcome; preserve original behavior. */ }
}
