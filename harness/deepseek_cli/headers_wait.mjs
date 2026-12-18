// A per-request Undici option for a previously authorized native fair-study resume.
import { createHash, randomUUID } from 'node:crypto';
import { appendFileSync, existsSync, lstatSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';

const baseURL = (process.env.RAX_DSH_PROVIDER_DEFAULT_URL || '').replace(/\/chat\/completions$/, '');
const model = 'deepseek-v4.1-flash-1017';
const headersMs = 600000;
const sidPattern = /^(?:session-)?[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/;
const conditionPattern = /^(libero_(?:goal|spatial|object|10)_[0-9])_(?:object|task|swap)$/;
const digest = buffer => createHash('sha256').update(buffer).digest('hex');

function operatorFile(path) {
  const stat = lstatSync(path);
  if (!stat.isFile() || stat.mode & 0o022 || stat.size > 1024 * 1024 || realpathSync(path) !== path) {
    throw new Error('Invalid operator receipt');
  }
  const bytes = readFileSync(path);
  return { value: JSON.parse(bytes), sha: digest(bytes) };
}

function matchesStartup(startup) {
  // agent_host is the direct parent of Node. The trusted launcher wrote the startup
  // receipt before creating that supervisor. No environment or command line is read.
  const stat = readFileSync(`/proc/${process.ppid}/stat`, 'utf8');
  const fields = stat.slice(stat.lastIndexOf(')') + 2).split(' ');
  return Number(fields[1]) === startup.pid && Number.isSafeInteger(startup.boot_ticks)
    && startup.boot_ticks > 0 && Number(fields[19]) + 1 >= startup.boot_ticks
    && readFileSync('/proc/sys/kernel/random/boot_id', 'utf8').trim() === startup.boot_id;
}

export function headersWaitAuthorization(home, argv, selected) {
  const sid = argv[6];
  if (selected !== baseURL + '/chat/completions' || !home || argv[2] !== '--profile'
      || argv[3] !== 'headless' || argv[4] !== '--json' || argv[5] !== '--session-id'
      || !sidPattern.test(sid)) return null;
  try {
    // Resolve runtime's operator-owned symlink before computing canonical receipt paths.
    home = realpathSync(home);
    const run = dirname(home);
    if (basename(home) !== 'dsh-home' || basename(dirname(run)) !== 'auto-research') return null;
    const headersOnly = existsSync(join(home, 'rax-fair-headers-startup.json'));
    const startup = operatorFile(join(home, headersOnly ? 'rax-fair-headers-startup.json' : 'rax-stream-idle-startup.json')).value;
    if (startup.schema !== 1 || startup.run_root !== run || startup.session_id !== sid || !matchesStartup(startup)) return null;
    if (headersOnly && !/^[a-f0-9]{64}$/.test(startup.native_terminal_sha256)) return null;
    const proof = operatorFile(headersOnly ? join(home, 'rax-fair-headers-evidence', startup.native_terminal_sha256 + '.json')
                                          : join(home, 'rax-fair-idle-evidence.json'));
    const evidence = proof.value;
    const matchesCondition = conditionPattern.exec(evidence.condition);
    if (!matchesCondition || matchesCondition[1] !== evidence.task || evidence.schema !== 1
        || evidence.run_root !== run || evidence.session_id !== sid || evidence.model !== model
        || evidence.endpoint !== baseURL
        || evidence.wire_output_limit !== 'provider-default' || !Array.isArray(evidence.wire_output_fields)
        || evidence.wire_output_fields.length !== 0 || !evidence.failure_evidence) return null;
    const folder = join(dirname(dirname(run)), 'fair-campaign', 'conditions', evidence.condition);
    const approval = operatorFile(join(folder, headersOnly ? 'response-headers-transport-authorization.json'
                                                         : 'response-headers-authorization.json'));
    const marker = approval.value;
    if (marker.schema !== 1 || marker.condition !== evidence.condition || marker.run_root !== run
        || marker.session_id !== sid || marker.headers_timeout_ms !== headersMs) return null;
    const entry = operatorFile(join(folder, 'session.json')).value;
    const profile = operatorFile(join(home, 'profiles/headless/cordis.patch.yml'));
    const route = profile.value.find(row => row.id === 'llm-pi-ai')?.config?.providers?.['rax-model'];
    if (entry.id !== evidence.condition || entry.session !== run || entry.config_sha256 !== evidence.config_sha256
        || operatorFile(join(home, 'rax-session.json')).value.session_id !== sid
        || startup.profile_sha256 !== profile.sha || route?.api !== 'openai-completions'
        || route.baseURL !== baseURL || route.models?.[0]?.id !== model) return null;
    if (headersOnly) {
      const study = dirname(dirname(folder));
      const policy = operatorFile(join(study, 'response-headers-policy.json'));
      if (startup.authorization_sha256 !== approval.sha || startup.transport_evidence_sha256 !== proof.sha
          || evidence.failure_evidence.source !== 'native_transport_turn_end'
          || evidence.failure_evidence.terminal_sha256 !== startup.native_terminal_sha256
          || marker.policy_sha256 !== policy.sha || policy.value.activation !== 'same_conversation_natural_resume'
          || policy.value.model !== model || policy.value.endpoint !== selected || policy.value.headers_timeout_ms !== headersMs
          || marker.manifest_sha256 !== policy.value.manifest_sha256 || marker.config_sha256 !== entry.config_sha256
          || digest(readFileSync(join(study, 'manifest.json'))) !== marker.manifest_sha256
          || (route.streamIdleTimeoutMs ?? 300000) !== 300000) return null;
      // A saved pointer cannot enable a second Node child for the same native terminal.
      // Only an actual new terminal failure can authorize that child's subsequent retry.
      writeFileSync(join(home, 'rax-fair-headers-evidence', startup.native_terminal_sha256 + '.started.json'),
        JSON.stringify({ pid: process.pid, session_id: sid, at: Date.now() / 1000 }) + '\n', { flag: 'wx', mode: 0o600 });
    } else {
      const auth = operatorFile(join(home, 'rax-stream-idle-authorization.json'));
      if (evidence.previous_idle_ms !== 300000 || evidence.idle_ms !== headersMs || marker.idle_evidence_sha256 !== proof.sha
          || auth.value.fair_receipt !== 'rax-fair-idle-evidence.json' || auth.value.receipt_sha256 !== proof.sha
          || startup.authorization_sha256 !== auth.sha || route.streamIdleTimeoutMs !== headersMs) return null;
    }
    return Object.freeze({ endpoint: selected, model, headers_timeout_ms: headersMs,
      run_root: run, session_id: sid, condition: evidence.condition,
      ...(headersOnly ? { authorization_source: 'native_transport_turn_end', transport_evidence_sha256: proof.sha }
                      : { idle_evidence_sha256: proof.sha }),
      authorization_sha256: approval.sha, profile_sha256: profile.sha });
  } catch {
    // A missing, partial, inaccessible or mismatched receipt leaves native fetch untouched.
    return null;
  }
}

export function withResponseHeadersTimeout(dispatcher, endpoint, milliseconds, onDispatch) {
  const url = new URL(endpoint);
  return {
    get isMockActive() { return dispatcher.isMockActive; },
    dispatch(options, handler) {
      if (options.origin !== url.origin || options.path !== url.pathname + url.search || options.method !== 'POST') {
        return dispatcher.dispatch(options, handler);
      }
      const started = performance.now();
      const accepted = dispatcher.dispatch({ ...options, headersTimeout: milliseconds }, handler);
      // A false return is Undici backpressure. The delegate still accepted the request.
      try { onDispatch?.(started); } catch { /* An audit failure must never cause a duplicate POST. */ }
      return accepted;
    }
  };
}

export function recordHeadersDispatch(home, authorization, started) {
  const dispatch_id = randomUUID();
  appendFileSync(join(home, 'rax-headers-dispatch.jsonl'), JSON.stringify({
    event: 'headers_timeout_dispatched', at: Date.now() / 1000, pid: process.pid, dispatch_id, ...authorization
  }) + '\n', { mode: 0o600 });
  return { dispatch_id, started };
}

const transportCodes = new Set([
  'UND_ERR_HEADERS_TIMEOUT', 'UND_ERR_CONNECT_TIMEOUT', 'UND_ERR_SOCKET', 'UND_ERR_ABORTED',
  'UND_ERR_HEADERS_OVERFLOW', 'UND_ERR_DESTROYED', 'UND_ERR_CLOSED', 'UND_ERR_RES_EXCEEDED_MAX_SIZE',
  'ECONNRESET', 'ECONNREFUSED', 'ENETUNREACH', 'EHOSTUNREACH', 'EAI_AGAIN', 'ENOTFOUND',
  'ETIMEDOUT', 'EPIPE', 'ABORT_ERR', 'CERT_HAS_EXPIRED', 'ERR_TLS_CERT_ALTNAME_INVALID',
  'UNABLE_TO_VERIFY_LEAF_SIGNATURE', 'DEPTH_ZERO_SELF_SIGNED_CERT'
]);

export function knownTransportCode(error) {
  for (let depth = 0; error && depth < 4; depth++, error = error.cause) {
    if (transportCodes.has(error.code)) return error.code;
    if (error instanceof DOMException && error.name === 'AbortError') return 'ABORT_ERR';
    if (error instanceof DOMException && error.name === 'TimeoutError') return 'TIMEOUT_ERR';
  }
  return null;
}

// Settle at the native fetch promise boundary. Reading an SSE body (or its later
// failure) belongs to the caller and cannot affect the recorded header arrival.
export function recordHeadersOutcome(home, authorization, dispatches, response, error) {
  const finished = performance.now();
  try {
    if (!dispatches.length) return;
    const outcome = response ? { event: 'headers_received', http_status: response.status,
      ...(response.redirected ? { redirected: true } : {}) }
      : { event: 'headers_fetch_failed', error_code: knownTransportCode(error) };
    const common = { at: Date.now() / 1000, pid: process.pid, session_id: authorization.session_id, ...outcome };
    const lines = dispatches.map(({ dispatch_id, started }) => JSON.stringify({
      ...common, dispatch_id, elapsed_ms: Math.round(finished - started)
    }));
    appendFileSync(join(home, 'rax-headers-outcomes.jsonl'), lines.join('\n') + '\n', { mode: 0o600 });
  } catch { /* Preserve the original Response or rejected error on audit failure. */ }
}
