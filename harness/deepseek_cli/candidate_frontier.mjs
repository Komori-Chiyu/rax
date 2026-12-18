// Private native pre-dispatch barrier for paired LIBERO author sessions.
import { createConnection } from 'node:net';

export const beforeWire = Symbol.for('rax.dsh.candidate-before-wire');
export const inject = ['sessions'];

function barrier(params) {
  return new Promise((resolve, reject) => {
    const stream = createConnection(process.env.RAX_MCP_SOCKET);
    let received = '';
    stream.on('error', reject);
    stream.setEncoding('utf8');
    stream.on('connect', () => stream.write(JSON.stringify({
      jsonrpc: '2.0', id: 'native', method: 'rax/native-candidate-frontier', params
    }) + '\n'));
    stream.on('data', data => {
      received += data;
      if (received.length > 1024) stream.destroy(new Error('Invalid checkpoint acknowledgement'));
      else if (received.includes('\n')) {
        try { resolve(JSON.parse(received).result); } catch (error) { reject(error); }
        stream.destroy();
      }
    });
    stream.on('close', () => reject(new Error('Checkpoint connection closed')));
  });
}

export function apply(ctx) {
  let active;
  let toolResult = false;
  ctx.on('session/event', (session, event) => {
    active = session;
    if (event.type === 'tool/result') toolResult = true;
  });
  const check = async frontier => {
    let phase = 'native session';
    try {
      if (!active) throw new Error('Missing live session');
      phase = 'native journal flush';
      await ctx.sessions.flush(active);
      phase = 'frontend acknowledgement';
      const params = { sid: active.id, event_count: active.seq, phase: frontier };
      let result;
      do {
        result = await barrier(params);
        if (result === 'drain') await new Promise(resolve => setTimeout(resolve, 500));
      } while (result === 'drain');
      if (result === 'allow') return;
      // Fail before fetch, including before the SDK can retry this POST. The host owns the receipt.
      process.exit(result === 'handoff' ? 75 : 76);
    } catch {
      process.stderr.write('RAX candidate checkpoint failed at ' + phase + '\n');
      process.exit(76);
    }
  };
  // Native automatic compaction can make a model call inside the pre-step waterfall.
  // Preserve tool delivery before calling the remaining pre-step plugins, including compaction.
  ctx.on('agent/pre-step', async (_position, next) => {
    if (toolResult) {
      toolResult = false;
      await check('between_steps');
    }
    return next();
  }, { prepend: true });
  globalThis[beforeWire] = () => check('before_wire');
  ctx.effect(() => () => { delete globalThis[beforeWire]; });
}
