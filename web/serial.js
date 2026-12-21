// Web Serial for the KMINI-1 firmware's line protocol. Sends only !INFO and request lines.
const encoder = new TextEncoder();
const READY = 'KMINI READY';
export const MAX_OPTIONS = 32;
const MAX_LINE = 1023;
const error = code => Object.assign(new Error(code), { code });

// One line: request|option|option... The firmware reads the letters a to z and digits.
export function frame(request, options) {
  if (!Array.isArray(options) || !options.length || options.length > MAX_OPTIONS) throw error('input');
  const fields = [request, ...options].map(value => {
    if (typeof value !== 'string' || /[|\r\n\0]/.test(value)) throw error('input');
    const text = value.trim();
    if (!/[A-Za-z0-9]/.test(text)) throw error('input');
    return text;
  });
  const line = fields.join('|');
  if (encoder.encode(line).length > MAX_LINE) throw error('long');
  return line + '\n';
}

export function result(line, n) {
  let obj;
  try { obj = JSON.parse(line); } catch { throw error('response'); }
  if (obj && typeof obj === 'object' && 'error' in obj) throw error(obj.error === -3 ? 'input' : 'response');
  const { best, act, none, probs, us } = obj ?? {};
  const unit = v => Number.isFinite(v) && v >= 0 && v <= 1;
  if (!Number.isInteger(best) || best < 0 || best >= n || (act !== 0 && act !== 1) || !unit(none) ||
      !Array.isArray(probs) || probs.length !== n || !probs.every(unit) ||
      Math.abs(probs.reduce((sum, v) => sum + v, none) - 1) > 0.0001 ||
      !Number.isSafeInteger(us) || us <= 0 ||
      ['reads', 'bytes', 'heap', 'stack'].some(k => k in obj && (!Number.isSafeInteger(obj[k]) || obj[k] < 0))) {
    throw error('response');
  }
  return obj;
}

// One reader for the lifetime of a port. A timed-out request ends the
// session because the firmware sends no request IDs.
class Session {
  ready = false;
  partial = '';
  pending = null;

  constructor(onLoss) {
    this.onLoss = onLoss;
    this.lost = () => this.stop(error('disconnected'));
  }

  check() {
    if (this.reason) throw this.reason;
  }

  async open(port) {
    this.check();
    this.port = port;
    port.addEventListener('disconnect', this.lost);
    this.opening = port.open({ baudRate: 115200, dataBits: 8, stopBits: 1, parity: 'none',
      flowControl: 'none', bufferSize: 4096 });
    await this.opening;
    this.check();
    if (port.setSignals) await port.setSignals({ dataTerminalReady: false, requestToSend: false });
    this.check();
    this.reader = port.readable.getReader();
    this.writer = port.writable.getWriter();
    this.readLoop();
    // Opening the port can restart the board. Discard its boot text and any
    // early READY, then require a fresh reply to the probe.
    await this.wait(5000);
    this.partial = '';
    const info = await this.wait(10000, '!INFO\n');
    this.check();
    this.ready = true;
    return info;
  }

  async readLoop() {
    const decoder = new TextDecoder();
    try {
      while (!this.reason) {
        const { done, value } = await this.reader.read();
        if (done) break;
        if (this.reason || this.pending?.boot) continue;
        const lines = (this.partial + decoder.decode(value, { stream: true })).split('\n');
        this.partial = lines.pop();
        if (this.partial.length > 4096) return this.stop(error('response'));
        for (const raw of lines) {
          if (this.reason) return;
          const line = raw.replace(/\r$/, '');
          if (!line) continue;
          if (line.length > 4096) return this.stop(error('response'));
          if (/^(KMINI ERROR|ERROR )/.test(line)) return this.stop(error('init'));
          if (!this.ready) {
            if (line === READY) this.pending?.finish(line);
          } else if (line === READY || /wdt reset|Exception \(|^KMINI-1 |^MODEL OK/.test(line)) {
            return this.stop(error('reset'));
          } else if (this.pending) {
            this.pending.finish(line);
          }
        }
      }
    } catch { /* unplug, stream error or cancellation */ }
    if (!this.reason) this.lost();
  }

  wait(ms, wire) {
    this.check();
    if (this.pending) throw error('busy');
    return new Promise((resolve, reject) => {
      const finish = (line, problem) => {
        if (this.pending?.finish !== finish) return;
        this.pending = null;
        clearTimeout(timer);
        if (problem) reject(problem);
        else resolve(line);
      };
      const timer = setTimeout(() => {
        if (!wire) finish();
        else this.stop(error(this.ready ? 'timeout' : 'firmware'));
      }, ms);
      this.pending = { finish, boot: !wire };
      if (wire) this.writer.write(encoder.encode(wire)).catch(this.lost);
    });
  }

  stop(reason) {
    if (!this.closing) {
      this.reason = reason;
      const notify = this.ready && reason.code !== 'cancelled';
      this.ready = false;
      this.cancelPicker?.(reason);
      this.pending?.finish(null, reason);
      this.port?.removeEventListener('disconnect', this.lost);
      this.closing = this.close().then(() => this.onLoss(notify ? reason : null));
    }
    return this.closing;
  }

  async close() {
    if (!this.opening) return;
    try { await this.opening; } catch { return; }
    await Promise.allSettled([this.reader?.cancel(), this.writer?.abort()]);
    this.reader?.releaseLock();
    this.writer?.releaseLock();
    try { await this.port.close(); } catch { /* a removed device may already be closed */ }
  }
}

export class Board {
  #session = null;
  #notify;

  constructor(onUnexpectedDisconnect) {
    this.#notify = onUnexpectedDisconnect;
  }

  get connected() { return this.#session?.ready === true; }

  async connect() {
    if (this.#session) throw error('busy');
    const serial = globalThis.navigator?.serial;
    if (!serial?.requestPort) throw error('unsupported');
    const session = this.#session = new Session(problem => {
      if (this.#session === session) this.#session = null;
      if (problem) this.#notify?.(problem);
    });
    try {
      // No await before requestPort: keep the click's user activation. A browser
      // chooser cannot be closed from JS, so a port picked after a stop stays unopened.
      const port = await new Promise((resolve, reject) => {
        session.cancelPicker = reject;
        serial.requestPort().then(resolve, reject);
      });
      session.cancelPicker = null;
      return await session.open(port);
    } catch (cause) {
      const code = ['SecurityError', 'NotAllowedError'].includes(cause.name) ? 'denied' :
        !session.port && ['NotFoundError', 'AbortError'].includes(cause.name) ? 'cancelled' : 'open';
      const problem = session.reason ?? error(code);
      await session.stop(problem);
      throw problem;
    }
  }

  async run(request, options) {
    const session = this.#session;
    if (!session?.ready) throw error('disconnected');
    const wire = frame(request, options);
    try {
      const line = await session.wait(60000, wire);
      session.check();
      return result(line, options.length);
    } catch (problem) {
      if (!['input', 'busy'].includes(problem.code)) await session.stop(problem);
      throw problem;
    }
  }

  async disconnect() {
    await this.#session?.stop(error('cancelled'));
  }
}
