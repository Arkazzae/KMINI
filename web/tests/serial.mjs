// The KMINI-1 line protocol against a fake serial port. Opens no ports.
import test from 'node:test';
import assert from 'node:assert/strict';
import { Board, frame, result } from '../serial.js';

const utf8 = new TextEncoder();
const turn = () => new Promise(resolve => setImmediate(resolve));
const reply = { best: 0, act: 1, none: 0.029336, probs: [0.835922, 0.131106, 0.001346, 0.00229],
  us: 840123, reads: 2244, bytes: 1951260, heap: 16952, stack: 1536 };
const options = ['Lower the temperature', 'Raise the temperature', 'Turn on the lights', 'Set a timer'];

class Port extends EventTarget {
  sent = [];
  closed = 0;
  answer = JSON.stringify(reply);
  async open(config) {
    assert.equal(config.baudRate, 115200);
    this.readable = new ReadableStream({ start: controller => { this.rx = controller; } });
    this.writable = new WritableStream({
      write: bytes => {
        const line = new TextDecoder().decode(bytes);
        this.sent.push(line);
        if (line === '!INFO\n') this.send('KMINI READY\r\n');
        else if (this.answer) this.send(this.answer + '\r\n');
      },
    });
  }
  async setSignals(signals) {
    assert.deepEqual(signals, { dataTerminalReady: false, requestToSend: false });
    this.send('\r\nKMINI-1 cpu=160 flash=4194304 heap=16952 workspace=32688\r\nMODEL OK bytes=2547200\r\nKMINI READY\r\n');
  }
  send(text) {
    for (let i = 0; i < text.length; i += 13) this.rx.enqueue(utf8.encode(text.slice(i, i + 13)));
  }
  async close() {
    assert.equal(this.readable.locked || this.writable.locked, false);
    this.closed++;
  }
}

function setup(t) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const port = new Port();
  const losses = [];
  const board = new Board(e => losses.push(e.code));
  const old = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { serial: { requestPort: async () => port } } });
  t.after(async () => {
    await board.disconnect();
    if (old) Object.defineProperty(globalThis, 'navigator', old);
    else delete globalThis.navigator;
  });
  async function connect() {
    const pending = board.connect();
    await turn();
    t.mock.timers.tick(5000);
    assert.equal(await pending, 'KMINI READY');
    assert.equal(port.sent[0], '!INFO\n');
    assert.equal(board.connected, true);
  }
  return { port, board, losses, connect };
}

test('frames follow the firmware limits', () => {
  assert.equal(frame(' turn the heating down a bit ', options),
    'turn the heating down a bit|Lower the temperature|Raise the temperature|Turn on the lights|Set a timer\n');
  for (const bad of [[], Array(33).fill('x'), ['a|b'], ['line\nbreak'], ['...']]) {
    assert.throws(() => frame('hello', bad), { code: 'input' });
  }
  assert.throws(() => frame('!!!', ['ok']), { code: 'input' });
  assert.equal(frame('x', Array(32).fill('y')).split('|').length, 33);
  assert.throws(() => frame('x'.repeat(1000), ['a'.repeat(30)]), { code: 'long' });
});

test('answers are checked before they are shown', () => {
  assert.deepEqual(result(JSON.stringify(reply), 4), reply);
  assert.throws(() => result('{"error":-3}', 4), { code: 'input' });
  assert.throws(() => result('{"error":-2}', 4), { code: 'response' });
  for (const change of [{ best: 4 }, { act: 2 }, { probs: [1, 0, 0] }, { none: 0.5 }, { us: 0 }, { heap: -1 }]) {
    assert.throws(() => result(JSON.stringify({ ...reply, ...change }), 4), { code: 'response' });
  }
  assert.throws(() => result('KMINI READY', 4), { code: 'response' });
});

test('connect, ask, refuse bad input without dropping the board', async t => {
  const { board, port, connect } = setup(t);
  await connect();
  await assert.rejects(board.connect(), { code: 'busy' });
  assert.deepEqual(await board.run('turn the heating down a bit', options), reply);
  assert.equal(port.sent[1], frame('turn the heating down a bit', options));
  port.answer = '{"error":-3}';
  await assert.rejects(board.run('hi', ['there']), { code: 'input' });
  assert.equal(board.connected, true);
  await assert.rejects(board.run('hi', []), { code: 'input' });
  assert.equal(board.connected, true);
});

test('a restart or a timeout ends the session', async t => {
  const { board, port, losses, connect } = setup(t);
  await connect();
  port.answer = 'KMINI READY';
  await assert.rejects(board.run('hi', ['there']), { code: 'reset' });
  assert.equal(board.connected, false);
  await turn();
  assert.deepEqual(losses, ['reset']);
  assert.equal(port.closed, 1);
});

test('a board without KMINI-1 is not accepted', async t => {
  const { board, port } = setup(t);
  port.setSignals = async () => {};
  port.send = () => {};
  const pending = board.connect();
  await turn();
  t.mock.timers.tick(5000);
  await turn();
  t.mock.timers.tick(10000);
  await assert.rejects(pending, { code: 'firmware' });
  assert.equal(board.connected, false);
});
