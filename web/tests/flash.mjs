// Runs the shipped esptool-js writer with RAM in place of flash. Opens no ports.
//   KMINI_IMAGES=folder node --test web/tests/
// The folder holds kmini1.bin and kmini-1-esp8266.bin.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { inflateSync } from 'node:zlib';
import * as esptool from '../node_modules/esptool-js/bundle.js';
import { createLoader, Installation, IMAGES, FLASH_BYTES } from '../flash.js';

const folder = process.env.KMINI_IMAGES;
assert(folder, 'Set KMINI_IMAGES to the folder with kmini1.bin and kmini-1-esp8266.bin');
const images = Object.fromEntries(IMAGES.map(i => [i.name, readFileSync(join(folder, i.name))]));
const md5 = bytes => createHash('md5').update(bytes).digest('hex');
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const file = data => new Blob([data]);

test('release files and the fixed flash layout', () => {
  assert.equal(FLASH_BYTES, 0x400000);
  assert.deepEqual(IMAGES.map(i => i.address), [0x100000, 0]);
  assert(IMAGES[0].address + IMAGES[0].bytes <= 0x3fb000);
  assert(IMAGES[1].bytes < IMAGES[0].address);
  for (const image of IMAGES) {
    const data = images[image.name];
    assert.equal(data.length, image.bytes);
    assert.equal(sha(data), image.sha256);
    assert.equal(md5(data), image.md5);
  }
  assert.match(IMAGES[0].url, /^https:\/\/huggingface\.co\/Arkazzae\/KMINI-1\/resolve\/[0-9a-f]{40}\/kmini1\.bin$/);
});

function setup(t, config = {}) {
  const flash = Buffer.alloc(FLASH_BYTES, 0x57);
  const writes = [], phases = [], urls = [];
  let readCount = 0, reset = 0, closed = 0;
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    urls.push(String(url));
    assert.equal(options.credentials, 'omit');
    const name = url.pathname.split('/').pop();
    const data = Buffer.from(images[name]);
    if (config.corrupt === name) data[55] ^= 0x40;
    return new Response(data);
  });
  const loader = createLoader({ getInfo: () => ({}), readable: {} }, esptool);
  const chip = { CHIP_NAME: 'ESP8266', BOOTLOADER_FLASH_OFFSET: 0,
    SPI_MOSI_DLEN_OFFS: 0, SPI_MISO_DLEN_OFFS: 0,
    getChipDescription: async () => 'ESP8266EX', getCrystalFreq: async () => 26 };
  Object.assign(loader, {
    detectChip: async () => { loader.chip = chip; },
    runStub: async () => { loader.IS_STUB = true; },
    changeBaud: async () => {},
    detectFlashSize: async () => {
      assert.equal(chip.SPI_MOSI_DLEN_OFFS, null);
      return config.size ?? '4MB';
    },
    flashMd5sum: async (start, size) => md5(flash.subarray(start, start + size)),
    eraseFlash: async () => assert.fail('Full flash erase'),
    after: async action => { assert.equal(action, 'hard_reset'); reset++; },
  });
  loader.transport.disconnect = async () => { closed++; };
  // Only the stub's replies are emulated. The real library handles compression,
  // packet boundaries, read progress and the image headers.
  let start, end, pos, chunks;
  loader.checkCommand = async (_, op, packet) => {
    assert.equal(op, loader.ESP_READ_FLASH);
    const header = Buffer.from(packet);
    start = header.readUInt32LE(0);
    end = start + header.readUInt32LE(4);
    pos = start;
    readCount++;
    return 0;
  };
  loader.transport.write = async ack => assert.equal(Buffer.from(ack).readUInt32LE(), pos - start);
  loader.transport.read = async () => {
    if (pos === end) return new Uint8Array(config.noDigest ? 0 : 16);
    const part = Buffer.from(flash.subarray(pos, Math.min(end, pos + 4096)));
    if (config.badCopy && readCount === 33) part[0] ^= 1;
    if (config.badWrite && writes.length) part[0] ^= 1;
    pos += part.length;
    return part;
  };
  loader.flashDeflBegin = async (size, _, address) => {
    start = address;
    end = start + size;
    chunks = [];
    writes.push([address, size]);
  };
  loader.flashDeflBlock = async (data, seq) => {
    assert.equal(seq, chunks.length);
    chunks.push(data);
  };
  loader.flashDeflFinish = async () => {
    const data = inflateSync(Buffer.concat(chunks));
    assert.equal(data.length, end - start);
    flash.fill(255, start, Math.ceil(end / 4096) * 4096);
    flash.set(data, start);
  };
  const session = new Installation(loader, (phase, fraction) => {
    if (!fraction) phases.push(phase);
    if (fraction) assert(fraction <= 1);
    if (config.cancelOn === phase) session.cancel();
  });
  return { session, chip, flash, writes, phases, urls, counts: () => ({ reset, closed, readCount }) };
}

test('weights from Hugging Face, firmware from the page', async t => {
  const { session, urls } = setup(t);
  await session.inspect();
  assert.equal(urls[0], IMAGES[0].url);
  assert.equal(new URL(urls[1]).pathname.split('/').pop(), 'kmini-1-esp8266.bin');
  assert(urls[1].startsWith('file:'));
});

test('two matching reads, the saved file and consent come before any write', async t => {
  const { session, flash, writes, counts } = setup(t);
  assert.deepEqual(await session.inspect(), ['kmini1.bin', 'kmini-1-esp8266.bin']);
  await assert.rejects(session.install(true), { code: 'state' });
  const bytes = await session.backup();
  assert.equal(counts().readCount, 64);
  assert.equal(bytes.length, FLASH_BYTES);
  assert.deepEqual(Buffer.from(bytes), flash);
  await assert.rejects(session.checkSaved(file(bytes.subarray(5))), { code: 'saved' });
  await assert.rejects(session.checkSaved(file(Buffer.alloc(FLASH_BYTES))), { code: 'saved' });
  await assert.rejects(session.install(true), { code: 'state' });
  await session.checkSaved(file(bytes));
  await assert.rejects(session.install(false), { code: 'consent' });
  assert.equal(writes.length, 0);
  await session.install(true);
  assert.deepEqual(writes, [[0x100000, 2547200], [0, 280960]]);
  const expected = Buffer.from(bytes);
  for (const image of IMAGES) {
    expected.fill(255, image.address, Math.ceil((image.address + image.bytes) / 4096) * 4096);
    expected.set(images[image.name], image.address);
  }
  assert.deepEqual(flash, expected);
  await assert.rejects(session.install(true), { code: 'state' });
  await session.close();
  assert.equal(counts().reset, 1);
  assert.equal(counts().closed, 1);
});

test('current firmware is kept and only the weights are written', async t => {
  const { session, flash, writes } = setup(t);
  flash.set(images['kmini-1-esp8266.bin'], 0);
  assert.deepEqual(await session.inspect(), ['kmini1.bin']);
  await session.checkSaved(file(await session.backup()));
  await session.install(true);
  assert.deepEqual(writes, [[0x100000, 2547200]]);
});

test('a current board needs no backup and no write', async t => {
  const { session, flash, writes } = setup(t);
  for (const i of IMAGES) flash.set(images[i.name], i.address);
  assert.deepEqual(await session.inspect(), []);
  await assert.rejects(session.backup(), { code: 'state' });
  await assert.rejects(session.install(true), { code: 'state' });
  assert.equal(writes.length, 0);
});

for (const [label, config, overrides, code] of [
  ['ESP32', {}, { CHIP_NAME: 'ESP32-S3' }, 'chip'],
  ['ESP8285', {}, { getChipDescription: async () => 'ESP8285' }, 'chip'],
  ['a 40 MHz crystal', {}, { getCrystalFreq: async () => 40 }, 'crystal'],
  ['2 MiB', { size: '2MB' }, {}, 'size'],
  ['8 MiB', { size: '8MB' }, {}, 'size'],
  ['corrupt firmware', { corrupt: 'kmini-1-esp8266.bin' }, {}, 'integrity'],
  ['corrupt weights', { corrupt: 'kmini1.bin' }, {}, 'integrity'],
]) {
  test('refuse ' + label, async t => {
    const { chip, session, writes } = setup(t, config);
    Object.assign(chip, overrides);
    await assert.rejects(session.inspect(), { code });
    await assert.rejects(session.install(true));
    assert.equal(writes.length, 0);
  });
}

for (const [code, config] of [
  ['mismatch', { badCopy: true }], ['shortRead', { noDigest: true }], ['cancelled', { cancelOn: 'backup1' }],
]) {
  test('stop during the backup on ' + code, async t => {
    const { session, writes } = setup(t, config);
    await session.inspect();
    await assert.rejects(session.backup(), { code });
    await assert.rejects(session.install(true));
    assert.equal(writes.length, 0);
  });
}

for (const code of ['disconnected', 'changed', 'verify']) {
  test('fail closed on ' + code, async t => {
    const { session, flash, writes, counts } = setup(t, { badWrite: code === 'verify' });
    await session.inspect();
    await session.checkSaved(file(await session.backup()));
    if (code === 'changed') flash[0] ^= 1;
    if (code === 'disconnected') session.disconnected();
    await assert.rejects(session.install(true), { code });
    await session.close();
    if (code === 'verify') assert.equal(counts().reset, 0);
    else assert.equal(writes.length, 0);
  });
}
