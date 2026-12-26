// The only supported layout is the released KMINI-1 image pair on an ESP8266EX with 4 MiB of
// flash. Never accept URLs, offsets or erase options from the caller or from query strings.
export const FLASH_BYTES = 0x400000;
export const WEIGHTS_URL = 'https://huggingface.co/Arkazzae/KMINI-1/resolve/a2759a072c22fec7d1f18753091b19ad525b44cb/kmini1.bin';
export const IMAGES = Object.freeze([
  Object.freeze({
    name: 'kmini1.bin', url: WEIGHTS_URL, address: 0x100000, bytes: 2547200,
    sha256: 'bfa6720c6f5c29d0b5eed6df822804adea481303a696822587ade4bbe53e4c1c',
    md5: 'b6f40e168ac0ff513c52829c568eba5e',
  }),
  Object.freeze({
    name: 'kmini-1-esp8266.bin', url: 'kmini-1-esp8266.bin', address: 0, bytes: 280960,
    sha256: '4d980de8598ca2ef5e1c4b12505d365d7422674644e18fcf03a16e0647e10733',
    md5: 'b91f5966f4119ce84ac7e98b03d7980c',
  }),
]);

function ensure(condition, code) {
  if (!condition) throw Object.assign(new Error(code), { code });
}

export async function sha256(data) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(digest, b => b.toString(16).padStart(2, '0')).join('');
}

async function download(image) {
  // The weights come from Hugging Face, the firmware from this site. Trust neither
  // until its size and SHA-256 match the values above.
  const response = await fetch(new URL(image.url, import.meta.url), {
    credentials: 'omit', redirect: 'follow', signal: AbortSignal.timeout(120000),
  });
  ensure(response.ok, 'download');
  const bytes = new Uint8Array(await response.arrayBuffer());
  ensure(bytes.length === image.bytes && await sha256(bytes) === image.sha256, 'integrity');
  return bytes;
}

export function createLoader(port, { ESPLoader, Transport }) {
  // Do not display port identifiers, MAC addresses or raw serial data.
  const terminal = { clean() {}, write() {}, writeLine() {} };
  const loader = new ESPLoader({
    transport: new Transport(port, false), terminal, baudrate: 460800, romBaudrate: 115200,
    serialOptions: { bufferSize: 65536, dataBits: 8, stopBits: 1, parity: 'none', flowControl: 'none' },
  });
  loader.FLASH_READ_TIMEOUT = 10000;
  return loader;
}

export class Installation {
  #loader;
  #notify;
  #files;
  #savedDigest;
  #initial;
  #canReset = false;
  #state = 'new';
  #lost = false;
  #writing = false;
  #cancel = false;

  constructor(loader, notify = () => {}) {
    this.#loader = loader;
    this.#notify = notify;
  }

  get writing() { return this.#writing; }

  disconnected() { this.#lost = true; }
  cancel() { if (!this.#writing) this.#cancel = true; }

  #check(state) {
    ensure(!this.#lost, 'disconnected');
    ensure(!this.#cancel, 'cancelled');
    ensure(this.#state === state, 'state');
  }

  async #checksums() {
    // The stub supplies MD5 for a quick comparison only. Authenticate the
    // downloads and the bytes read back after writing independently with SHA-256.
    const values = [];
    for (const image of IMAGES) {
      const digest = await this.#loader.flashMd5sum(image.address, image.bytes);
      ensure(/^[0-9a-f]{32}$/i.test(digest), 'checksum');
      values.push(digest.toLowerCase());
    }
    return values;
  }

  async inspect() {
    this.#check('new');
    this.#state = 'inspect';
    const loader = this.#loader;
    this.#notify('download');
    try {
      this.#files = await Promise.all(IMAGES.map(download));
    } catch (error) {
      if (error.code === 'integrity') throw error;
      throw Object.assign(new Error('download'), { code: 'download' });
    }
    this.#check('inspect');
    this.#notify('connect');
    await loader.detectChip('default_reset', 4);
    this.#canReset = true;
    ensure(loader.chip?.CHIP_NAME === 'ESP8266' && !loader.secureDownloadMode, 'chip');
    ensure(await loader.chip.getChipDescription(loader) === 'ESP8266EX', 'chip');
    ensure(await loader.chip.getCrystalFreq(loader) === 26, 'crystal');
    this.#check('inspect');
    await loader.runStub();
    ensure(loader.IS_STUB, 'stub');
    if (loader.baudrate !== loader.romBaudrate) await loader.changeBaud();
    this.#check('inspect');
    // ESP8266 uses the combined bit-length fields in SPI_USR1. esptool-js
    // 0.7.1 uses zero for both absent DLEN registers, but its SPI code tests
    // for null. Select the same layout as Espressif's Python ESP8266ROM.
    if (loader.chip.SPI_MOSI_DLEN_OFFS === 0 && loader.chip.SPI_MISO_DLEN_OFFS === 0) {
      loader.chip.SPI_MOSI_DLEN_OFFS = loader.chip.SPI_MISO_DLEN_OFFS = null;
    }
    ensure(loader.IS_STUB && await loader.detectFlashSize() === '4MB', 'size');
    this.#notify('identify');
    this.#initial = await this.#checksums();
    this.#check('inspect');
    const changed = IMAGES.filter((image, i) => image.md5 !== this.#initial[i]);
    this.#state = changed.length ? 'ready' : 'current';
    return changed.map(image => image.name);
  }

  async #read(address, size, phase) {
    const loader = this.#loader;
    const state = this.#state;
    const data = new Uint8Array(size);
    // Bound esptool-js's growing receive buffer. Finish one command, including
    // its trailing digest frame, before sending the next one.
    for (let offset = 0; offset < size; offset += 0x20000) {
      this.#check(state);
      const n = Math.min(0x20000, size - offset);
      const bytes = await loader.readFlash(address + offset, n, (_, received) => {
        this.#notify(phase, (offset + received) / size);
      });
      ensure(bytes.length === n, 'shortRead');
      // esptool-js 0.7.1 returns the payload, leaving the 16-byte digest unread.
      ensure((await loader.transport.read(6000)).length === 16, 'shortRead');
      data.set(bytes, offset);
    }
    this.#check(state);
    return data;
  }

  async backup() {
    this.#check('ready');
    this.#state = 'reading';
    const first = await this.#read(0, FLASH_BYTES, 'backup1');
    const second = await this.#read(0, FLASH_BYTES, 'backup2');
    ensure(first.every((v, i) => v === second[i]), 'mismatch');
    this.#savedDigest = await sha256(first);
    this.#check('reading');
    this.#state = 'backup';
    return first;
  }

  async checkSaved(file) {
    this.#check('backup');
    ensure(file?.size === FLASH_BYTES && await sha256(await file.arrayBuffer()) === this.#savedDigest, 'saved');
    this.#check('backup');
    this.#state = 'confirmedBackup';
  }

  async install(confirmed) {
    this.#check('confirmedBackup');
    ensure(confirmed === true, 'consent');
    this.#state = 'preflight';
    this.#notify('identify');
    const loader = this.#loader;
    ensure(loader.IS_STUB && await loader.detectFlashSize() === '4MB', 'size');
    const baseline = await this.#checksums();
    ensure(baseline.every((value, i) => value === this.#initial[i]), 'changed');
    this.#check('preflight');
    this.#state = 'write';
    this.#writing = true;
    this.#canReset = false;
    // Keep an identical image untouched. If both differ, write the weights
    // first and the bootable firmware last. Never erase the whole chip.
    for (const [i, image] of IMAGES.entries()) {
      if (baseline[i] === image.md5) continue;
      this.#check('write');
      const phase = i === 0 ? 'writeWeights' : 'writeFirmware';
      this.#notify(phase, 0);
      await loader.writeFlash({
        fileArray: [{ address: image.address, data: this.#files[i] }],
        flashSize: 'keep', flashMode: 'keep', flashFreq: 'keep', eraseAll: false, compress: true,
        reportProgress: (_index, sent, total) => this.#notify(phase, sent / total),
      });
    }
    for (const [i, image] of IMAGES.entries()) {
      const data = await this.#read(image.address, image.bytes, i === 0 ? 'verifyWeights' : 'verifyFirmware');
      ensure(await sha256(data) === image.sha256, 'verify');
    }
    this.#check('write');
    this.#state = 'done';
    this.#canReset = true;
    this.#writing = false;
  }

  async close() {
    if (this.#state === 'closed') return;
    this.#state = 'closed';
    this.#files = this.#savedDigest = this.#initial = null;
    const loader = this.#loader;
    try {
      if (this.#canReset && !this.#lost) await loader.after('hard_reset', false);
    } finally {
      if (loader.transport.device.readable || loader.transport.device.writable) {
        await loader.transport.disconnect();
      }
    }
  }
}
