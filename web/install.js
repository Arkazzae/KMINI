import * as esptool from './vendor/esptool.js';
import { Installation, createLoader, IMAGES } from './flash.js';

const $ = id => document.getElementById(id);
for (const image of IMAGES) {
  const name = document.createElement('p');
  const digest = document.createElement('code');
  name.textContent = image.name;
  digest.textContent = image.sha256;
  $('sums').append(name, digest);
}

const labels = {
  download: 'Downloading and checking the files',
  connect: 'Detecting the board',
  identify: 'Checking the flash',
  backup1: 'First read of 4 MiB',
  backup2: 'Second read of 4 MiB',
  writeWeights: 'Writing the weights',
  writeFirmware: 'Writing the firmware',
  verifyWeights: 'Reading back the weights',
  verifyFirmware: 'Reading back the firmware',
};
const errors = {
  chip: 'This chip is not supported. Use an ESP8266EX.',
  crystal: 'The board needs a 26 MHz crystal.',
  size: 'Could not confirm 4 MiB of flash. Check the board model.',
  integrity: 'A downloaded file has the wrong size or SHA-256. Reload the page.',
  download: 'The files could not be downloaded. Check the internet connection.',
  disconnected: 'The USB connection was lost.',
  shortRead: 'A flash read was incomplete. Check the USB cable.',
  mismatch: 'The two reads of the flash differ. Nothing was written.',
  saved: 'This file is not the backup of this board. Select the right file or save the backup again.',
  changed: 'The flash changed since the check. Start again with the board check.',
  verify: 'The data read back after writing does not match the release files.',
  port: 'Check the port, the cable and the power, and close other programs that use the port. If needed, hold FLASH while connecting.',
};
const retryText = 'Check again';
const waitText = 'Keep the USB cable connected and this tab open.';
const badWrite = 'The write may be incomplete. Keep the original backup, check the connection and install again before using the board.';

let step = 'select';
let session, port, backup, url, busy = false, lost = false, cancelled = false;
let changes = '';

function problem(message = '') {
  $('failure').textContent = message;
  $('failure').hidden = !message;
}
function progress(phase, fraction) {
  $('progress-box').hidden = false;
  if ($('phase').textContent !== labels[phase]) $('phase').textContent = labels[phase];
  if (Number.isFinite(fraction)) {
    $('meter').value = fraction;
    $('percent').textContent = Math.floor(fraction * 100) + '%';
  } else {
    $('meter').removeAttribute('value');
    $('percent').textContent = '';
  }
}
function screen(kind, stage, title, description, note, button) {
  step = kind;
  document.querySelectorAll('.track li').forEach((el, i) => {
    el.classList.toggle('done', i < stage);
    if (i === stage) el.setAttribute('aria-current', 'step');
    else el.removeAttribute('aria-current');
  });
  $('heading').textContent = title;
  $('description').textContent = description;
  $('note').textContent = note;
  $('progress-box').hidden = true;
  $('confirmation').hidden = kind !== 'confirm';
  $('consent').checked = false;
  $('fallback').hidden = kind !== 'file';
  $('try-link').hidden = kind !== 'done';
  $('next').hidden = !button;
  $('next').textContent = button || '';
  $('heading').focus({ preventScroll: true });
}

function controls() {
  $('next').disabled = busy || (step === 'confirm' && !$('consent').checked);
  $('saved').disabled = busy;
  $('consent').disabled = busy;
  $('cancel').hidden = !session || step === 'writing' || step === 'done';
  $('cancel').disabled = cancelled || (busy && step !== 'reading');
}
function releaseBackup() {
  if (url) URL.revokeObjectURL(url);
  url = null;
  backup = null;
  $('saved').value = '';
}
async function close() {
  releaseBackup();
  port?.removeEventListener('disconnect', disconnect);
  const old = session;
  session = port = null;
  try { await old?.close(); return true; } catch { return false; }
}
function ready() {
  $('board').classList.remove('ready');
  $('board').textContent = 'Required';
  screen('select', 0, 'Check your board',
    'Connect your ESP8266 and select its USB port. Close any serial monitor and other connections to the board.',
    'The check restarts the board without writing to flash.', retryText);
}
async function failed(e) {
  const interrupted = session?.writing;
  const code = lost ? 'disconnected' : e.code;
  const pickerCancelled = e.name === 'NotFoundError' && !port;
  await close();
  ready();
  if (!pickerCancelled && code !== 'cancelled') problem((errors[code] || errors.port) + (interrupted ? ' ' + badWrite : ''));
}
function disconnect() {
  lost = true;
  session?.disconnected();
  if (!busy) task(() => failed({ code: 'disconnected' }));
}
async function task(action) {
  if (busy) return;
  busy = true;
  problem();
  controls();
  try {
    await action();
    if (lost && session) throw new Error('disconnected');
  } catch (e) {
    await failed(e);
  } finally {
    busy = cancelled = false;
    controls();
  }
}

async function finish(current) {
  const reset = await close();
  screen('done', 3, current ? 'KMINI 2.4M is already on this board' : 'KMINI 2.4M is installed',
    current ? 'Both images on the board match the release. Nothing was written.'
      : 'Reading the flash back confirmed the SHA-256 of the firmware and the weights. Keep the backup.',
    reset ? 'To try it, connect below and select the same port again.' : 'Unplug the board and plug it in again, then connect below.');
}

async function inspect() {
  lost = false;
  // Ask for the port in the click itself. Never pick a port automatically.
  port = await navigator.serial.requestPort();
  if (port.readable || port.writable) throw new Error('busy');
  session = new Installation(createLoader(port, esptool), progress);
  port.addEventListener('disconnect', disconnect);
  screen('check', 0, 'Checking the board and the files',
    'Checking the chip, the crystal, the flash size and the checksums.', waitText);
  controls();
  const files = await session.inspect();
  $('board').classList.add('ready');
  $('board').textContent = 'Found';
  if (!files.length) return finish(true);
  changes = files.join(' + ');
  screen('backup', 1, 'Back up the flash',
    'The installer reads all 4 MiB of the flash twice and compares the reads. This takes several minutes.',
    'To write after the backup · ' + changes, 'Read 4 MiB');
}
async function readBackup() {
  screen('reading', 1, 'Reading the backup',
    'The two reads must be identical. You can still cancel safely.', waitText);
  controls();
  const bytes = await session.backup();
  backup = new Blob([bytes], { type: 'application/octet-stream' });
  screen('save', 1, 'Both reads match',
    'Save the backup somewhere private. The installer checks the saved file before it writes anything.',
    'The backup belongs to this board only. Do not share it.', 'Save the backup');
}
async function checkSaved(file) {
  try {
    await session.checkSaved(file);
  } catch (e) {
    if (e.code !== 'saved') throw e;
    $('saved').value = '';
    problem(errors.saved);
    return;
  }
  releaseBackup();
  screen('confirm', 2, 'Confirm the installation',
    'The backup is checked. Installing overwrites the flash sectors of the files listed.',
    'To write · ' + changes, 'Install on the ESP8266');
}
async function save() {
  const name = 'esp8266-backup-' + new Date().toISOString().slice(0, 19).replaceAll(':', '-') + '.bin';
  if (window.showSaveFilePicker && step !== 'file') {
    try {
      const handle = await window.showSaveFilePicker({ suggestedName: name });
      if (lost) return;
      const writer = await handle.createWritable();
      try {
        await writer.write(backup);
        await writer.close();
      } catch (error) {
        await writer.abort().catch(() => {});
        throw error;
      }
      return await checkSaved(await handle.getFile());
    } catch (e) {
      if (e.name === 'AbortError') return;
      if (lost) throw e;
      // Without file handles, download the file and ask for it back.
    }
  }
  const link = document.createElement('a');
  if (!url) url = URL.createObjectURL(backup);
  link.href = url;
  link.download = name;
  link.click();
  screen('file', 1, 'Check the saved file',
    'Select the saved 4 MiB backup.', 'The file is checked in this tab and is not uploaded.', 'Download again');
}
async function write() {
  const confirmed = $('consent').checked;
  if (!confirmed) return;
  screen('writing', 2, 'Installing KMINI 2.4M',
    'After writing, the installer reads the firmware and the weights back and checks them.', waitText);
  controls();
  await session.install(confirmed);
  await finish(false);
}
const actions = { select: inspect, backup: readBackup, save, file: save, confirm: write };
$('next').onclick = () => { if (actions[step]) task(actions[step]); };
$('saved').onchange = () => {
  const file = $('saved').files?.[0];
  if (file && step === 'file') task(() => checkSaved(file));
};
$('cancel').onclick = () => {
  if (busy && step === 'reading') {
    cancelled = true;
    session.cancel();
    $('note').textContent = 'Finishing the current read…';
    controls();
  } else if (!busy) {
    task(async () => { await close(); ready(); });
  }
};
$('consent').onchange = controls;

window.addEventListener('beforeunload', event => {
  if (session) { event.preventDefault(); event.returnValue = true; }
});
window.addEventListener('pagehide', () => {
  if (!session) return;
  if (!session.writing) session.cancel();
  close();
});
window.addEventListener('pageshow', event => {
  if (event.persisted) location.reload();
});

if (!navigator.serial?.requestPort || !crypto.subtle || !isSecureContext) {
  screen('unsupported', 0, 'This browser cannot open serial ports',
    'Open this page over HTTPS in Chrome or Edge on a computer, or install with esptool.',
    'Web Serial is not available here.');
} else {
  screen('select', 0, 'Check your board', $('description').textContent, $('note').textContent, 'Select USB port');
  controls();
}
