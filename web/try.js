import { Board, MAX_OPTIONS } from './serial.js';

const $ = id => document.getElementById(id);
const messages = {
  unsupported: 'This browser cannot open serial ports. Use Chrome or Edge on a computer.',
  denied: 'The browser did not allow access to the port.',
  open: 'The port could not be opened. Close other programs and tabs that use it, then try again.',
  firmware: 'The board did not answer as KMINI-1. Install it above, then connect again.',
  init: 'The board runs KMINI-1 but cannot read the weights. Install again above.',
  reset: 'The board restarted. Connect again.',
  timeout: 'The board did not answer in time. Connect again.',
  response: 'The board sent an answer this page cannot read. Connect again.',
  disconnected: 'The board was disconnected.',
  input: 'The board could not read this. Give the request and every option at least one letter or digit, and keep the words short.',
  long: 'This is too long for one line to the board, 1,023 bytes. Use fewer or shorter options.',
  busy: 'Wait for the current answer.',
  count: `Give between 1 and ${MAX_OPTIONS} options, one per line.`,
};
let busy = false;
const board = new Board(problem => {
  show(problem.code);
  state();
});

function show(code) {
  $('try-failure').textContent = code ? messages[code] || messages.response : '';
  $('try-failure').hidden = !code;
}
function state() {
  $('link').textContent = board.connected ? 'Connected to KMINI-1' : busy ? 'Connecting…' : 'Not connected';
  $('connect').textContent = board.connected ? 'Disconnect' : 'Connect';
  $('connect').disabled = busy;
  $('send').disabled = busy || !board.connected;
}
function row(label, p, chosen) {
  const item = document.createElement('div');
  if (chosen) item.className = 'chosen';
  const name = document.createElement('span');
  const bar = document.createElement('progress');
  const value = document.createElement('span');
  name.textContent = label;
  bar.max = 1;
  bar.value = p;
  value.textContent = (p * 100).toFixed(1) + '%';
  item.append(name, bar, value);
  return item;
}
function render(options, answer) {
  const best = options[answer.best];
  $('decision').textContent = answer.act ? best : 'Nothing';
  $('explanation').textContent = answer.act
    ? 'The best option reached the threshold, so the board acts on it.'
    : 'No option reached the threshold of 0.39, so the board does nothing.';
  $('timing').textContent = (answer.us / 1e6).toFixed(2) + ' s on the board';
  $('scores').replaceChildren(
    ...options.map((label, i) => row(label, answer.probs[i], answer.act && i === answer.best)),
    row('None of these', answer.none, !answer.act));
}

$('connect').onclick = async () => {
  show();
  if (board.connected) {
    await board.disconnect();
    return state();
  }
  busy = true;
  state();
  try {
    await board.connect();
  } catch (problem) {
    if (problem.code !== 'cancelled') show(problem.code);
  } finally {
    busy = false;
    state();
  }
};
$('ask').onsubmit = async event => {
  event.preventDefault();
  if (busy || !board.connected) return;
  const options = $('options').value.split('\n').map(line => line.trim()).filter(Boolean);
  if (!options.length || options.length > MAX_OPTIONS) return show('count');
  show();
  busy = true;
  state();
  $('send').textContent = 'Waiting for the board…';
  try {
    render(options, await board.run($('request').value, options));
  } catch (problem) {
    show(problem.code);
  } finally {
    busy = false;
    $('send').textContent = 'Send to the board';
    state();
  }
};
if (!navigator.serial?.requestPort || !isSecureContext) {
  $('connect').disabled = true;
  show('unsupported');
} else {
  state();
}
