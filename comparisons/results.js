// Run the Python table audits before rebuilding the two public figures.
const assert = require('node:assert/strict')
const {
  fs,
  path,
  loadFonts,
  mark,
  rect,
  text,
  line,
  mono,
  amber,
  white,
  grey,
  muted,
  raster,
} = require('../models/kmini-40m/benchmark/figures/draw')
const out = path.join(__dirname, '../models/kmini-40m')

function csv(file) {
  const [header, ...lines] = fs
    .readFileSync(path.join(__dirname, 'tools/data', file), 'utf8')
    .trim()
    .split('\n')
  const keys = header.split(',')
  return lines.map((line) => {
    const cells = line.split(',')
    assert.equal(cells.length, keys.length)
    return Object.fromEntries(cells.map((v, i) => [keys[i], v]))
  })
}

const systems = csv('bfcl.csv')
function live() {
  const rows = systems.slice(0, 3)
  assert.deepEqual(
    rows.map((row) => row.id),
    ['kmini', 'n2', 'n3-20'],
  )
  const cols = [
    ['Complete calls', '1,311 required', 'live_calls_1311', 1311],
    ['Correct abstentions', '882 required', 'live_correct_abstentions_882', 882],
    ['All correct', '2,193 requests', 'live_correct_2193', 2193],
  ]
  const fmt = (n) => Number(n).toLocaleString('en-US')
  const w = 1560,
    h = 754
  let a =
    rect(0, 0, w, h, '#101114') +
    mark(62, 51, 43, amber) +
    text(130, 92, 'BFCL Live on CPU', 52, 700, white, -1.7)
  a += mono(1497, 82, 'KMINI    /    LOCAL EVALUATION', 21, muted, 'end', 500, 0.5)
  a += text(
    61,
    155,
    'A call needs the right function and arguments. Each correct answer earns one point. Errors earn zero.',
    26,
    400,
    grey,
    -0.4,
  )
  const x = (i) => 438 + i * 363
  a += mono(63, 249, 'MODEL', 22, muted)
  cols.forEach(([label, n], i) => {
    a += text(x(i), 232, label, 29, 600, white, -0.69) + mono(x(i), 269, n, 21, grey)
  })
  rows.forEach((row, i) => {
    const y = 298 + i * 121
    a += line(60, y, 1499, y, '#383a3f', 1.5)
    const color = i === 0 ? amber : white
    a +=
      text(63, y + 55, row.model, 34, 600, color, -1) +
      mono(63, y + 91, ['40M   FP32', '~45M  CQ2', '121M  CQ2 + CQ4'][i], 21, grey)
    cols.forEach(([label, n, k, den], j) => {
      const ratio = Number(row[k]) / den
      a += text(x(j), y + 56, (ratio * 100).toFixed(2) + '%', 35, 600, color, -1)
      a += mono(x(j) + 316, y + 53, fmt(row[k]), 24, grey, 'end')
      a +=
        rect(x(j), y + 77, 316, 12, '#34373d', 3) +
        rect(x(j), y + 77, ratio * 316, 12, i === 0 ? amber : '#c9cdd5', 3)
    })
  })
  a += line(60, 661, 1499, 661, '#383a3f', 1.5)
  a += text(
    61,
    713,
    'Selected BFCL v3 categories. The total reflects this mix of requests. It has no official leaderboard rank.',
    24,
    400,
    grey,
    -0.3,
  )
  raster(path.join(out, 'live-balance'), w, h, a, 2340)
}

// Use the complete set of 640 single-call rows for both conditions.
function singleCalls() {
  const cases = csv('clock/mobile.csv').filter((row) => row.split === 'single')
  assert.deepEqual(
    cases.map((row) => row.id),
    systems.map((row) => row.id),
  )
  const n = 640
  const w = 1560
  const h = 1180
  const columns = [
    { x: 510, label: 'Without clock', field: 'without' },
    { x: 1030, label: 'With clock', field: 'with_clock' },
  ]
  let a = rect(0, 0, w, h, '#101114') + mark(62, 51, 43, amber)
  a += text(130, 92, 'Google Mobile Actions', 52, 700, white, -1.7)
  a += mono(1497, 82, 'KMINI    /    LOCAL EVALUATION', 21, muted, 'end', 500, 0.5)
  a += text(
    61,
    155,
    '640 single-call requests. A match requires the correct function and every argument.',
    27,
    400,
    grey,
    -0.4,
  )
  a += mono(63, 241, 'MODEL', 22, muted) + mono(440, 241, 'SIZE', 22, muted, 'end')
  columns.forEach(({ x, label }) => {
    a += text(x, 242, label, 30, 600, white, -0.6)
    a += mono(x + 465, 241, 'CORRECT', 20, muted, 'end')
  })
  cases.forEach((row, i) => {
    assert.equal(Number(row.requests), n)
    assert.equal(row.model, systems[i].model)
    const y = 273 + i * 78
    const color = i ? white : amber
    const size =
      row.id === 'n2'
        ? '~45M'
        : row.id === 'xlam'
          ? '1.35B'
          : Math.round(Number(systems[i].fitted_values) / 1e6) + 'M'
    if (i === 0) a += rect(40, y, 1480, 78, '#2a231c', 5)
    a += line(60, y, 1499, y, i === 3 ? '#74777d' : '#383a3f', i === 3 ? 2.5 : 1.2)
    a += text(63, y + 50, row.model, 30, 600, color, -0.8)
    a += mono(440, y + 48, size, 25, grey, 'end')
    columns.forEach(({ x, field }) => {
      const value = Number(row[field])
      assert(Number.isInteger(value) && value >= 0 && value <= n)
      const ratio = value / n
      const pct = (100 * ratio).toFixed(1) + '%'
      a += mono(x + 100, y + 50, pct, 31, color, 'end', 600, -0.75)
      a += rect(x + 125, y + 33, 248, 13, '#37393e', 3)
      a += rect(x + 125, y + 33, 248 * ratio, 13, i ? '#c9cdd5' : amber, 3)
      a += mono(x + 465, y + 49, String(value), 27, i ? grey : amber, 'end')
    })
  })
  a += line(60, 1053, 1499, 1053, '#383a3f', 1.5)
  a += text(
    62,
    1104,
    'The clock adds the date, time and weekday from each example. Both runs use the same 640 requests.',
    25,
    400,
    grey,
    -0.3,
  )
  a += text(
    62,
    1143,
    'The first three systems ran on CPU and the others on GPU. The appendix covers all 961 requests.',
    25,
    400,
    grey,
    -0.3,
  )
  raster(path.join(out, 'mobile-single'), w, h, a, 2340)
}

// Keep the full evaluation in the technical appendix.
function mobileAppendix() {
  const records = csv('clock/mobile.csv')
  const lookup = (id, split) => records.find((r) => r.id === id && r.split === split)
  const heads = [
    ['Single call', 'single', 640],
    ['Multiple calls', 'multi', 321],
    ['All requests', 'all', 961],
  ]
  const names = ['40M', '~45M', '121M', '230M', '352M', '354M', '494M', '494M', '596M', '1.35B']
  const w = 1560,
    h = 1190
  let a =
    rect(0, 0, w, h, '#101114') +
    mark(62, 51, 43, amber) +
    text(130, 92, 'Google Mobile Actions', 52, 700, white, -1.7)
  a += mono(1497, 82, 'KMINI    /    LOCAL EVALUATION', 21, muted, 'end', 500, 0.5)
  a += text(
    61,
    155,
    'The same 961 requests, first as written and then with the date, time and weekday from each example.',
    26,
    400,
    grey,
    -0.4,
  )
  const x = (i) => 645 + i * 345
  a += mono(63, 253, 'MODEL', 22, muted) + mono(440, 253, 'SIZE', 22, muted, 'end')
  heads.forEach(([label, key, n], i) => {
    a += text(x(i), 225, label + '  ·  ' + n, 28, 600, white, -0.6, 'middle')
    a +=
      mono(x(i) - 27, 266, 'NO CLOCK', 21, muted, 'end') + mono(x(i) + 27, 266, 'CLOCK', 21, grey)
  })
  assert.equal(systems.length, 10)
  systems.forEach((sys, i) => {
    const y = 295 + i * 77,
      col = i ? white : amber
    if (i === 0) a += rect(40, y, 1480, 77, '#2a231c', 5)
    a += line(60, y, 1499, y, i === 3 ? '#74777d' : '#383a3f', i === 3 ? 2.5 : 1.2)
    a +=
      text(63, y + 50, sys.model, 30, 600, col, -0.8) +
      mono(440, y + 48, names[i], 25, grey, 'end')
    heads.forEach(([label, key, n], j) => {
      const row = lookup(sys.id, key)
      assert.equal(Number(row.requests), n)
      for (const [k, d] of [
        ['without', -1],
        ['with_clock', 1],
      ]) {
        const value = Number(row[k])
        assert(value >= 0 && value <= n)
        if (key === 'all')
          assert.equal(
            value,
            Number(lookup(sys.id, 'single')[k]) + Number(lookup(sys.id, 'multi')[k]),
          )
        const pct = ((100 * value) / n).toFixed(1) + '%'
        a += mono(
          x(j) + d * 27,
          y + 49,
          pct,
          30,
          i && j !== 2 ? '#e1e3e7' : col,
          d < 0 ? 'end' : 'start',
          j === 2 ? 600 : 500,
          -0.65,
        )
      }
      a += line(x(j) - 10, y + 39, x(j) + 10, y + 39, muted, 2)
      a +=
        line(x(j) + 3, y + 32, x(j) + 10, y + 39, muted, 2) +
        line(x(j) + 3, y + 46, x(j) + 10, y + 39, muted, 2)
    })
  })
  a += line(60, 1065, 1499, 1065, '#383a3f', 1.5)
  a += text(
    62,
    1114,
    'One point for the complete set of calls and arguments, in any call order. Extra or missing calls earn zero.',
    25,
    400,
    grey,
    -0.3,
  )
  a += text(
    62,
    1154,
    'KMINI proposes at most one call. The first three rows show CPU runs. The others show GPU runs.',
    25,
    400,
    grey,
    -0.3,
  )
  raster(path.join(out, 'mobile-clock'), w, h, a, 2340)
}

loadFonts().then(() => {
  live()
  if (!process.argv.includes('--live-only')) {
    singleCalls()
    mobileAppendix()
  }
})
