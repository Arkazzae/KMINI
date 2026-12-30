// Read unrounded counts from the published CSV. Layout is fixed across all rows.
const {
  fs,
  path,
  loadFonts,
  random,
  amber,
  cream,
  white,
  ice,
  grey,
  muted,
  fg,
  group,
  rect,
  dot,
  line,
  p,
  text,
  mono,
  mark,
  grad,
  url,
  wordmark,
  raster,
} = require('./draw')
const assert = require('node:assert')
const rows = fs
  .readFileSync(path.resolve(__dirname, '../scores.csv'), 'utf-8')
  .trim()
  .split('\n')
  .slice(1)
  .map((l) => {
    const [id, model, params, dataset, split, correct, total, rate] = l.split(',')
    assert.equal(((100 * correct) / total).toFixed(2), rate)
    return {
      id,
      model,
      params: Number(params),
      dataset,
      split,
      correct: Number(correct),
      total: Number(total),
    }
  })
const models = [
  ['kmini', 'KMINI', 'KMINI Project'],
  ['smol', 'SmolLM2 xLAM', 'Chloemp'],
  ['lfm230', 'LFM2.5 230M', 'Liquid AI'],
  ['granite', 'Granite 4.0', 'IBM'],
  ['lfm350', 'LFM2.5 350M', 'Liquid AI'],
  ['hammer', 'Hammer 2.1', 'MadeAgents'],
  ['qwen25', 'Qwen2.5', 'Qwen'],
  ['qwen', 'Qwen3', 'Qwen'],
  ['xlam', 'xLAM-1b-fc-r', 'Salesforce'],
].map(([id, name, org], index) => {
  const matches = rows.filter((r) => r.id === id)
  const score = (set, split) => matches.find((v) => v.dataset === set && v.split === split)
  const n = matches[0].params
  const size = n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : Math.round(n / 1e6) + 'M'
  return {
    id,
    name,
    org,
    index,
    size,
    params: n,
    own: id === 'kmini',
    live: [score('bfcl_v3', 'live_call'), score('bfcl_v3', 'live_no_call')],
    all: [score('bfcl_v3', 'call'), score('mobile', 'call')],
  }
})
assert.equal(new Set(rows.map((r) => r.id)).size, models.length)
const commas = (n) => n.toLocaleString('en-US')
const rate = (cell) => (cell.correct / cell.total) * 100
const label = (cell) => rate(cell).toFixed(1) + '%'
const width = 1500,
  pad = 60,
  light = '#d2d5d9',
  dim = '#a1a5ac',
  hair = '#36383c',
  back = '#0d0e10'
const base = (height, title, desc, num) => {
  let out =
    '<defs>' +
    grad('accent', [
      [0, '#e88d13'],
      [100, '#ffd472'],
    ]) +
    grad('tint', [
      [0, '#302412'],
      [100, '#211b11'],
    ]) +
    '</defs>'
  out += rect(0, 0, width, height, back)
  out += mark(pad, 49, 49, amber)
  out += text(131, 91, title, 52, 700, white, -2)
  out += mono(width - pad, 83, 'KMINI 40M  /  ' + num, 22, dim, 'end', 500, 1)
  out += text(pad, 150, desc, 28, 400, light, -0.4)
  return out
}
function foot(y, left) {
  return (
    line(pad, y, width - pad, y, hair, 2) +
    text(pad, y + 51, left, 23, 400, grey, -0.18) +
    mono(width - pad, y + 51, 'LOCAL EVALUATION', 20, amber, 'end', 500, 0.5)
  )
}
function live() {
  const h = 1309,
    cols = [442, 971],
    bar = 343
  const totals = models[0].live.map((c) => c.total)
  let svg = base(
    h,
    'BFCL Live',
    'User-contributed requests from BFCL v3. Each task is scored separately.',
    '02',
  )
  svg +=
    text(pad, 221, 'Model', 27, 600, white, -0.5) + text(pad, 258, 'By parameter count', 23, 400, dim)
  for (let i = 0; i < 2; i++) {
    const x = cols[i]
    svg += text(x, 221, i === 0 ? 'Full call correct' : 'Correct abstention', 29, 600, white, -0.6)
    svg += text(
      x,
      258,
      commas(totals[i]) + (i === 0 ? ' calls required' : ' no-call requests'),
      23,
      400,
      dim,
    )
  }
  svg += line(pad, 288, width - pad, 288, hair, 1.5)
  svg += rect(32, 303, width - 64, 91, url('tint'), 13)
  for (const m of models) {
    const y = 349 + m.index * 99
    const base = m.own ? amber : white
    svg += text(pad, y - 2, m.name, 30, 600, base, -0.8)
    svg += mono(pad, y + 28, m.size + '  /  ' + m.org, 21, m.own ? cream : dim)
    for (let i = 0; i < 2; i++) {
      const c = m.live[i],
        x = cols[i]
      assert.equal(c.total, totals[i])
      svg += rect(x, y - 11, bar, 22, '#303236', 4)
      svg += rect(
        x,
        y - 11,
        (bar * rate(c)) / 100,
        22,
        m.own ? url('accent') : light,
        Math.min(4, (bar * rate(c)) / 200),
      )
      svg += text(x + bar + 122, y + 10, label(c), 31, 600, base, -0.8, 'end')
    }
    if (m.index > 0 && m.index < models.length - 1)
      svg += line(pad, y + 49, width - pad, y + 49, '#27292d')
  }
  for (const x of cols)
    for (let tick of [0, 50, 100]) {
      svg += mono(
        x + (bar * tick) / 100,
        1201,
        tick + '%',
        19,
        dim,
        tick === 0 ? 'start' : tick === 50 ? 'middle' : 'end',
      )
    }
  svg += foot(
    1228,
    'Errors count as misses. Model-specific prompts and parsers. SmolLM2 is a community fine-tune.',
  )
  return [h, svg]
}
// Label collisions are moved off the point using a leader. Data coordinates never move.
function scaling() {
  const h = 951
  const cls = models[0].all[1]
  const n = cls.total
  const right = 1441,
    tx = 894,
    tableY = 278,
    rowHeight = 64
  const ratios = models.at(-1).params / models[0].params
  const x0 = 136,
    x1 = 823,
    y0 = 779,
    y1 = 251
  const X = (size) => x0 + ((x1 - x0) * Math.log(size / 28e6)) / Math.log(1.95e9 / 28e6)
  const Y = (pc) => y0 - ((y0 - y1) * pc) / 100
  let svg = base(
    h,
    'Accuracy by model size',
    'Google Mobile Actions   /   ' +
      commas(n) +
      ' single-call requests   /   Function and arguments scored together',
    '01',
  )
  svg += line(pad, 190, width - pad, 190, hair, 2)
  svg += mono(x0, 230, 'FULL CALLS CORRECT', 20, grey)
  for (const [a, lab] of [
    [40, '40M'],
    [100, '100M'],
    [250, '250M'],
    [600, '600M'],
    [1500, '1.5B'],
  ]) {
    const x = X(a * 1e6)
    svg += line(x, y0, x, y1, hair, 1.3, 'stroke-dasharray="4 7"')
    svg += mono(x, y0 + 37, lab, 22, a === 40 ? amber : dim, 'middle')
  }
  for (const t of [0, 20, 40, 60, 80, 100]) {
    svg += line(x0, Y(t), x1, Y(t), t === 0 ? '#666a70' : hair, 1.5)
    svg += mono(x0 - 17, Y(t) + 7, t + '%', 22, dim, 'end')
  }
  svg += text((x0 + x1) / 2, y0 + 82, 'Parameters (log scale)', 23, 500, grey, -0.25, 'middle')
  const points = models.map((m) => ({ x: X(m.params), y: Y(rate(m.all[1])), m }))
  const labels = []
  for (const { x, y, m } of points) {
    assert.equal(m.all[1].total, n)
    const b = m.own
    const l = m.index === models.length - 1
    const color = b ? amber : l ? white : '#c5c9d0'
    if (b || l) svg += dot(x, y, 17, color, 0.12) + dot(x, y, 11, color, 0.19)
    svg += dot(x, y, b || l ? 7 : 5, back) + dot(x, y, b || l ? 5 : 3.75, color)
    const choices = []
    const first = b ? -0.88 : l ? -2.34 : -Math.PI / 2
    for (const rad of [33, 52, 71, 90, 109, 128])
      for (let i = 0; i < 24; i++) {
        const delta = (Math.ceil(i / 2) * (i % 2 === 0 ? 1 : -1) * Math.PI) / 12
        const u = x + rad * Math.cos(first + delta)
        const v = y + rad * Math.sin(first + delta)
        if (u < x0 + 16 || u > x1 - 16 || v < y1 + 16 || v > y0 - 17) continue
        if (
          points.some((q) => Math.hypot(u - q.x, v - q.y) < 28) ||
          labels.some((q) => Math.hypot(u - q.x, v - q.y) < 44)
        )
          continue
        const blocked = points
          .filter((q) => q.m !== m && Math.hypot(x - q.x, y - q.y) > 2)
          .some((q) => {
            const f = ((q.x - x) * (u - x) + (q.y - y) * (v - y)) / rad ** 2
            return f > 0 && f < 1 && Math.hypot(q.x - x - f * (u - x), q.y - y - f * (v - y)) < 12
          })
        choices.push({ x: u, y: v, cost: rad + Math.abs(delta) * 10 + Number(blocked) * 110 })
      }
    const pos = choices.sort((a, b) => a.cost - b.cost)[0]
    assert(pos)
    labels.push(pos)
    svg += line(x, y, pos.x, pos.y, color, 1.5)
    svg += dot(pos.x, pos.y, 16, b ? amber : l ? white : '#464a50')
    svg += mono(pos.x, pos.y + 7, String(m.index + 1), 21, b || l ? back : white, 'middle', 600)
  }
  svg +=
    mono(tx, 230, 'MODEL', 19, grey) +
    mono(right - 144, 230, 'SIZE', 19, grey, 'end') +
    mono(right, 230, 'CORRECT', 19, grey, 'end')
  for (const m of models) {
    const y = tableY + m.index * rowHeight
    const b = m.own
    const l = m.index === models.length - 1
    if (b) svg += rect(tx - 16, y - 30, right - tx + 31, 59, url('tint'), 9)
    else if (m.index > 1) svg += line(tx, y - 31, right, y - 31, '#282b2e')
    svg += dot(tx + 16, y, 16, b ? amber : l ? white : '#464a50')
    svg += mono(tx + 16, y + 7, String(m.index + 1), 21, b || l ? back : white, 'middle', 600)
    svg += text(tx + 49, y + 9, m.name, 25, 600, b ? amber : white, -0.8)
    svg += mono(right - 144, y + 8, m.size, 22, b ? cream : grey, 'end')
    svg += text(right, y + 9, label(m.all[1]), 27, 600, b ? amber : white, -0.5, 'end')
  }
  svg += foot(
    882,
    'KMINI   ' +
      cls.correct +
      '/' +
      n +
      '    ·    xLAM   ' +
      models.at(-1).all[1].correct +
      '/' +
      n +
      '    ·    xLAM has ' +
      ratios.toFixed(1) +
      '× as many parameters as KMINI.',
  )
  return [h, svg]
}
async function run() {
  await loadFonts()
  for (const [file, fn] of [
    ['bfcl-live', live],
    ['accuracy-by-size', scaling],
  ]) {
    const [h, svg] = fn()
    raster(file, width, h, svg, 2250)
  }
}
run()
