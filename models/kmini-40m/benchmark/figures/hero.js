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
const shadow = (id, dev) =>
  '<filter id="' +
  id +
  '" x="-80%" y="-80%" width="260%" height="260%"><feGaussianBlur stdDeviation="' +
  dev +
  '"/></filter>'
function banner() {
  let def = shadow('glow', 9) + shadow('halo', 33) + shadow('soft', 1.8)
  const add = (...args) => {
    def += grad(...args)
  }
  add(
    'sky',
    [
      [0, '#1d2022'],
      [56, '#0f1011'],
      [100, '#090a0b'],
    ],
    'cx="76%" cy="37%" r="65%"',
    true,
  )
  add(
    'plate',
    [
      [0, '#4c5258'],
      [6, '#343940'],
      [18, '#181b1e'],
      [53, '#0d0e10'],
      [76, '#1c1e21'],
      [100, '#08090c'],
    ],
    'x1="0%" y1="0%" x2="64%" y2="100%"',
  )
  add(
    'rim',
    [
      [0, '#f1f3f6'],
      [10, '#838792'],
      [24, '#343a42'],
      [39, '#787f88'],
      [53, '#dcdedf'],
      [77, '#32343c'],
      [94, '#17191b'],
      [100, '#616367'],
    ],
    'x1="4%" y1="0%" x2="52%" y2="100%"',
  )
  add(
    'edge',
    [
      [0, '#fff6bb'],
      [17, '#f8af42'],
      [28, '#6a3616'],
      [36, '#ffe7a9'],
      [60, '#ffb74c'],
      [84, '#bd580c'],
      [100, '#f9b350'],
    ],
    'x1="16%" y1="4%" x2="92%" y2="88%"',
  )
  add(
    'glass',
    [
      [0, '#916438'],
      [2, '#67421a'],
      [11, '#3b2b1d'],
      [31, '#151516'],
      [65, '#101113'],
      [80, '#201910'],
      [95, '#412703'],
      [100, '#a25a07'],
    ],
    'x1="15%" y1="0%" x2="70%" y2="99%"',
  )
  add(
    'gold',
    [
      [0, '#ffdd8e'],
      [12, '#ffbf43'],
      [29, '#ffe5aa'],
      [46, '#fff7dd'],
      [57, '#ffdc83'],
      [84, '#ea8f16'],
      [100, '#ffdf84'],
    ],
    'x1="7%" y1="14%" x2="77%" y2="94%"',
  )
  add(
    'sides',
    [
      [0, '#6b380e'],
      [22, '#bb6813'],
      [39, '#4a1f09'],
      [49, '#ffcb71'],
      [62, '#854006'],
      [86, '#da821a'],
      [100, '#5b2b03'],
    ],
    'x1="0%" y1="0%" x2="10%" y2="100%"',
  )
  add(
    'haze',
    [
      [0, '#ffac34', 0.6],
      [100, '#ad5100', 0],
    ],
    'cx="50%" cy="50%" r="50%"',
    true,
  )
  add('ray', [
    [0, '#ffcf65', 0],
    [72, '#e3831f', 0.58],
    [99, '#fc9e25', 0],
  ])
  let art = rect(0, 0, 1440, 480, url('sky'))
  const next = random(16)
  art += rect(880, -250, 920, 890, url('haze'))
  for (let i = 0; i < 36; i++) {
    const y = 70 + i * 11
    const d =
      'M' +
      (487 + next() * 95) +
      ' ' +
      y +
      ' C680 ' +
      y +
      ' 749 ' +
      (336 - i * 1.6) +
      ' 862 ' +
      (259 + (i - 17) * 1.4) +
      ' S1200 ' +
      (y + 70) +
      ' 1490 ' +
      (y - 53)
    art += p(
      d,
      'none',
      'stroke="' +
        url('ray') +
        '" opacity="' +
        (i % 9 == 2 ? 0.96 : 0.44) +
        '" stroke-width="' +
        (i % 9 == 2 ? 1.6 : 0.75) +
        '"',
    )
  }
  for (let i = 0; i < 380; i++) {
    const x = 660 + next() * 900,
      y = next() * 480
    art += dot(x, y, next() ** 3 * 1.43 + 0.23, i % 3 ? '#ffb840' : white, next() ** 3 * 0.9)
  }
  const plate = (i, front) => {
    let a = ''
    const w = 347,
      h = 366
    const fill = front ? 'glass' : 'plate',
      edge = front ? 'edge' : 'rim'
    const face = (dx, dy, color, r = 29, opts = '') =>
      rect(-w / 2 + dx, -h / 2 + dy, w, h, color, r, opts)
    a += face(-32, -12, '#000', 32, 'opacity=".8" filter="url(#halo)"')
    if (front) a += face(-5, -1, '#ff8a08', 32, 'opacity=".76" filter="url(#glow)"')
    for (let n = 13; n >= 0; n--)
      a += face(
        -n,
        -n * 0.29,
        n == 12 || n == 2 ? url(edge) : n == 1 ? '#100c0a' : front ? url('sides') : '#131519',
      )
    a += face(
      0,
      0,
      url(fill),
      29,
      'stroke="' + url(edge) + '" stroke-width="' + (front ? 3.5 : 1.55) + '"',
    )
    a += rect(
      -w / 2 + 5,
      -h / 2 + 5,
      w - 10,
      h - 10,
      'none',
      25,
      'opacity=".47" stroke="' + url(edge) + '" stroke-width="1"',
    )
    if (front) {
      const curve =
        'M-23 -111 L-39 -111 Q-88 -111 -88 -69 L-88 -38 Q-88 -16 -114 -16 L-114 16 Q-88 16 -88 38 L-88 69 Q-88 111 -39 111 L-23 111 L-23 78 L-36 78 Q-49 78 -49 63 L-49 34 Q-49 9 -76 0 Q-49 -9 -49 -34 L-49 -63 Q-49 -78 -36 -78 L-23 -78 Z'
      for (let t of [-1, 1]) {
        const brace = (x, y, f, more = '') =>
          group('translate(' + x + ' ' + y + ') scale(' + t + ' 1)', p(curve, f, more))
        a += brace(-25, 6, '#080401', 'filter="url(#glow)"')
        a += brace(0, 0, '#ffb633', 'filter="url(#halo)" opacity=".46"')
        for (let n = 16; n > 0; n--) a += brace(-n, -n * 0.36, url('sides'))
        a += brace(0, 0, url('gold'), 'stroke="' + url('edge') + '" stroke-width="2"')
      }
    } else {
      for (let j = 0; j < 12; j++) {
        const y = -139 + j * 25
        const base = j % 6 === 0
        a += rect(
          -139,
          y,
          base ? 35 : 13,
          5,
          base ? '#e4e6ed' : '#76797f',
          2,
          'opacity="' + (base ? 0.82 : 0.63) + '"',
        )
        a += rect(-95, y, 55 + next() * 100, 5, base ? '#b4bac2' : '#73777e', 2.4, 'opacity=".65"')
      }
    }
    const tx = front ? 1168 : 823 + 66 * i,
      ty = front ? 256 : 166 + 17 * i
    return group('matrix(.855 -.39 .122 .94 ' + tx + ' ' + ty + ')', a)
  }
  for (let i = 0; i < 5; i++) art += plate(i, false)
  art += plate(5, true)
  art += wordmark(61, 206, 0.68)
  art += text(375, 274, '40M', 93, 700, '#ffc251', -5)
  return '<defs>' + def + '</defs>' + art
}
loadFonts().then(() => raster('banner', 1440, 480, banner(), 2172, 4.4))
