// Deterministic vector lettering and charts for the KMINI 40M card.
const fs = require('node:fs')
const path = require('node:path')
const { Resvg } = require('@resvg/resvg-js')
const { PNG } = require('pngjs')
const { decompress } = require('wawoff2')
const fonts = []
const loadFonts = async () => {
  for (const [name, weights] of [
    ['inter', [400, 500, 600, 700]],
    ['ibm-plex-mono', [400, 500, 600]],
  ]) {
    for (const w of weights) {
      const file = path.join(
        __dirname,
        'node_modules/@fontsource',
        name,
        'files',
        name + '-latin-' + w + '-normal.woff2',
      )
      const ttf = path.join(__dirname, 'node_modules', '.kmini-' + name + '-' + w + '.ttf')
      fs.writeFileSync(ttf, Buffer.from(await decompress(fs.readFileSync(file))))
      fonts.push(ttf)
    }
  }
}
function random(seed = 4029) {
  let s = seed
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
}
const amber = '#ffb543',
  cream = '#ffdf90',
  white = '#fafafa',
  ice = '#e3e5e9',
  grey = '#b8babf',
  muted = '#a1a2a4',
  fg = '#0d0e10'
const group = (tf, inner, more = '') => '<g transform="' + tf + '" ' + more + '>' + inner + '</g>'
const rect = (x, y, w, h, fill, r = 0, more = '') =>
  '<rect x="' +
  x +
  '" y="' +
  y +
  '" width="' +
  w +
  '" height="' +
  h +
  '" rx="' +
  r +
  '" fill="' +
  fill +
  '" ' +
  more +
  '/>'
const dot = (x, y, r, fill, op = 1) =>
  '<circle cx="' + x + '" cy="' + y + '" r="' + r + '" opacity="' + op + '" fill="' + fill + '"/>'
const line = (x, y, x2, y2, stroke, w = 1, more = '') =>
  '<path d="M' +
  x +
  ' ' +
  y +
  ' L' +
  x2 +
  ' ' +
  y2 +
  '" fill="none" stroke="' +
  stroke +
  '" stroke-width="' +
  w +
  '" ' +
  more +
  '/>'
const p = (d, fill = 'none', more = '') => '<path d="' + d + '" fill="' + fill + '" ' + more + '/>'
const text = (x, y, s, size = 22, w = 500, fill = white, ls = 0, align = 'start', face = 'Inter') =>
  '<text x="' +
  x +
  '" y="' +
  y +
  '" fill="' +
  fill +
  '" font-family="' +
  face +
  '" font-weight="' +
  w +
  '" font-size="' +
  size +
  '" letter-spacing="' +
  ls +
  '" text-anchor="' +
  align +
  '">' +
  s +
  '</text>'
const mono = (x, y, s, size = 18, fill = muted, align = 'start', w = 500, ls = 0) =>
  text(x, y, s, size, w, fill, ls, align, 'IBM Plex Mono')
const mark = (x, y, size, col = white) =>
  group(
    'translate(' + x + ' ' + y + ') scale(' + size / 100 + ')',
    p(
      'M0 0 H26 V29 L0 55 Z M0 62 L62 0 H83 L0 83 Z M0 90 L90 0 H100 L48 52 L100 100 H65 L31 69 L26 74 V100 H0 Z',
      col,
    ),
  )
const grad = (id, colors, options = 'x1="0%" y1="0%" x2="95%" y2="39%"', rad = false) => {
  const tag = rad ? 'radialGradient' : 'linearGradient'
  return (
    '<' +
    tag +
    ' id="' +
    id +
    '" ' +
    options +
    '>' +
    colors
      .map(
        ([v, c, o]) =>
          '<stop offset="' + v + '%" stop-color="' + c + '" stop-opacity="' + (o ?? 1) + '"/>',
      )
      .join('') +
    '</' +
    tag +
    '>'
  )
}
const url = (id) => 'url(#' + id + ')'
function wordmark(x, y, s) {
  // Geometric outlines maintain the same optical weight as the ESP family banner.
  const paths = [
    'M0 0H25V43L62 0H94L51 48L95 100H63L25 54V100H0Z',
    'M109 100V0H139L170 58L201 0H230V100H205V37L179 87H160L134 37V100Z',
    'M248 0H274V100H248Z',
    'M291 0H317L362 60V0H387V100H362L316 40V100H291Z',
    'M404 0H430V100H404Z',
  ]
  return group(
    'translate(' + x + ' ' + y + ') scale(' + s + ')',
    paths.map((d) => p(d, '#fcfcfc')).join(''),
  )
}
function raster(name, width, height, svg, size = width, grain = 0) {
  const source =
    '<svg xmlns="http://www.w3.org/2000/svg" width="' +
    width +
    '" height="' +
    height +
    '" viewBox="0 0 ' +
    width +
    ' ' +
    height +
    '">' +
    svg +
    '</svg>'
  const paint = new Resvg(source, {
    fitTo: { mode: 'width', value: size },
    font: { loadSystemFonts: false, fontFiles: fonts },
  })
  let buffer = paint.render().asPng()
  if (grain) {
    const pic = PNG.sync.read(buffer),
      next = random(361)
    for (let i = 0; i < pic.data.length; i += 4) {
      const noise = (next() + next() + next() - 1.5) * grain
      for (let j = 0; j < 3; j++)
        pic.data[i + j] = Math.min(255, Math.max(0, Math.round(pic.data[i + j] + noise)))
    }
    buffer = PNG.sync.write(pic, { colorType: 2 })
  }
  fs.writeFileSync(name + '.png', buffer)
}
module.exports = {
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
}
