// Lightweight SVG plotting and diagram primitives for gen-dl-tutorial docs.
// Colour convention:
//   BLUE   (#20639b): real data / signal / target
//   ORANGE (#c9561b): noise / prior / model / generated
//   INK    (#1e293b): neural networks / operators / axes / text
//   MUTED  (#64748b): secondary labels / guides
//   GRID   (#e2e8f0): light gridlines

export const C = {
  blue: '#20639b',
  blueLight: '#dbeafe',
  orange: '#c9561b',
  orangeLight: '#ffedd5',
  teal: '#0f766e',
  purple: '#6d28d9',
  ink: '#1e293b',
  muted: '#64748b',
  grid: '#e2e8f0',
  bg: '#ffffff',
  panel: '#f8fafc',
}

export function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
}

export function mulberry32(seed) {
  let a = seed >>> 0
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function randn(rng) {
  const u1 = Math.max(1e-12, rng())
  const u2 = rng()
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2)
}

export function gaussPdf(x, mu = 0, sigma = 1) {
  const z = (x - mu) / sigma
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI))
}

export function erf(x) {
  const s = x < 0 ? -1 : 1
  x = Math.abs(x)
  const t = 1 / (1 + 0.3275911 * x)
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)
  return s * y
}

export function normCdf(x) {
  return 0.5 * (1 + erf(x / Math.SQRT2))
}

export function svgDoc(w, h, body, extraDefs = '') {
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" font-family="ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="${C.ink}"/>
    </marker>
    <marker id="arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="${C.orange}"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="${C.blue}"/>
    </marker>
    ${extraDefs}
  </defs>
  <rect x="0" y="0" width="${w}" height="${h}" fill="${C.bg}" rx="6"/>
  ${body}
</svg>
`
}

export function plotAxes({ x, y, w, h, xMin, xMax, yMin, yMax, xLabel = '', yLabel = '', title = '', xTicks = [], yTicks = [] }) {
  const sx = (v) => x + ((v - xMin) / (xMax - xMin)) * w
  const sy = (v) => y + h - ((v - yMin) / (yMax - yMin)) * h
  let out = `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${C.panel}" stroke="${C.grid}" stroke-width="1"/>`
  for (const t of xTicks) {
    const px = sx(t)
    out += `<line x1="${px.toFixed(1)}" y1="${y}" x2="${px.toFixed(1)}" y2="${y + h}" stroke="${C.grid}" stroke-width="1"/>`
    out += `<text x="${px.toFixed(1)}" y="${y + h + 15}" text-anchor="middle" font-size="11" fill="${C.muted}">${esc(t)}</text>`
  }
  for (const t of yTicks) {
    const py = sy(t)
    out += `<line x1="${x}" y1="${py.toFixed(1)}" x2="${x + w}" y2="${py.toFixed(1)}" stroke="${C.grid}" stroke-width="1"/>`
    out += `<text x="${x - 7}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="${C.muted}">${esc(t)}</text>`
  }
  out += `<line x1="${x}" y1="${y + h}" x2="${x + w}" y2="${y + h}" stroke="${C.ink}" stroke-width="1.2"/>`
  out += `<line x1="${x}" y1="${y}" x2="${x}" y2="${y + h}" stroke="${C.ink}" stroke-width="1.2"/>`
  if (title) out += `<text x="${(x + w / 2).toFixed(1)}" y="${y - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="${C.ink}">${esc(title)}</text>`
  if (xLabel) out += `<text x="${(x + w / 2).toFixed(1)}" y="${y + h + 33}" text-anchor="middle" font-size="12" fill="${C.ink}">${esc(xLabel)}</text>`
  if (yLabel) out += `<text x="${x - 36}" y="${(y + h / 2).toFixed(1)}" text-anchor="middle" font-size="12" fill="${C.ink}" transform="rotate(-90 ${x - 36} ${(y + h / 2).toFixed(1)})">${esc(yLabel)}</text>`
  return { out, sx, sy }
}

export function polyline(pts, sx, sy, { stroke = C.blue, width = 2, dash = '', opacity = 1 } = {}) {
  const d = pts.map(([px, py], i) => `${i === 0 ? 'M' : 'L'}${sx(px).toFixed(1)},${sy(py).toFixed(1)}`).join(' ')
  return `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${width}"${dash ? ` stroke-dasharray="${dash}"` : ''}${opacity < 1 ? ` opacity="${opacity}"` : ''}/>`
}

export function areaUnder(pts, sx, sy, y0, { fill = C.blue, opacity = 0.16 } = {}) {
  if (!pts.length) return ''
  const top = pts.map(([px, py], i) => `${i === 0 ? 'M' : 'L'}${sx(px).toFixed(1)},${sy(py).toFixed(1)}`).join(' ')
  const close = `L${sx(pts[pts.length - 1][0]).toFixed(1)},${sy(y0).toFixed(1)} L${sx(pts[0][0]).toFixed(1)},${sy(y0).toFixed(1)} Z`
  return `<path d="${top} ${close}" fill="${fill}" opacity="${opacity}"/>`
}

export function scatter(pts, sx, sy, { fill = C.blue, r = 2.6, opacity = 0.75, stroke = 'none' } = {}) {
  return pts.map(([px, py]) => `<circle cx="${sx(px).toFixed(1)}" cy="${sy(py).toFixed(1)}" r="${r}" fill="${fill}" opacity="${opacity}"${stroke !== 'none' ? ` stroke="${stroke}" stroke-width="0.7"` : ''}/>`).join('')
}

export function legend(x, y, items) {
  let out = `<g transform="translate(${x},${y})">`
  items.forEach((it, i) => {
    const yy = i * 18
    if (it.dot) {
      out += `<circle cx="8" cy="${yy}" r="4" fill="${it.color}"/>`
    } else {
      out += `<line x1="0" y1="${yy}" x2="18" y2="${yy}" stroke="${it.color}" stroke-width="2.2"${it.dash ? ` stroke-dasharray="${it.dash}"` : ''}/>`
    }
    out += `<text x="24" y="${yy + 4}" font-size="11" fill="${C.ink}">${esc(it.label)}</text>`
  })
  out += '</g>'
  return out
}

export function box(x, y, w, h, lines, { fill = '#ffffff', stroke = C.ink, textColor = C.ink, rx = 6, fontSize = 11.5, bold = false } = {}) {
  const arr = Array.isArray(lines) ? lines : [lines]
  const lineH = fontSize * 1.3
  const startY = y + h / 2 - ((arr.length - 1) * lineH) / 2 + fontSize * 0.35
  let out = `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="1.4"/>`
  arr.forEach((ln, i) => {
    out += `<text x="${(x + w / 2).toFixed(1)}" y="${(startY + i * lineH).toFixed(1)}" text-anchor="middle" font-size="${fontSize}"${bold && i === 0 ? ' font-weight="600"' : ''} fill="${textColor}">${esc(ln)}</text>`
  })
  return out
}

export function sampleMoons(n, rng, noise = 0.08) {
  const pts = []
  for (let i = 0; i < n; i++) {
    const top = i < n / 2
    const th = rng() * Math.PI
    const x = top ? Math.cos(th) : 1 - Math.cos(th)
    const y = top ? Math.sin(th) : 0.5 - Math.sin(th)
    pts.push([(x - 0.5) * 1.4 + randn(rng) * noise, (y - 0.25) * 1.4 + randn(rng) * noise])
  }
  return pts
}

export function sample8Gauss(n, rng, std = 0.16, radius = 1.8) {
  const pts = []
  for (let i = 0; i < n; i++) {
    const k = i % 8
    const ang = (k * Math.PI) / 4
    pts.push([radius * Math.cos(ang) + randn(rng) * std, radius * Math.sin(ang) + randn(rng) * std])
  }
  return pts
}
