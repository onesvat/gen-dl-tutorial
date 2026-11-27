import type { Vec2 } from './datasets'

export const C = {
  noise: '#C9621F',
  noiseText: '#B4531A',
  data: '#2556C4',
  ink: '#161B2E',
  muted: '#4A5064',
  grid: '#DDD8CC',
  paper: '#F6F4EE',
  card: '#FFFDF8',
}

// HiDPI-aware canvas setup; drawing coordinates are in CSS pixels.
export function setupCanvas(cv: HTMLCanvasElement, w: number, h: number) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  cv.width = Math.round(w * dpr)
  cv.height = Math.round(h * dpr)
  cv.style.width = `${w}px`
  cv.style.height = `${h}px`
  const ctx = cv.getContext('2d')!
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  return ctx
}

// Data space [-r, r]² → canvas pixels.
export function makeView(w: number, h: number, r = 3.2) {
  const s = Math.min(w, h) / (2 * r)
  return {
    s,
    x: (v: number) => w / 2 + v * s,
    y: (v: number) => h / 2 - v * s,
    inv: (px: number, py: number): Vec2 => [(px - w / 2) / s, -(py - h / 2) / s],
  }
}

export function lerpColor(a: string, b: string, t: number) {
  const pa = [1, 3, 5].map(i => Number.parseInt(a.slice(i, i + 2), 16))
  const pb = [1, 3, 5].map(i => Number.parseInt(b.slice(i, i + 2), 16))
  const m = pa.map((v, i) => Math.round(v + (pb[i] - v) * t))
  return `rgb(${m[0]},${m[1]},${m[2]})`
}

export function drawPoints(ctx: CanvasRenderingContext2D, pts: Vec2[], view: ReturnType<typeof makeView>, color: string, r = 2.6, alpha = 0.7) {
  ctx.fillStyle = color
  ctx.globalAlpha = alpha
  ctx.beginPath()
  for (const [x, y] of pts) {
    const px = view.x(x), py = view.y(y)
    ctx.moveTo(px + r, py)
    ctx.arc(px, py, r, 0, Math.PI * 2)
  }
  ctx.fill()
  ctx.globalAlpha = 1
}

export function drawAxes(ctx: CanvasRenderingContext2D, w: number, h: number) {
  ctx.strokeStyle = C.grid
  ctx.lineWidth = 1
  ctx.beginPath()
  ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2)
  ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h)
  ctx.stroke()
}

export function fmt(v: number, d = 3) {
  if (!Number.isFinite(v)) return '—'
  return v.toFixed(d)
}
