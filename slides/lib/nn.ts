// Small, dependency-free MLP + Adam for live training in the browser.
// Used by every demo (GAN, DDPM, CFG, flow matching); no GPU needed.
import { gaussian, mulberry32 } from './rng'

export type Act = 'relu' | 'lrelu' | 'silu' | 'tanh'

function act(a: Act, x: number) {
  switch (a) {
    case 'relu': return x > 0 ? x : 0
    case 'lrelu': return x > 0 ? x : 0.2 * x
    case 'tanh': return Math.tanh(x)
    case 'silu': return x / (1 + Math.exp(-x))
  }
}
// Derivative; receives both the pre-activation (z) and the output (h).
function dact(a: Act, z: number, h: number) {
  switch (a) {
    case 'relu': return z > 0 ? 1 : 0
    case 'lrelu': return z > 0 ? 1 : 0.2
    case 'tanh': return 1 - h * h
    case 'silu': { const s = 1 / (1 + Math.exp(-z)); return s * (1 + z * (1 - s)) }
  }
}

function applyAct(a: Act, z: Float64Array, out: Float64Array) {
  const n = z.length
  if (a === 'lrelu') for (let j = 0; j < n; j++) { const v = z[j]; out[j] = v > 0 ? v : 0.2 * v }
  else if (a === 'relu') for (let j = 0; j < n; j++) { const v = z[j]; out[j] = v > 0 ? v : 0 }
  else for (let j = 0; j < n; j++) out[j] = act(a, z[j])
}
function applyDact(a: Act, z: Float64Array, h: Float64Array, d: Float64Array) {
  const n = d.length
  if (a === 'lrelu') for (let j = 0; j < n; j++) { if (z[j] <= 0) d[j] *= 0.2 }
  else if (a === 'relu') for (let j = 0; j < n; j++) { if (z[j] <= 0) d[j] = 0 }
  else for (let j = 0; j < n; j++) d[j] *= dact(a, z[j], h[j])
}

export class MLP {
  W: Float64Array[] = []
  b: Float64Array[] = []
  gW: Float64Array[] = []
  gb: Float64Array[] = []
  private zs: Float64Array[] = []
  private hs: Float64Array[] = []
  private n = 0

  constructor(public sizes: number[], public activation: Act = 'silu', seed = 1) {
    const rng = mulberry32(seed)
    for (let l = 0; l < sizes.length - 1; l++) {
      const fin = sizes[l], fout = sizes[l + 1]
      const std = Math.sqrt(2 / fin) * (l === sizes.length - 2 ? 0.5 : 1)
      this.W.push(Float64Array.from({ length: fin * fout }, () => gaussian(rng) * std))
      this.b.push(new Float64Array(fout))
      this.gW.push(new Float64Array(fin * fout))
      this.gb.push(new Float64Array(fout))
    }
  }

  get params() { return [...this.W, ...this.b] }
  get grads() { return [...this.gW, ...this.gb] }

  // X: n×in (row-major). The last layer is linear.
  forward(X: Float64Array, n: number, cache = true): Float64Array {
    let h = X
    if (cache) { this.n = n; this.hs = [X]; this.zs = [] }
    const L = this.W.length
    for (let l = 0; l < L; l++) {
      const fin = this.sizes[l], fout = this.sizes[l + 1], W = this.W[l], b = this.b[l]
      const z = new Float64Array(n * fout)
      for (let i = 0; i < n; i++) {
        const zi = i * fout, hi = i * fin
        for (let o = 0; o < fout; o++) z[zi + o] = b[o]
        for (let k = 0; k < fin; k++) {
          const v = h[hi + k]; if (v === 0) continue
          const wk = k * fout
          for (let o = 0; o < fout; o++) z[zi + o] += v * W[wk + o]
        }
      }
      if (l < L - 1) {
        const a = new Float64Array(z.length)
        applyAct(this.activation, z, a)
        if (cache) { this.zs.push(z); this.hs.push(a) }
        h = a
      }
      else { h = z }
    }
    return h
  }

  // dY: n×out loss gradient. ACCUMULATES parameter gradients and returns the input gradient.
  backward(dY: Float64Array, needInputGrad = true): Float64Array {
    const n = this.n, L = this.W.length
    let d = dY
    for (let l = L - 1; l >= 0; l--) {
      const fin = this.sizes[l], fout = this.sizes[l + 1], W = this.W[l], h = this.hs[l]
      const gW = this.gW[l], gb = this.gb[l]
      const wantIn = l > 0 || needInputGrad
      const dIn = wantIn ? new Float64Array(n * fin) : d
      for (let i = 0; i < n; i++) {
        const di = i * fout, hi = i * fin
        for (let o = 0; o < fout; o++) gb[o] += d[di + o]
        for (let k = 0; k < fin; k++) {
          const v = h[hi + k], wk = k * fout
          if (wantIn) {
            let s = 0
            for (let o = 0; o < fout; o++) { const g = d[di + o]; gW[wk + o] += v * g; s += W[wk + o] * g }
            dIn[hi + k] = s
          }
          else if (v !== 0) {
            for (let o = 0; o < fout; o++) gW[wk + o] += v * d[di + o]
          }
        }
      }
      if (l > 0) applyDact(this.activation, this.zs[l - 1], this.hs[l], dIn)
      d = dIn
    }
    return d
  }

  zeroGrad() { for (const g of this.grads) g.fill(0) }

  toJSON() { return { sizes: this.sizes, activation: this.activation, W: this.W.map(w => Array.from(w)), b: this.b.map(v => Array.from(v)) } }
  static fromJSON(o: { sizes: number[], activation: Act, W: number[][], b: number[][] }) {
    const m = new MLP(o.sizes, o.activation)
    o.W.forEach((w, i) => m.W[i].set(w)); o.b.forEach((v, i) => m.b[i].set(v))
    return m
  }
}

export class Adam {
  private m: Float64Array[]
  private v: Float64Array[]
  private t = 0
  constructor(private net: MLP, public lr = 1e-3, public b1 = 0.9, public b2 = 0.999, public eps = 1e-8) {
    this.m = net.params.map(p => new Float64Array(p.length))
    this.v = net.params.map(p => new Float64Array(p.length))
  }
  step() {
    this.t++
    const ps = this.net.params, gs = this.net.grads
    const c1 = 1 - this.b1 ** this.t, c2 = 1 - this.b2 ** this.t
    for (let i = 0; i < ps.length; i++) {
      const p = ps[i], g = gs[i], m = this.m[i], v = this.v[i]
      for (let j = 0; j < p.length; j++) {
        m[j] = this.b1 * m[j] + (1 - this.b1) * g[j]
        v[j] = this.b2 * v[j] + (1 - this.b2) * g[j] * g[j]
        p[j] -= this.lr * (m[j] / c1) / (Math.sqrt(v[j] / c2) + this.eps)
      }
    }
    this.net.zeroGrad()
  }
}

export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x))

// Flatten a Vec2 array into a Float64Array.
export function flat(pts: [number, number][]) {
  const a = new Float64Array(pts.length * 2)
  pts.forEach((p, i) => { a[2 * i] = p[0]; a[2 * i + 1] = p[1] })
  return a
}
