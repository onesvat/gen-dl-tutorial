// 2D DDPM: pretrained ε-network (precompute/ddpm_2d.py) + samplers.
// Network input [x, y, emb(t), (class one-hot)]; identical to the Python definition.
import { alphaBar, T } from './schedules'
import { gaussian, mulberry32 } from './rng'

export interface NetJSON { sizes: number[], W: number[][], b: number[][], nfreq: number, classes?: number, mu?: number[][], std?: number, sw1?: Record<string, number> }

export const AB = alphaBar('linear')

// Fast inference MLP: weights stored out×in (transposed), SiLU, linear last layer.
export class Net {
  W: Float64Array[] = []
  b: Float64Array[] = []
  sizes: number[]
  nfreq: number
  freqs: Float64Array
  private h: Float64Array
  private g: Float64Array
  constructor(j: NetJSON) {
    this.sizes = j.sizes
    this.nfreq = j.nfreq
    for (let l = 0; l < j.W.length; l++) {
      const fin = j.sizes[l], fout = j.sizes[l + 1], src = j.W[l], w = new Float64Array(fin * fout)
      for (let k = 0; k < fin; k++) for (let o = 0; o < fout; o++) w[o * fin + k] = src[k * fout + o]
      this.W.push(w); this.b.push(Float64Array.from(j.b[l]))
    }
    this.freqs = Float64Array.from({ length: j.nfreq }, (_, k) => Math.exp((k / (j.nfreq - 1)) * Math.log(200)))
    const m = Math.max(...j.sizes)
    this.h = new Float64Array(m); this.g = new Float64Array(m)
  }

  // x: n×2, t: shared timestep, cls: -1 = ∅ (unconditional). Result is written to out (n×2).
  eps(x: Float64Array, n: number, t: number, cls: number, out: Float64Array) {
    const L = this.W.length, s0 = this.sizes[0], nf = this.nfreq, tn = t / T
    const emb = new Float64Array(2 * nf)
    for (let k = 0; k < nf; k++) { emb[k] = Math.sin(this.freqs[k] * tn); emb[nf + k] = Math.cos(this.freqs[k] * tn) }
    for (let i = 0; i < n; i++) {
      let h = this.h, g = this.g
      h[0] = x[2 * i]; h[1] = x[2 * i + 1]
      for (let k = 0; k < 2 * nf; k++) h[2 + k] = emb[k]
      for (let k = 2 + 2 * nf; k < s0; k++) h[k] = (k - 2 - 2 * nf) === cls ? 1 : 0
      for (let l = 0; l < L; l++) {
        const fin = this.sizes[l], fout = this.sizes[l + 1], Wl = this.W[l], bl = this.b[l], last = l === L - 1
        for (let o = 0; o < fout; o++) {
          let s = bl[o]; const r = o * fin
          for (let k = 0; k < fin; k++) s += Wl[r + k] * h[k]
          g[o] = last ? s : s / (1 + Math.exp(-s))
        }
        const tmp = h; h = g; g = tmp
      }
      out[2 * i] = h[0]; out[2 * i + 1] = h[1]
    }
  }
}

// S-step respacing: 0 = τ_0 < τ_1 < … < τ_S = T
export function timesteps(steps: number) {
  const ts = new Set<number>()
  for (let i = 0; i <= steps; i++) ts.add(Math.round((i * T) / steps))
  return [...ts].sort((a, b) => a - b)
}

export interface SampleOpts { n: number, steps: number, ddim: boolean, seed: number, cls?: number, w?: number }

// Sampling; onFrame(k, x_t, x̂₀, t) is called at every step. k = 0 is the initial noise.
export function sample(net: Net, o: SampleOpts, onFrame?: (k: number, x: Float64Array, x0: Float64Array, t: number) => void) {
  const rng = mulberry32(o.seed), n = o.n, taus = timesteps(o.steps)
  const x = Float64Array.from({ length: 2 * n }, () => gaussian(rng))
  const e = new Float64Array(2 * n), ec = new Float64Array(2 * n), x0 = new Float64Array(2 * n)
  const cond = o.cls !== undefined && o.cls >= 0, w = o.w ?? 1
  for (let i = taus.length - 1, k = 0; i > 0; i--, k++) {
    const t = taus[i], s = taus[i - 1], at = AB[t], as = AB[s]
    net.eps(x, n, t, -1, e)
    if (cond) {
      net.eps(x, n, t, o.cls!, ec)
      for (let j = 0; j < 2 * n; j++) e[j] += w * (ec[j] - e[j]) // ε̃ = ε_∅ + w(ε_c − ε_∅)
    }
    const sa = Math.sqrt(at), s1a = Math.sqrt(1 - at)
    for (let j = 0; j < 2 * n; j++) x0[j] = (x[j] - s1a * e[j]) / sa
    onFrame?.(k, x, x0, t)
    if (o.ddim) {
      const p = Math.sqrt(as), q = Math.sqrt(1 - as)
      for (let j = 0; j < 2 * n; j++) x[j] = p * x0[j] + q * e[j]
    }
    else {
      // mean and variance (β̃) of q(x_s | x_t, x̂₀)
      const beta = 1 - at / as, c0 = (Math.sqrt(as) * beta) / (1 - at), ct = (Math.sqrt(at / as) * (1 - as)) / (1 - at)
      const sd = s > 0 ? Math.sqrt((beta * (1 - as)) / (1 - at)) : 0
      for (let j = 0; j < 2 * n; j++) x[j] = c0 * x0[j] + ct * x[j] + (sd ? sd * gaussian(rng) : 0)
    }
  }
  onFrame?.(taus.length - 1, x, x, 0)
  return x
}

// Sample quality (precision): what fraction of samples lies within δ of the data manifold?
// δ is calibrated so that 95% of an independent real sample falls inside → real data ≈ 95%.
export function precisionMeter(ref: Float32Array, cal: Float32Array) {
  const nn = (x: number, y: number) => {
    let b = Infinity
    for (let j = 0; j < ref.length; j += 2) { const d = (ref[j] - x) ** 2 + (ref[j + 1] - y) ** 2; if (d < b) b = d }
    return Math.sqrt(b)
  }
  const d = Array.from({ length: cal.length / 2 }, (_, i) => nn(cal[2 * i], cal[2 * i + 1])).sort((a, b) => a - b)
  const delta = d[Math.floor(0.95 * d.length)]
  return (x: Float32Array) => {
    let g = 0
    for (let i = 0; i < x.length / 2; i++) if (nn(x[2 * i], x[2 * i + 1]) <= delta) g++
    return g / (x.length / 2)
  }
}
