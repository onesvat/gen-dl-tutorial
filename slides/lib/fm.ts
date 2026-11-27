// 2D flow matching: velocity net v_θ(x_t, t), Euler sampling and in-browser training.
// Convention: t = 0 noise (x0 ~ N(0, I)), t = 1 data (x1);  x_t = (1−t)x0 + t·x1,  target v = x1 − x0.
// Network input matches ddpm.ts: [x, y, sin(f·t), cos(f·t)], f_k = exp(linspace(0, ln 200, 8)).
// Net.eps(x, n, t·T, −1, out) produces this input (Net divides t by T).
import { type DatasetName, sampleDataset } from './datasets'
import { Net, type NetJSON } from './ddpm'
import { Adam, MLP } from './nn'
import { gaussian, mulberry32 } from './rng'
import { T } from './schedules'

export const NFREQ = 8
export const FREQS = Float64Array.from({ length: NFREQ }, (_, k) => Math.exp((k / (NFREQ - 1)) * Math.log(200)))

export function noise(n: number, seed: number) {
  const rng = mulberry32(seed)
  return Float64Array.from({ length: 2 * n }, () => gaussian(rng))
}

// K Euler steps; returns K+1 frames (frame 0 = initial noise).
export function fmSample(net: Net, x0: Float64Array, K: number) {
  const n = x0.length / 2, x = Float64Array.from(x0), v = new Float64Array(2 * n)
  const frames = [Float32Array.from(x)]
  for (let i = 0; i < K; i++) {
    net.eps(x, n, (i / K) * T, -1, v)
    for (let j = 0; j < 2 * n; j++) x[j] += v[j] / K
    frames.push(Float32Array.from(x))
  }
  return frames
}

// In-browser trainer (runs in a worker). The EMA of the weights is copied into a Net.
export class FmTrainer {
  mlp = new MLP([2 + 2 * NFREQ, 64, 64, 64, 2], 'silu', 5)
  opt = new Adam(this.mlp, 2e-3)
  ema = this.mlp.params.map(p => Float64Array.from(p))
  iter = 0
  loss = NaN
  private seed = 100
  constructor(public data: DatasetName, public bs = 256) {}

  step() {
    const n = this.bs, rng = mulberry32(this.seed++ * 7919)
    const x1 = sampleDataset(this.data, n, this.seed * 31 + 1)
    const X = new Float64Array(n * (2 + 2 * NFREQ)), tgt = new Float64Array(2 * n)
    for (let i = 0; i < n; i++) {
      const t = rng(), a = gaussian(rng), b = gaussian(rng), r = i * (2 + 2 * NFREQ)
      X[r] = (1 - t) * a + t * x1[i][0]; X[r + 1] = (1 - t) * b + t * x1[i][1]
      for (let k = 0; k < NFREQ; k++) { X[r + 2 + k] = Math.sin(FREQS[k] * t); X[r + 2 + NFREQ + k] = Math.cos(FREQS[k] * t) }
      tgt[2 * i] = x1[i][0] - a; tgt[2 * i + 1] = x1[i][1] - b
    }
    const Y = this.mlp.forward(X, n)
    const dY = new Float64Array(2 * n)
    let L = 0
    for (let j = 0; j < 2 * n; j++) { const e = Y[j] - tgt[j]; L += e * e; dY[j] = (2 * e) / (2 * n) }
    this.mlp.backward(dY, false)
    this.opt.step()
    const ps = this.mlp.params, d = this.iter < 200 ? 0.2 : 0.02
    for (let i = 0; i < ps.length; i++) { const p = ps[i], e = this.ema[i]; for (let j = 0; j < p.length; j++) e[j] += d * (p[j] - e[j]) }
    this.loss = Number.isNaN(this.loss) ? L / (2 * n) : 0.98 * this.loss + 0.02 * (L / (2 * n))
    this.iter++
  }

  json(): NetJSON {
    const L = this.mlp.W.length
    return { sizes: this.mlp.sizes, W: this.ema.slice(0, L).map(w => Array.from(w)), b: this.ema.slice(L).map(w => Array.from(w)), nfreq: NFREQ }
  }
}
