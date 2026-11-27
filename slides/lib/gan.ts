// GAN training logic (UI-independent, testable).
import { Adam, flat, MLP, sigmoid } from './nn'
import { type DatasetName, sampleDataset } from './datasets'
import { gaussian, mulberry32 } from './rng'

export type GanLoss = 'nonsat' | 'sat'
export interface GanConfig { dataset: DatasetName, lr: number, dSteps: number, loss: GanLoss, hidden: number, seed: number, batch: number, zDim?: number, modeStd?: number }

export class Gan {
  G: MLP; D: MLP; optG: Adam; optD: Adam
  iter = 0; lossD = 0; lossG = 0; zDim: number
  private rng: () => number
  private pool: Float64Array
  private poolN = 4096

  constructor(public cfg: GanConfig) {
    this.zDim = cfg.zDim ?? 2
    this.G = new MLP([this.zDim, cfg.hidden, cfg.hidden, 2], 'lrelu', cfg.seed)
    this.D = new MLP([2, cfg.hidden, cfg.hidden, 1], 'lrelu', cfg.seed + 100)
    this.optG = new Adam(this.G, cfg.lr, 0.5, 0.999)
    this.optD = new Adam(this.D, cfg.lr, 0.5, 0.999)
    this.rng = mulberry32(cfg.seed + 7)
    this.pool = flat(sampleDataset(cfg.dataset, this.poolN, cfg.seed + 3))
    if (cfg.dataset === 'gauss8' && cfg.modeStd !== undefined) {
      // Change the mode width: centre, then rescale with the new std.
      for (let i = 0; i < this.poolN; i++) {
        const x = this.pool[2 * i], y = this.pool[2 * i + 1]
        const k = Math.round(Math.atan2(y, x) / (Math.PI / 4)), a = k * Math.PI / 4
        const cx = 2 * Math.cos(a), cy = 2 * Math.sin(a)
        this.pool[2 * i] = cx + (x - cx) * cfg.modeStd / 0.12
        this.pool[2 * i + 1] = cy + (y - cy) * cfg.modeStd / 0.12
      }
    }
  }

  private real(n: number) {
    const x = new Float64Array(n * 2)
    for (let i = 0; i < n; i++) { const j = Math.floor(this.rng() * this.poolN); x[2 * i] = this.pool[2 * j]; x[2 * i + 1] = this.pool[2 * j + 1] }
    return x
  }
  noise(n: number) { return Float64Array.from({ length: n * this.zDim }, () => gaussian(this.rng)) }

  step() {
    const n = this.cfg.batch
    // --- D steps: L_D = −E[log σ(D(x))] − E[log(1 − σ(D(G(z))))]
    for (let k = 0; k < this.cfg.dSteps; k++) {
      const xr = this.real(n), xf = this.G.forward(this.noise(n), n, false)
      let L = 0
      const lr = this.D.forward(xr, n), dr = new Float64Array(n)
      for (let i = 0; i < n; i++) { const s = sigmoid(lr[i]); dr[i] = (s - 1) / n; L -= Math.log(s + 1e-8) / n }
      this.D.backward(dr, false)
      const lf = this.D.forward(xf, n), df = new Float64Array(n)
      for (let i = 0; i < n; i++) { const s = sigmoid(lf[i]); df[i] = s / n; L -= Math.log(1 - s + 1e-8) / n }
      this.D.backward(df, false)
      this.optD.step()
      this.lossD = L
    }
    // --- G step: non-saturating (nonsat) −E[log σ(D(G(z)))] or saturating (sat) E[log(1 − σ(D(G(z))))]
    const z = this.noise(n), xf = this.G.forward(z, n), lf = this.D.forward(xf, n)
    const dl = new Float64Array(n); let L = 0
    for (let i = 0; i < n; i++) {
      const s = sigmoid(lf[i])
      if (this.cfg.loss === 'nonsat') { dl[i] = (s - 1) / n; L -= Math.log(s + 1e-8) / n }
      else { dl[i] = -s / n; L += Math.log(1 - s + 1e-8) / n }
    }
    const dx = this.D.backward(dl)
    this.D.zeroGrad() // D is not updated in this step
    this.G.backward(dx, false)
    this.optG.step()
    this.lossG = L
    this.iter++
  }

  sample(n: number, seed = 99) {
    const r = mulberry32(seed)
    const z = Float64Array.from({ length: n * this.zDim }, () => gaussian(r))
    return this.G.forward(z, n, false)
  }
}

// Coverage for the 8-Gaussian ring: a sample is "high quality" if its nearest centre is < 0.5 away;
// a mode is "covered" if it receives at least 2% of the samples.
export function gauss8Coverage(x: Float64Array) {
  const n = x.length / 2, cnt = new Array(8).fill(0); let good = 0
  for (let i = 0; i < n; i++) {
    let best = 0, bd = Infinity
    for (let k = 0; k < 8; k++) {
      const a = (2 * Math.PI * k) / 8, dx = x[2 * i] - 2 * Math.cos(a), dy = x[2 * i + 1] - 2 * Math.sin(a)
      const d = dx * dx + dy * dy; if (d < bd) { bd = d; best = k }
    }
    if (bd < 0.25) { good++; cnt[best]++ }
  }
  return { modes: cnt.filter(c => c >= 0.02 * n).length, quality: good / n, counts: cnt }
}
