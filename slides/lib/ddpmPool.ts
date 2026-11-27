// Worker pool: splits n particles into K slices and merges the steps back into full frames.
import type { SampleOpts } from './ddpm'

export interface Frames { t: number[], x: Float32Array[], x0: Float32Array[], ready: number }

export class DdpmPool {
  private workers: Worker[] = []
  private job = 0
  constructor(private k = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 4) - 1))) { this.spawn() }

  private spawn() {
    this.workers = Array.from({ length: this.k }, () => new Worker(new URL('./ddpm.worker.ts', import.meta.url), { type: 'module' }))
  }

  // Cancel the running job (if workers are busy, restarting them is the fastest way).
  cancel() { this.workers.forEach(w => w.terminate()); this.spawn() }
  dispose() { this.workers.forEach(w => w.terminate()); this.workers = [] }

  run(url: string, opts: SampleOpts, frames: 'all' | 'last', onFrame?: (f: Frames) => void): Promise<Float32Array> {
    const job = ++this.job, K = this.workers.length, n = opts.n
    const sizes = Array.from({ length: K }, (_, c) => Math.floor(n / K) + (c < n % K ? 1 : 0))
    const offs = sizes.map((_, c) => sizes.slice(0, c).reduce((a, b) => a + b, 0))
    const F: Frames = { t: [], x: [], x0: [], ready: 0 }
    const cnt: number[] = []
    const out = new Float32Array(2 * n)
    let done = 0
    return new Promise((resolve) => {
      this.workers.forEach((w, c) => {
        w.onmessage = (e) => {
          const d = e.data
          if (d.job !== job) return
          if (d.done) {
            out.set(d.x, 2 * offs[c])
            if (++done === K) resolve(out)
            return
          }
          if (!F.x[d.k]) { F.x[d.k] = new Float32Array(2 * n); F.x0[d.k] = new Float32Array(2 * n); F.t[d.k] = d.t; cnt[d.k] = 0 }
          F.x[d.k].set(d.x, 2 * offs[c]); F.x0[d.k].set(d.x0, 2 * offs[c])
          if (++cnt[d.k] === K) {
            while (cnt[F.ready] === K) F.ready++
            onFrame?.(F)
          }
        }
        w.postMessage({ job, url, frames, opts: { ...opts, n: sizes[c], seed: opts.seed * 131 + c } })
      })
    })
  }
}
