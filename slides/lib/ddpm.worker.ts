// Samples one slice of particles and posts every step to the main thread.
// Particles are independent, so slices run in parallel in separate workers.
import { Net, type NetJSON, sample, type SampleOpts } from './ddpm'

const cache = new Map<string, Net>()

async function load(url: string) {
  let n = cache.get(url)
  if (!n) { n = new Net(await (await fetch(url)).json() as NetJSON); cache.set(url, n) }
  return n
}

onmessage = async (e: MessageEvent) => {
  const { job, url, opts, frames } = e.data as { job: number, url: string, opts: SampleOpts, frames: 'all' | 'last' }
  const net = await load(url)
  const x = sample(net, opts, frames === 'all'
    ? (k, xt, x0, t) => {
        const a = Float32Array.from(xt), b = Float32Array.from(x0)
        postMessage({ job, k, t, x: a, x0: b }, [a.buffer, b.buffer] as any)
      }
    : undefined)
  const f = Float32Array.from(x)
  postMessage({ job, done: true, x: f }, [f.buffer] as any)
}
