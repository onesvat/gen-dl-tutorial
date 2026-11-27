// Trains the flow matching velocity net off the main thread; posts EMA weights every ~250 ms.
import { FmTrainer } from './fm'

let tr: FmTrainer | null = null
let running = false

function loop() {
  if (!running || !tr) return
  const t0 = performance.now()
  while (performance.now() - t0 < 250) tr.step()
  postMessage({ iter: tr.iter, loss: tr.loss, net: tr.json() })
  setTimeout(loop, 0)
}

onmessage = (e: MessageEvent) => {
  const m = e.data
  if (m.type === 'init') { tr = new FmTrainer(m.data); running = false }
  else if (m.type === 'run') { if (!running) { running = true; loop() } }
  else if (m.type === 'pause') running = false
}
