// Runs GAN training off the main thread so the UI stays smooth.
import { Gan, type GanConfig, gauss8Coverage } from './gan'
import { sigmoid } from './nn'

let gan: Gan | null = null
let running = false
const GX = 56, GY = 44, R = 3.2 // grid for the D heat map

function snapshot() {
  if (!gan) return
  const samples = gan.sample(600)
  const grid = new Float64Array(GX * GY * 2)
  for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) {
    const k = j * GX + i
    grid[2 * k] = -R * (GX / GY) + (2 * R * (GX / GY) * (i + 0.5)) / GX
    grid[2 * k + 1] = R - (2 * R * (j + 0.5)) / GY
  }
  const logits = gan.D.forward(grid, GX * GY, false)
  const heat = Float64Array.from(logits, v => sigmoid(v))
  const cov = gauss8Coverage(gan.sample(1000, 7))
  postMessage({ iter: gan.iter, lossD: gan.lossD, lossG: gan.lossG, samples, heat, cov, GX, GY })
}

function loop() {
  if (!running || !gan) return
  const t0 = performance.now()
  while (performance.now() - t0 < 40) gan.step()
  snapshot()
  setTimeout(loop, 0)
}

onmessage = (e: MessageEvent) => {
  const m = e.data
  if (m.type === 'init') { gan = new Gan(m.cfg as GanConfig); snapshot() }
  else if (m.type === 'run') { if (!running) { running = true; loop() } }
  else if (m.type === 'pause') { running = false }
  else if (m.type === 'set' && gan) {
    if (m.lr !== undefined) { gan.optG.lr = m.lr; gan.optD.lr = m.lr }
    if (m.loss !== undefined) gan.cfg.loss = m.loss
  }
}
