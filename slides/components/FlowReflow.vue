<script setup lang="ts">
// 1D crossing pairs and reflow (rectified flow).
// Noise x0 ~ N(0, 1) (t = 0), data x1 ~ ½N(−2, 0.3²) + ½N(2, 0.3²) (t = 1).
// 1) Independent coupling: pair lines cross; v_θ learns the average at crossings → the marginal path bends.
// 2) Reflow: retrain on (x0, Φ(x0)) pairs → pairs no longer cross → paths straighten → one step is enough.
// The network is trained in the browser (nn.ts, 32×3 SiLU), input [x, sin(f t), cos(f t)].
import { onMounted, onUnmounted, reactive, ref } from 'vue'
import { FREQS, NFREQ } from '../lib/fm'
import { Adam, MLP } from '../lib/nn'
import { C, setupCanvas } from '../lib/plot'
import { gaussian, mulberry32 } from '../lib/rng'
import { isEn, t } from '../lib/i18n'

const W = 750, H = 428, ML = 78, MR = 78, MT = 16, MB = 28, R = 3.6
const IN = 1 + 2 * NFREQ, BS = 256, ITERS = 2000, NTR = 36
const X = (t: number) => ML + t * (W - ML - MR)
const Y = (x: number) => MT + (1 - (x + R) / (2 * R)) * (H - MT - MB)
const MU = 2, SD = 0.3

const cv = ref<HTMLCanvasElement>()
let ctx: CanvasRenderingContext2D
let net = new MLP([IN, 32, 32, 32, 1], 'silu', 3)
let opt = new Adam(net, 3e-3)
const st = reactive({ stage: 0, training: false, iter: 0, loss: NaN, v05: NaN, cross: NaN, err1: NaN, K: 100 })
let phase0 = 0 // iteration at which this training round started (for the lr schedule)
let rng = mulberry32(7)
let pairs: [number, number][] = [] // pairs being shown
let bank: { x: Float64Array, y: Float64Array } | null = null // reflow: x0 grid → Φ(x0)
let raf = 0
const x0s = Array.from({ length: NTR }, (_, i) => -2.4 + (4.8 * (i + 0.5)) / NTR)

const data = (r: () => number) => (r() < 0.5 ? -MU : MU) + SD * gaussian(r)

function feats(xs: Float64Array, t: Float64Array | number) {
  const n = xs.length, F = new Float64Array(n * IN)
  for (let i = 0; i < n; i++) {
    const tt = typeof t === 'number' ? t : t[i], r = i * IN
    F[r] = xs[i]
    for (let k = 0; k < NFREQ; k++) { F[r + 1 + k] = Math.sin(FREQS[k] * tt); F[r + 1 + NFREQ + k] = Math.cos(FREQS[k] * tt) }
  }
  return F
}
const vel = (xs: Float64Array, t: number) => net.forward(feats(xs, t), xs.length, false)

function flow(xs: number[], K: number) {
  const x = Float64Array.from(xs), path = [Float64Array.from(x)]
  for (let k = 0; k < K; k++) { const v = vel(x, k / K); for (let i = 0; i < x.length; i++) x[i] += v[i] / K; path.push(Float64Array.from(x)) }
  return path
}
const phi = (x0: number) => { // linear interpolation on the grid (a 1D flow is monotone)
  const b = bank!, g = (x0 + 5) / 10 * (b.x.length - 1), i = Math.max(0, Math.min(b.x.length - 2, Math.floor(g))), w = g - i
  return b.y[i] * (1 - w) + b.y[i + 1] * w
}

function pairSample(): [number, number] {
  const a = gaussian(rng)
  return [a, bank ? phi(a) : data(rng)]
}

function step() {
  const xs = new Float64Array(BS), ts = new Float64Array(BS), tg = new Float64Array(BS)
  for (let i = 0; i < BS; i++) {
    const [a, b] = pairSample(), t = rng()
    xs[i] = (1 - t) * a + t * b; ts[i] = t; tg[i] = b - a
  }
  const prog = (st.iter - phase0) / ITERS
  opt.lr = 3e-4 + 2.7e-3 * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, prog)))
  const y = net.forward(feats(xs, ts), BS), d = new Float64Array(BS)
  let L = 0
  for (let i = 0; i < BS; i++) { const e = y[i] - tg[i]; L += e * e; d[i] = (2 * e) / BS }
  net.backward(d, false); opt.step()
  st.loss = Number.isNaN(st.loss) ? L / BS : 0.97 * st.loss + 0.03 * (L / BS)
  st.iter++
}

function measure() {
  st.v05 = vel(Float64Array.of(0), 0.5)[0]
  const p100 = flow(x0s, 100), p1 = flow(x0s, 1)
  st.err1 = x0s.reduce((s, _, i) => s + Math.abs(p1[1][i] - p100[100][i]), 0) / NTR
}

function crossFrac(ps: [number, number][]) {
  let c = 0, n = 0
  for (let i = 0; i < ps.length; i++) for (let j = i + 1; j < ps.length; j++) { n++; if ((ps[i][0] - ps[j][0]) * (ps[i][1] - ps[j][1]) < 0) c++ }
  return c / n
}

function newPairs() {
  const r = mulberry32(99)
  pairs = Array.from({ length: 40 }, () => { const a = gaussian(r); return [a, bank ? phi(a) : data(r)] as [number, number] })
  if (!bank) pairs.push([-2, 2], [2, -2])
  st.cross = crossFrac(pairs)
}

function density(f: (x: number) => number, x0: number, dir: 1 | -1, col: string) {
  ctx.beginPath()
  for (let i = 0; i <= 140; i++) { const x = -R + (2 * R * i) / 140, w = f(x) * 55; i ? ctx.lineTo(x0 + dir * w, Y(x)) : ctx.moveTo(x0 + dir * w, Y(x)) }
  ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke()
}

function draw() {
  ctx.fillStyle = C.card; ctx.fillRect(0, 0, W, H)
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1
  for (const v of [-2, 0, 2]) { ctx.beginPath(); ctx.moveTo(ML, Y(v)); ctx.lineTo(W - MR, Y(v)); ctx.stroke() }
  ctx.fillStyle = C.muted; ctx.font = '12px "JetBrains Mono", monospace'
  for (const t of [0, 0.5, 1]) ctx.fillText(`t=${t}`, X(t) - 14, H - 6)
  const g = (x: number, m: number, s: number) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI))
  density(x => g(x, 0, 1), X(0) - 4, -1, C.noise)
  density(x => 0.5 * g(x, -MU, SD) * 0.3 + 0.5 * g(x, MU, SD) * 0.3, X(1) + 4, 1, C.data)
  // pair lines
  for (const [k, [a, b]] of pairs.entries()) {
    const hl = !bank && k >= 40
    ctx.strokeStyle = hl ? C.noise : C.muted; ctx.globalAlpha = hl ? 0.95 : 0.22; ctx.lineWidth = hl ? 2.5 : 1
    ctx.beginPath(); ctx.moveTo(X(0), Y(a)); ctx.lineTo(X(1), Y(b)); ctx.stroke()
  }
  ctx.globalAlpha = 1
  if (!bank && st.stage === 0) { ctx.fillStyle = C.noiseText; ctx.font = '600 11px "JetBrains Mono", monospace'; ctx.fillText('v=+4', X(0.18), Y(-0.9)); ctx.fillText('v=−4', X(0.18), Y(0.9) + 10) }
  // learned paths
  if (st.stage > 0) {
    const P = flow(x0s, st.K)
    ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.globalAlpha = 0.8
    for (let i = 0; i < NTR; i++) {
      ctx.beginPath()
      P.forEach((p, k) => { const x = X(k / st.K), y = Y(p[i]); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y) })
      ctx.stroke()
    }
    ctx.globalAlpha = 1
    ctx.fillStyle = C.data
    for (let i = 0; i < NTR; i++) { ctx.beginPath(); ctx.arc(X(1), Y(P[st.K][i]), 3, 0, 7); ctx.fill() }
    // v_θ(0, 0.5)
    ctx.fillStyle = C.noise; ctx.beginPath(); ctx.arc(X(0.5), Y(0), 5, 0, 7); ctx.fill()
  }
}

function train(onDone: () => void) {
  st.training = true
  const t0 = st.iter
  phase0 = t0
  const tick = () => {
    const s = performance.now()
    while (performance.now() - s < 14 && st.iter - t0 < ITERS) step()
    if ((st.iter - t0) % 50 < 20) { measure(); draw() }
    if (st.iter - t0 < ITERS) raf = requestAnimationFrame(tick)
    else { st.training = false; measure(); draw(); onDone() }
  }
  raf = requestAnimationFrame(tick)
}

function trainIndependent() {
  if (st.training) return
  st.stage = 1; train(() => {})
}
function reflow() {
  if (st.training || st.stage === 0) return
  // Φ(x0) on the grid with the current flow (100 Euler steps) → new (non-crossing) pairs
  const G = 201, xs = Array.from({ length: G }, (_, i) => -5 + (10 * i) / (G - 1))
  const P = flow(xs, 100)
  bank = { x: Float64Array.from(xs), y: Float64Array.from(P[100]) }
  newPairs(); st.stage++
  train(() => {})
}
function reset() {
  cancelAnimationFrame(raf)
  net = new MLP([IN, 32, 32, 32, 1], 'silu', 3); opt = new Adam(net, 3e-3); rng = mulberry32(7)
  bank = null; Object.assign(st, { stage: 0, training: false, iter: 0, loss: NaN, v05: NaN, err1: NaN, K: 100 })
  newPairs(); draw()
}
function setK(k: number) { st.K = k; draw() }

onMounted(() => { ctx = setupCanvas(cv.value!, W, H); newPairs(); draw() })
onUnmounted(() => cancelAnimationFrame(raf))
const f2 = (v: number) => Number.isNaN(v) ? '–' : v.toFixed(2)
</script>

<template>
  <div class="demo flex gap-6 items-start mt-3">
    <canvas ref="cv" class="rounded-xl shrink-0" style="border: 1.5px solid var(--c-line)" />
    <div class="card roomy !py-5 flex flex-col justify-between gap-3.5 flex-1" style="min-height: 428px">
      <div class="flex flex-wrap gap-2">
        <button :disabled="st.training || st.stage > 0" @click="trainIndependent">{{ t('1 · v_θ eğit (bağımsız çiftler)', '1 · train v_θ (independent pairs)') }}</button>
        <button :disabled="st.training || st.stage === 0" @click="reflow">2 · Reflow {{ st.stage >= 1 ? `#${st.stage}` : '' }}</button>
        <button @click="reset">↺</button>
      </div>
      <div class="flex gap-1.5 items-center"><span class="text-[0.86rem] muted mr-1">{{ t('Euler adımı', 'Euler steps') }}</span>
        <button v-for="k in [1, 2, 4, 100]" :key="k" :class="{ active: st.K === k }" @click="setK(k)">{{ k }}</button></div>
      <div class="readout leading-relaxed text-[0.9rem] flex flex-col gap-1.5">
        <div>{{ t('aşama', 'stage') }}: <b>{{ st.stage === 0 ? t('eşleşmeler (eğitim yok)', 'pairings (no training)') : st.stage === 1 ? t('1-akış (bağımsız)', '1-flow (independent)') : t(`${st.stage - 1}. reflow`, `reflow ${st.stage - 1}`) }}</b></div>
        <div>{{ t('kesişen çift oranı', 'crossing pair fraction') }}: <b :class="st.cross > 0.01 ? 'noise' : 'data'">{{ (100 * st.cross).toFixed(0) }}%</b></div>
        <div>iter <b>{{ st.iter }}</b> · {{ t('kayıp', 'loss') }} <b>{{ f2(st.loss) }}</b></div>
        <div>v<sub>θ</sub>(x=0, t=0.5) = <b class="noise">{{ f2(st.v05) }}</b> <span class="muted">({{ t('analitik', 'analytic') }} v* = 0)</span></div>
        <div>{{ t('1 adım hatası', '1-step error') }} |Φ<sub>1</sub> − Φ<sub>100</sub>|: <b :class="st.err1 < 0.15 ? 'data' : 'noise'">{{ f2(st.err1) }}</b></div>
      </div>
      <div class="text-[0.86rem] muted leading-snug">
        <template v-if="isEn">Grey: straight lines of the training pairs (x₀, x₁). Black: paths of the learned flow. Orange dot: (t=0.5, x=0). After reflow the loss drops to ≈0: only one target passes through each x<sub>t</sub>.</template>
        <template v-else>Gri: eğitim çiftleri (x₀, x₁) düz çizgileri. Siyah: öğrenilen akışın yolları. Turuncu nokta: (t=0.5, x=0). Kayıp reflow'dan sonra ≈0'a iner: her x<sub>t</sub>'den tek hedef geçer.</template>
      </div>
    </div>
  </div>
</template>
