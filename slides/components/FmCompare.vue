<script setup lang="ts">
// From the same initial noise: diffusion (DDIM = probability-flow ODE) and flow matching (Euler).
// Both networks have the same size (64×3 MLP); ε-net from precompute/ddpm_2d.py, v-net from precompute/fm_2d.py.
// "Sıfırdan eğit" (train from scratch): v_θ is trained in the browser (Web Worker) and the velocity field forms live.
import { onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { DATASETS, type DatasetName, sampleDataset } from '../lib/datasets'
import { Net, type NetJSON, precisionMeter, sample } from '../lib/ddpm'
import { fmSample, noise } from '../lib/fm'
import { C, makeView, setupCanvas } from '../lib/plot'
import { T } from '../lib/schedules'
import { isEn, t } from '../lib/i18n'

const S = 282, N = 400, NTRAJ = 22, SEED = 3, PLAY_MS = 2600
const STEPS = [1, 2, 4, 8, 16, 50]
const base = import.meta.env.BASE_URL

const dataset = ref<DatasetName>('moons')
const K = ref(8)
const showField = ref(true)
const u = ref(1) // playback progress (0 = noise, 1 = arrival)
const st = reactive({ pD: NaN, pF: NaN, gap: NaN, training: false, live: false, iter: 0, loss: NaN })

const cvD = ref<HTMLCanvasElement>(), cvF = ref<HTMLCanvasElement>()
let cD: CanvasRenderingContext2D, cF: CanvasRenderingContext2D
let epsNet: Net | null = null, velNet: Net | null = null, preNet: Net | null = null
let FD: Float32Array[] = [], FF: Float32Array[] = []
let refPts = new Float32Array(), meter: (x: Float32Array) => number = () => NaN
let worker: Worker | null = null, raf = 0, busy = false
const view = makeView(S, S, 3.4)
const flat = (p: [number, number][]) => Float32Array.from(p.flat())
const x0 = noise(N, SEED)

async function load() {
  const [e, v] = await Promise.all([`ddpm/${dataset.value}`, `fm/${dataset.value}`].map(async p => (await fetch(`${base}assets/${p}.json`)).json() as Promise<NetJSON>))
  epsNet = new Net(e); preNet = new Net(v)
  if (!st.live) velNet = preNet
  const r = flat(sampleDataset(dataset.value, 4000, 11))
  refPts = r.subarray(0, 2 * 500)
  meter = precisionMeter(r, flat(sampleDataset(dataset.value, 1000, 12)))
}

function runDiff() {
  if (!epsNet) return
  const fr: Float32Array[] = []
  sample(epsNet, { n: N, steps: K.value, ddim: true, seed: SEED }, (_k, x) => fr.push(Float32Array.from(x)))
  FD = fr.slice(0, K.value + 1)
  st.pD = meter(FD[FD.length - 1])
}
function runFm() {
  if (!velNet) return
  FF = fmSample(velNet, x0, K.value)
  const a = FF[FF.length - 1], b = FD[FD.length - 1]
  st.pF = meter(a)
  const d = Array.from({ length: N }, (_, i) => Math.hypot(a[2 * i] - b[2 * i], a[2 * i + 1] - b[2 * i + 1])).sort((p, q) => p - q)
  st.gap = d[N >> 1]
}

// interpolate the frame index by progress
function at(F: Float32Array[], i: number) {
  const f = u.value * (F.length - 1), a = Math.floor(f), b = Math.min(F.length - 1, a + 1), w = f - a
  return [F[a][2 * i] * (1 - w) + F[b][2 * i] * w, F[a][2 * i + 1] * (1 - w) + F[b][2 * i + 1] * w]
}

function panel(ctx: CanvasRenderingContext2D, F: Float32Array[], field: boolean) {
  ctx.fillStyle = C.card; ctx.fillRect(0, 0, S, S)
  ctx.fillStyle = C.data; ctx.globalAlpha = 0.14
  for (let i = 0; i < refPts.length / 2; i++) { ctx.beginPath(); ctx.arc(view.x(refPts[2 * i]), view.y(refPts[2 * i + 1]), 2, 0, 7); ctx.fill() }
  ctx.globalAlpha = 1
  if (!F.length) return
  if (field && velNet) {
    // v_θ(x, t) arrows; t = playback time. Length = 0.15·v (displacement over Δt = 0.15)
    const G = 15, n = G * G, X = new Float64Array(2 * n), V = new Float64Array(2 * n)
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) { const k = j * G + i; X[2 * k] = -3.2 + (6.4 * (i + 0.5)) / G; X[2 * k + 1] = -3.2 + (6.4 * (j + 0.5)) / G }
    velNet.eps(X, n, Math.min(u.value, 0.999) * T, -1, V)
    ctx.strokeStyle = C.noise; ctx.globalAlpha = 0.55; ctx.lineWidth = 1.2
    for (let k = 0; k < n; k++) {
      const px = view.x(X[2 * k]), py = view.y(X[2 * k + 1])
      let dx = 0.15 * V[2 * k] * view.s, dy = -0.15 * V[2 * k + 1] * view.s
      const L = Math.hypot(dx, dy); if (L > 22) { dx *= 22 / L; dy *= 22 / L }
      const a = Math.atan2(dy, dx)
      ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px + dx, py + dy)
      ctx.lineTo(px + dx - 4 * Math.cos(a - 0.5), py + dy - 4 * Math.sin(a - 0.5))
      ctx.moveTo(px + dx, py + dy); ctx.lineTo(px + dx - 4 * Math.cos(a + 0.5), py + dy - 4 * Math.sin(a + 0.5)); ctx.stroke()
    }
    ctx.globalAlpha = 1
  }
  // trajectories (with step markers)
  const fEnd = u.value * (F.length - 1)
  ctx.strokeStyle = C.ink; ctx.lineWidth = 1.1; ctx.globalAlpha = 0.55
  for (let p = 0; p < NTRAJ; p++) {
    ctx.beginPath(); ctx.moveTo(view.x(F[0][2 * p]), view.y(F[0][2 * p + 1]))
    for (let j = 1; j <= Math.floor(fEnd); j++) ctx.lineTo(view.x(F[j][2 * p]), view.y(F[j][2 * p + 1]))
    const [x, y] = at(F, p); ctx.lineTo(view.x(x), view.y(y)); ctx.stroke()
  }
  ctx.globalAlpha = 1
  ctx.fillStyle = C.noise
  for (let p = 0; p < NTRAJ; p++) { ctx.beginPath(); ctx.arc(view.x(F[0][2 * p]), view.y(F[0][2 * p + 1]), 2.6, 0, 7); ctx.fill() }
  const col = u.value >= 1 ? C.data : C.ink
  ctx.fillStyle = col; ctx.globalAlpha = 0.8
  for (let i = 0; i < N; i++) { const [x, y] = at(F, i); ctx.beginPath(); ctx.arc(view.x(x), view.y(y), 2.2, 0, 7); ctx.fill() }
  ctx.globalAlpha = 1
}
function draw() { panel(cD, FD, false); panel(cF, FF, showField.value) }

async function recompute() {
  if (busy) return
  busy = true
  await new Promise(r => setTimeout(r, 0))
  runDiff(); runFm(); draw()
  busy = false
}

function play() {
  cancelAnimationFrame(raf)
  const t0 = performance.now()
  const step = (now: number) => { u.value = Math.min(1, (now - t0) / PLAY_MS); draw(); if (u.value < 1) raf = requestAnimationFrame(step) }
  raf = requestAnimationFrame(step)
}

function train() {
  if (st.training) { worker?.postMessage({ type: 'pause' }); st.training = false; return }
  if (!worker) {
    worker = new Worker(new URL('../lib/fm.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = (e) => {
      st.iter = e.data.iter; st.loss = e.data.loss
      velNet = new Net(e.data.net)
      runFm(); draw()
    }
    worker.postMessage({ type: 'init', data: dataset.value })
  }
  st.live = true; st.training = true; u.value = 1
  worker.postMessage({ type: 'run' })
}
function usePretrained() {
  worker?.terminate(); worker = null
  Object.assign(st, { training: false, live: false, iter: 0, loss: NaN })
  velNet = preNet; runFm(); draw()
}

watch(dataset, async () => { usePretrained(); await load(); velNet = preNet; u.value = 1; recompute() })
watch(K, () => { u.value = 1; recompute() })
watch(showField, draw)
onMounted(async () => {
  cD = setupCanvas(cvD.value!, S, S); cF = setupCanvas(cvF.value!, S, S)
  await load(); recompute()
})
onUnmounted(() => { cancelAnimationFrame(raf); worker?.terminate() })
const pct = (v: number) => Number.isNaN(v) ? '–' : `${Math.round(100 * v)}%`
</script>

<template>
  <div class="demo flex flex-col gap-2.5">
    <div class="flex justify-center items-start gap-12">
      <div class="flex flex-col items-center gap-1">
        <div class="readout text-[0.88rem]"><b>Diffusion</b> · DDIM (ODE), {{ t('ε-ağı', 'ε-network') }}</div>
        <canvas ref="cvD" class="rounded-xl" style="border: 1.5px solid var(--c-line)" />
        <div class="readout text-[0.9rem]">{{ t('veri üzerinde', 'on data') }} <b>{{ pct(st.pD) }}</b></div>
      </div>
      <div class="flex flex-col items-center gap-1">
        <div class="readout text-[0.88rem]"><b>Flow matching</b> · Euler, {{ t('v-ağı', 'v-network') }} <span v-if="st.live" class="noise">({{ t('canlı eğitilen', 'trained live') }})</span></div>
        <canvas ref="cvF" class="rounded-xl" style="border: 1.5px solid var(--c-line)" />
        <div class="readout text-[0.9rem]">{{ t('veri üzerinde', 'on data') }} <b class="data">{{ pct(st.pF) }}</b></div>
      </div>
    </div>

    <div class="card !py-2.5 !px-4 flex flex-col gap-2">
      <div class="flex items-center justify-between gap-3 flex-wrap">
        <div class="flex gap-1.5 items-center">
          <button v-for="d in DATASETS" :key="d.id" :class="{ active: dataset === d.id }" @click="dataset = d.id">{{ isEn ? d.labelEn : d.label }}</button>
        </div>
        <div class="flex gap-1 items-center">
          <span class="text-[0.82rem] muted mr-1 whitespace-nowrap">{{ t('adım K', 'steps K') }}</span>
          <button v-for="k in STEPS" :key="k" :class="{ active: K === k }" @click="K = k">{{ k }}</button>
        </div>
        <div class="flex gap-2.5 items-center">
          <button class="primary" @click="play">{{ t('▶ oynat', '▶ play') }}</button>
          <label><input v-model="showField" type="checkbox"> {{ t('hız alanı', 'velocity field') }}</label>
        </div>
      </div>

      <div class="flex items-center justify-between gap-4">
        <div class="flex items-center gap-2.5 flex-1">
          <input v-model.number="u" type="range" min="0" max="1" step="0.01" class="flex-1" style="width: auto; max-width: 15rem" @input="draw">
          <span class="readout text-[0.84rem] whitespace-nowrap">t = <b>{{ u.toFixed(2) }}</b> <span class="muted">(DDIM {{ Math.round(u * K) }}/{{ K }})</span></span>
        </div>
        <div class="readout text-[0.84rem] whitespace-nowrap">
          {{ t('medyan fark', 'median gap') }}: <b>{{ Number.isNaN(st.gap) ? '–' : st.gap.toFixed(2) }}</b>
          <span v-if="st.live" class="ml-3">iter <b>{{ st.iter }}</b> · {{ t('kayıp', 'loss') }} <b>{{ st.loss.toFixed(3) }}</b></span>
        </div>
        <div class="flex gap-1.5 items-center shrink-0">
          <button :class="{ active: st.training }" @click="train">{{ st.training ? t('❚❚ durdur', '❚❚ pause') : t('▶ v_θ sıfırdan eğit', '▶ train v_θ from scratch') }}</button>
          <button v-if="st.live" @click="usePretrained">{{ t('hazır ağ', 'pretrained net') }}</button>
        </div>
      </div>

      <div class="text-[0.78rem] muted leading-snug pt-1 border-t border-[var(--c-line)]">
        <span class="noise">●</span>
        <template v-if="isEn">Orange: same initial noise · Black lines: paths of 22 samples (corners = steps) · Orange arrows: v<sub>θ</sub>(x, t) velocity field.</template>
        <template v-else>Turuncu: aynı başlangıç gürültüsü · Siyah çizgiler: 22 örneğin yolu (köşeler = adımlar) · Turuncu oklar: v<sub>θ</sub>(x, t) hız alanı.</template>
      </div>
    </div>
  </div>
</template>
