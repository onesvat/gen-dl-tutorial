<script setup lang="ts">
// Classifier-free guidance playground: three overlapping Gaussian classes, one conditional ε-network.
// Noise is fixed (DDIM, η = 0) → as w changes, the same samples move continuously.
// Fidelity uses the true (analytic) classifier p(c|x); diversity = sample std / true class std.
import { onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { sampleGaussian } from '../lib/datasets'
import { Net, type NetJSON } from '../lib/ddpm'
import { DdpmPool } from '../lib/ddpmPool'
import { C, makeView, setupCanvas } from '../lib/plot'
import { isEn, t } from '../lib/i18n'

const W = 532, H = 532, N = 600, STEPS = 50, PROBE_T = 250
const COLORS = [C.data, '#1F8A70', '#7B3FA0']
const NAMES = ['A', 'B', 'C']
const URL_ = `${import.meta.env.BASE_URL}assets/ddpm/cfg.json`

const cls = ref(0)
const w = ref(1)
const st = reactive({ fid: NaN, div: NaN, dist: NaN, busy: false })
const probe = reactive({ on: false, x: 0, y: 0, eu: [0, 0], ec: [0, 0], eg: [0, 0] })

const cv = ref<HTMLCanvasElement>()
let ctx: CanvasRenderingContext2D
let pool: DdpmPool | null = null
let net: Net | null = null
let mu: number[][] = [], std = 0.65
let samples = new Float32Array()
const bg: { x: number, y: number, c: number }[] = []
// View centred at (0, 0.9): with large w, samples are pushed outward past class A.
const base = makeView(W, H, 4.4), OY = 0.9
const view = { ...base, y: (v: number) => base.y(v - OY), inv: (px: number, py: number) => { const [x, y] = base.inv(px, py); return [x, y + OY] as [number, number] } }

function post(x: number, y: number) {
  const l = mu.map(([a, b]) => Math.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * std * std)))
  const s = l.reduce((a, b) => a + b, 0)
  return l.map(v => v / s)
}

function arrow(x: number, y: number, dx: number, dy: number, color: string, label: string) {
  // length capped at 2.2 units (ε̃ gets very long for large w)
  const m = Math.hypot(dx, dy), L = Math.min(0.7, 2.2 / Math.max(m, 1e-9)), ex = x + dx * L, ey = y + dy * L
  const X0 = view.x(x), Y0 = view.y(y), X1 = view.x(ex), Y1 = view.y(ey)
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2.5
  ctx.beginPath(); ctx.moveTo(X0, Y0); ctx.lineTo(X1, Y1); ctx.stroke()
  const a = Math.atan2(Y1 - Y0, X1 - X0)
  ctx.beginPath(); ctx.moveTo(X1, Y1)
  ctx.lineTo(X1 - 9 * Math.cos(a - 0.4), Y1 - 9 * Math.sin(a - 0.4)); ctx.lineTo(X1 - 9 * Math.cos(a + 0.4), Y1 - 9 * Math.sin(a + 0.4)); ctx.fill()
  ctx.font = '600 11px "JetBrains Mono", monospace'; ctx.fillText(label, X1 + 5, Y1 - 4)
}

function draw() {
  ctx.fillStyle = C.card; ctx.fillRect(0, 0, W, H)
  // class regions: 1σ and 2σ circles
  mu.forEach(([a, b], c) => {
    ctx.strokeStyle = COLORS[c]; ctx.globalAlpha = c === cls.value ? 0.7 : 0.3; ctx.lineWidth = 1.2
    for (const r of [1, 2]) { ctx.setLineDash(r === 2 ? [4, 4] : []); ctx.beginPath(); ctx.arc(view.x(a), view.y(b), r * std * view.s, 0, 7); ctx.stroke() }
    ctx.setLineDash([])
  })
  for (const p of bg) { ctx.fillStyle = COLORS[p.c]; ctx.globalAlpha = 0.13; ctx.beginPath(); ctx.arc(view.x(p.x), view.y(p.y), 2, 0, 7); ctx.fill() }
  ctx.globalAlpha = 0.85; ctx.fillStyle = COLORS[cls.value]
  for (let i = 0; i < samples.length / 2; i++) { ctx.beginPath(); ctx.arc(view.x(samples[2 * i]), view.y(samples[2 * i + 1]), 2.6, 0, 7); ctx.fill() }
  ctx.globalAlpha = 1
  mu.forEach(([a, b], c) => {
    const lx = view.x(a * 1.95) - 5, ly = view.y(b * 1.95) + 5
    ctx.font = '700 15px "Inter", sans-serif'
    ctx.strokeStyle = C.card; ctx.lineWidth = 4.5; ctx.lineJoin = 'round'
    ctx.strokeText(NAMES[c], lx, ly)
    ctx.fillStyle = COLORS[c]
    ctx.fillText(NAMES[c], lx, ly)
  })
  if (probe.on) {
    // −ε direction = score direction (where density increases); √(1−ᾱ) scaling dropped
    arrow(probe.x, probe.y, -probe.eu[0], -probe.eu[1], C.noise, '∅')
    arrow(probe.x, probe.y, -probe.ec[0], -probe.ec[1], COLORS[cls.value], 'c')
    arrow(probe.x, probe.y, -probe.eg[0], -probe.eg[1], C.ink, 'w')
    ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(view.x(probe.x), view.y(probe.y), 4, 0, 7); ctx.fill()
  }
}

function metrics() {
  const n = samples.length / 2
  let pf = 0, mx = 0, my = 0
  for (let i = 0; i < n; i++) { const x = samples[2 * i], y = samples[2 * i + 1]; pf += post(x, y)[cls.value]; mx += x; my += y }
  mx /= n; my /= n
  let v = 0
  for (let i = 0; i < n; i++) v += (samples[2 * i] - mx) ** 2 + (samples[2 * i + 1] - my) ** 2
  st.fid = pf / n
  st.div = Math.sqrt(v / (2 * n)) / std
  st.dist = Math.hypot(mx - mu[cls.value][0], my - mu[cls.value][1])
}

function updateProbe() {
  if (!net || !probe.on) return
  const x = Float64Array.from([probe.x, probe.y]), eu = new Float64Array(2), ec = new Float64Array(2)
  net.eps(x, 1, PROBE_T, -1, eu); net.eps(x, 1, PROBE_T, cls.value, ec)
  probe.eu = [eu[0], eu[1]]; probe.ec = [ec[0], ec[1]]
  probe.eg = [eu[0] + w.value * (ec[0] - eu[0]), eu[1] + w.value * (ec[1] - eu[1])]
}

let pending = false, again = false
async function resample() {
  if (!pool) return
  if (pending) { again = true; return }
  pending = true; st.busy = true
  samples = await pool.run(URL_, { n: N, steps: STEPS, ddim: true, seed: 5, cls: cls.value, w: w.value }, 'last')
  pending = false
  if (again) { again = false; resample(); return }
  st.busy = false; metrics(); draw()
}

function onMove(e: PointerEvent) {
  const r = cv.value!.getBoundingClientRect()
  const [x, y] = view.inv(((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H)
  Object.assign(probe, { on: true, x, y }); updateProbe(); draw()
}
function onLeave() { probe.on = false; draw() }

watch([cls, w], () => { updateProbe(); draw(); resample() })

onMounted(async () => {
  ctx = setupCanvas(cv.value!, W, H)
  const j = await (await fetch(URL_)).json() as NetJSON
  net = new Net(j); mu = j.mu!; std = j.std!
  const g = sampleGaussian(450, 21)
  g.forEach(([a, b], i) => { const c = i % 3; bg.push({ x: mu[c][0] + std * a, y: mu[c][1] + std * b, c }) })
  pool = new DdpmPool()
  draw(); resample()
})
onUnmounted(() => pool?.dispose())
</script>

<template>
  <div class="demo flex gap-8 items-start mt-3">
    <canvas ref="cv" class="rounded-xl border border-[var(--c-line)] shrink-0" style="cursor: crosshair" @pointermove="onMove" @pointerleave="onLeave" />
    <div class="flex flex-col gap-5 flex-1 justify-between" style="max-width: 35rem; min-height: 532px">
      <div class="card roomy !py-5 flex flex-col gap-4">
        <div class="flex gap-2 items-center">
          <span class="text-[0.92rem] muted mr-1">{{ t('koşul c', 'condition c') }}</span>
          <button v-for="(n, i) in NAMES" :key="n" :style="cls === i ? { background: COLORS[i], borderColor: COLORS[i], color: 'white' } : { color: COLORS[i] }" @click="cls = i">{{ n }}</button>
        </div>
        <label class="text-[0.94rem]">w <input v-model.number="w" type="range" min="0" max="10" step="0.1" style="width: 16rem"> <span class="readout text-[0.94rem]"><b>{{ w.toFixed(1) }}</b></span></label>
        <div class="flex flex-wrap gap-2">
          <button :class="{ active: w === 0 }" @click="w = 0">0 · {{ t('koşulsuz', 'unconditional') }}</button>
          <button :class="{ active: w === 1 }" @click="w = 1">1 · {{ t('koşullu', 'conditional') }}</button>
          <button :class="{ active: w === 3 }" @click="w = 3">3</button>
          <button :class="{ active: w === 7.5 }" @click="w = 7.5">7.5 · {{ t('güçlü', 'strong') }}</button>
        </div>
      </div>
      <div class="card roomy !py-5 readout leading-relaxed text-[0.94rem] flex flex-col gap-2.5">
        <div>{{ t('sadakat', 'fidelity') }} p(c | x) <b class="data">{{ isNaN(st.fid) ? '…' : st.fid.toFixed(3) }}</b></div>
        <div class="flex items-center gap-2"><div class="h-3 rounded-sm" style="background: var(--c-data)" :style="{ width: `${(st.fid || 0) * 16}rem` }" /></div>
        <div>{{ t('çeşitlilik', 'diversity') }} σ̂ / σ <b :class="st.div < 0.85 ? 'noise' : ''">{{ isNaN(st.div) ? '…' : st.div.toFixed(2) }}</b></div>
        <div class="flex items-center gap-2"><div class="h-3 rounded-sm" style="background: var(--c-noise)" :style="{ width: `${Math.min(st.div || 0, 1.8) / 1.8 * 16}rem` }" /></div>
        <div><template v-if="isEn">distance of the mean to μ<sub>c</sub></template><template v-else>ortalamanın μ<sub>c</sub>'ye uzaklığı</template> <b>{{ isNaN(st.dist) ? '…' : st.dist.toFixed(2) }}</b></div>
        <div class="muted text-[0.86rem]">{{ N }} {{ t('örnek', 'samples') }} · DDIM {{ STEPS }} {{ t('adım', 'steps') }} · {{ 2 * STEPS }} {{ t('ağ çağrısı', 'network calls') }}</div>
      </div>
      <div class="mathbox roomy text-[0.9rem] muted leading-relaxed">
        <template v-if="isEn">Move the mouse: at t = {{ PROBE_T }}, <span class="noise">−ε<sub>∅</sub></span>, <b :style="{ color: COLORS[cls] }">−ε<sub>c</sub></b> and <b>−ε̃</b> (score directions).
        Circles: 1σ / 2σ regions of the true classes.</template>
        <template v-else>Fareyi gezdir: t = {{ PROBE_T }}'de <span class="noise">−ε<sub>∅</sub></span>, <b :style="{ color: COLORS[cls] }">−ε<sub>c</sub></b> ve <b>−ε̃</b> (score yönleri).
        Çemberler: gerçek sınıfların 1σ / 2σ bölgeleri.</template>
      </div>
    </div>
  </div>
</template>
