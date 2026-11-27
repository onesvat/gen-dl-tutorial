<script setup lang="ts">
// 2D DDPM sampling: walk back from noise to data with a pretrained ε-network.
// Shows live how sample quality (precision) degrades as the number of steps drops.
import { onMounted, onUnmounted, reactive, ref, shallowRef, watch } from 'vue'
import { DATASETS, type DatasetName, sampleDataset } from '../lib/datasets'
import { AB, precisionMeter } from '../lib/ddpm'
import { DdpmPool, type Frames } from '../lib/ddpmPool'
import { gauss8Coverage } from '../lib/gan'
import { C, lerpColor, makeView, setupCanvas } from '../lib/plot'
import { isEn, t } from '../lib/i18n'

const W = 386, H = 386, N = 600, NTRAJ = 14, MIN_MS = 2200
const STEPS = [1000, 100, 20, 10, 5]

const dataset = ref<DatasetName>('gauss8')
const steps = ref(1000)
const ddim = ref(false)
const showX0 = ref(true)
const showTraj = ref(true)
const k = ref(0) // frame being shown
const nFrames = ref(0)
const st = reactive({ running: false, ms: 0, prec: NaN, modes: -1, t: 1000 })
const history = shallowRef<{ label: string, prec: number }[]>([])

const cv = ref<HTMLCanvasElement>()
let ctx: CanvasRenderingContext2D
let pool: DdpmPool | null = null
let F: Frames | null = null
let ref1 = new Float32Array(), raf = 0
let meter: (x: Float32Array) => number = () => NaN
const view = makeView(W, H, 3.2)
const flat = (p: [number, number][]) => Float32Array.from(p.flat())

function setData() {
  const ref = flat(sampleDataset(dataset.value, 4000, 11))
  ref1 = ref.subarray(0, 2 * N)
  meter = precisionMeter(ref, flat(sampleDataset(dataset.value, 1000, 12)))
}

function draw() {
  ctx.fillStyle = C.card; ctx.fillRect(0, 0, W, H)
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1
  ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H); ctx.stroke()
  ctx.fillStyle = C.data; ctx.globalAlpha = 0.16
  for (let i = 0; i < N; i++) { ctx.beginPath(); ctx.arc(view.x(ref1[2 * i]), view.y(ref1[2 * i + 1]), 2, 0, 7); ctx.fill() }
  ctx.globalAlpha = 1
  if (!F || !F.x[k.value]) return
  const f = k.value, x = F.x[f], t = F.t[f]
  const sig = Math.sqrt(1 - AB[t])
  if (showTraj.value) {
    ctx.strokeStyle = C.ink; ctx.globalAlpha = 0.35; ctx.lineWidth = 1
    for (let p = 0; p < NTRAJ; p++) {
      ctx.beginPath()
      for (let j = 0; j <= f; j++) { const px = view.x(F.x[j][2 * p]), py = view.y(F.x[j][2 * p + 1]); j ? ctx.lineTo(px, py) : ctx.moveTo(px, py) }
      ctx.stroke()
    }
    ctx.globalAlpha = 1
  }
  if (showX0.value && t > 0) {
    const x0 = F.x0[f]
    ctx.fillStyle = C.data; ctx.globalAlpha = 0.45
    for (let i = 0; i < N; i++) {
      const a = Math.max(-3.4, Math.min(3.4, x0[2 * i])), b = Math.max(-3.4, Math.min(3.4, x0[2 * i + 1]))
      ctx.fillRect(view.x(a) - 1.2, view.y(b) - 1.2, 2.4, 2.4)
    }
    ctx.globalAlpha = 1
  }
  ctx.fillStyle = lerpColor(C.data, C.noise, sig); ctx.globalAlpha = 0.85
  for (let i = 0; i < N; i++) { ctx.beginPath(); ctx.arc(view.x(x[2 * i]), view.y(x[2 * i + 1]), 2.6, 0, 7); ctx.fill() }
  ctx.globalAlpha = 1
  if (showTraj.value) {
    ctx.strokeStyle = C.ink; ctx.lineWidth = 1.5
    for (let p = 0; p < NTRAJ; p++) { ctx.beginPath(); ctx.arc(view.x(x[2 * p]), view.y(x[2 * p + 1]), 4, 0, 7); ctx.stroke() }
  }
  st.t = t
}

function finish(out: Float32Array) {
  st.prec = meter(out)
  st.modes = dataset.value === 'gauss8' ? gauss8Coverage(Float64Array.from(out)).modes : -1
  const label = `${ddim.value ? 'DDIM' : 'DDPM'} · ${steps.value}`
  history.value = [...history.value.filter(h => h.label !== label), { label, prec: st.prec }].slice(-6)
}

async function run() {
  if (!pool) return
  cancelAnimationFrame(raf)
  if (st.running) pool.cancel()
  st.running = true; st.prec = NaN; st.modes = -1
  const S = steps.value, t0 = performance.now()
  let cursor = 0, last = t0, finalX: Float32Array | null = null
  F = null; k.value = 0; nFrames.value = 0
  const tick = (now: number) => {
    if (!F) { raf = requestAnimationFrame(tick); return }
    cursor = Math.max(0, Math.min(cursor + ((now - last) * S) / MIN_MS, F.ready - 1)); last = now
    k.value = Math.floor(cursor); draw()
    if (finalX && k.value >= F.t.length - 1) { nFrames.value = F.t.length; st.running = false; finish(finalX); return }
    raf = requestAnimationFrame(tick)
  }
  raf = requestAnimationFrame(tick)
  finalX = await pool.run(`${import.meta.env.BASE_URL}assets/ddpm/${dataset.value}.json`,
    { n: N, steps: S, ddim: ddim.value, seed: 7 }, 'all', (f) => { F = f })
  st.ms = performance.now() - t0
}

watch(dataset, () => { history.value = []; setData(); run() })
watch([showX0, showTraj, k], () => { if (!st.running) draw() })

onMounted(() => {
  ctx = setupCanvas(cv.value!, W, H)
  pool = new DdpmPool()
  setData(); draw()
})
onUnmounted(() => { cancelAnimationFrame(raf); pool?.dispose() })

</script>

<template>
  <div class="demo flex flex-col gap-3">
    <div class="flex gap-3.5 items-stretch">
      <canvas ref="cv" class="rounded-xl border border-[var(--c-line)] shrink-0" />
      <div class="card !p-3.5 flex flex-col justify-between flex-1 min-w-0">
        <div class="readout leading-relaxed text-[0.84rem] flex flex-col gap-1">
          <div>t = <b>{{ st.t }}</b></div>
          <div class="noise">√(1−ᾱ<sub>t</sub>) = <b>{{ Math.sqrt(1 - AB[st.t]).toFixed(3) }}</b></div>
          <div>{{ t('ağ çağrısı', 'network calls') }}: <b>{{ steps }}</b><template v-if="st.ms"> · {{ st.ms < 1000 ? `${st.ms.toFixed(0)} ms` : `${(st.ms / 1000).toFixed(1)} s` }}</template></div>
          <div>{{ t('veri üzerinde', 'on data') }}: <b :class="st.prec < 0.85 ? 'noise' : 'data'">{{ isNaN(st.prec) ? '…' : `${(st.prec * 100).toFixed(0)}%` }}</b> <span class="muted text-[0.76rem]">({{ t('hedef', 'target') }} 95%)</span></div>
          <div v-if="st.modes >= 0">{{ t('kapsanan mod', 'modes covered') }}: <b class="data">{{ st.modes }} / 8</b></div>
        </div>
        <div v-if="history.length" class="flex flex-col gap-1 my-1">
          <div v-for="h in history" :key="h.label" class="flex items-center gap-1.5 readout text-[0.74rem]">
            <span class="shrink-0" style="width: 5.2rem">{{ h.label }}</span>
            <div class="flex-1 h-2 rounded-sm overflow-hidden" style="background: var(--c-math)">
              <div class="h-full rounded-sm" :style="{ width: `${Math.min(100, h.prec * 100)}%`, background: h.prec < 0.85 ? 'var(--c-noise)' : 'var(--c-data)' }" />
            </div>
            <span class="shrink-0 w-8 text-right">{{ (h.prec * 100).toFixed(0) }}%</span>
          </div>
        </div>
        <div class="text-[0.78rem] muted leading-snug pt-2 border-t border-[var(--c-line)]">
          <div><span class="noise">●</span> x<sub>t</sub> ({{ t('renk: gürültü', 'colour: noise') }}) · <span class="data">■</span> x̂<sub>0</sub> {{ t('tahmini', 'estimate') }}</div>
          <div>{{ t('soluk mavi: gerçek veri', 'pale blue: real data') }}</div>
        </div>
      </div>
    </div>

    <div class="card !p-3 flex flex-col gap-2">
      <div class="flex items-center justify-between gap-2">
        <div class="flex gap-1">
          <button v-for="d in DATASETS" :key="d.id" class="!px-2.5 !py-1 !text-[0.78rem]" :class="{ active: dataset === d.id }" @click="dataset = d.id">{{ isEn ? d.labelEn : d.label }}</button>
        </div>
        <button class="primary shrink-0 !px-3 !py-1 !text-[0.8rem]" @click="run">▶ {{ t('örnekle', 'sample') }}</button>
      </div>
      <div class="flex items-center justify-between gap-2">
        <div class="flex gap-1 items-center">
          <span class="text-[0.78rem] muted mr-0.5">{{ t('adım', 'steps') }}</span>
          <button v-for="s in STEPS" :key="s" class="!px-2.5 !py-0.5 !text-[0.78rem]" :class="{ active: steps === s }" @click="steps = s; run()">{{ s }}</button>
        </div>
        <div class="flex gap-1">
          <button class="!px-2.5 !py-0.5 !text-[0.78rem]" :class="{ active: !ddim }" @click="ddim = false; run()">DDPM</button>
          <button class="!px-2.5 !py-0.5 !text-[0.78rem]" :class="{ active: ddim }" @click="ddim = true; run()">DDIM (ODE)</button>
        </div>
      </div>
      <div class="flex items-center gap-4">
        <label class="!text-[0.8rem]"><input v-model="showX0" type="checkbox"> <span class="data">x̂<sub>0</sub> {{ t('tahmini', 'estimate') }}</span></label>
        <label class="!text-[0.8rem]"><input v-model="showTraj" type="checkbox"> {{ t('yörünge', 'trajectory') }}</label>
        <label v-if="nFrames && !st.running" class="flex-1 ml-2 !text-[0.8rem]">{{ t('kare', 'frame') }} <input v-model.number="k" type="range" min="0" :max="nFrames - 1" step="1" class="flex-1" style="width: auto"></label>
      </div>
    </div>
  </div>
</template>
