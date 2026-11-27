<script setup lang="ts">
// Live GAN training: D's decision map, fake samples, mode coverage.
import { onMounted, onUnmounted, reactive, ref, shallowRef } from 'vue'
import { onSlideLeave } from '@slidev/client'
import type { GanConfig, GanLoss } from '../lib/gan'
import { sampleDataset } from '../lib/datasets'
import { C, setupCanvas } from '../lib/plot'
import { isEn, t } from '../lib/i18n'

const W = 620, H = 435, R = 3.2
const PRESETS: Record<string, { label: string, cfg: Partial<GanConfig> }> = {
  stable: { label: t('Ayar A: kararlı', 'Setting A: stable'), cfg: { zDim: 2 } },
  collapse: { label: t('Ayar B: dar modlar, z ∈ ℝ¹⁶', 'Setting B: narrow modes, z ∈ ℝ¹⁶'), cfg: { zDim: 16, modeStd: 0.05 } },
}
const preset = ref<keyof typeof PRESETS>('collapse')
const loss = ref<GanLoss>('nonsat')
const lr = ref(1e-3)
const running = ref(false)
const st = reactive({ iter: 0, lossD: 0, lossG: 0, modes: 0, quality: 0, counts: [] as number[] })
const history = shallowRef<number[]>([])

const cv = ref<HTMLCanvasElement>()
const spark = ref<HTMLCanvasElement>()
let ctx: CanvasRenderingContext2D, sctx: CanvasRenderingContext2D
let worker: Worker | null = null
let real: [number, number][] = []
const heatCanvas = document.createElement('canvas')

const X = (v: number) => W / 2 + v * (H / (2 * R))
const Y = (v: number) => H / 2 - v * (H / (2 * R))

function draw(d: { samples: Float64Array, heat: Float64Array, GX: number, GY: number }) {
  // Heat map: draw into a small image, then upscale smoothly (no grid lines).
  const img = new ImageData(d.GX, d.GY)
  const paper = [255, 253, 248], blue = [37, 86, 196], orange = [201, 98, 31]
  for (let k = 0; k < d.GX * d.GY; k++) {
    const p = d.heat[k], c = p > 0.5 ? blue : orange, a = Math.abs(p - 0.5) * 0.45
    for (let ch = 0; ch < 3; ch++) img.data[4 * k + ch] = paper[ch] + (c[ch] - paper[ch]) * a
    img.data[4 * k + 3] = 255
  }
  heatCanvas.width = d.GX; heatCanvas.height = d.GY
  heatCanvas.getContext('2d')!.putImageData(img, 0, 0)
  ctx.imageSmoothingEnabled = true
  ctx.drawImage(heatCanvas, 0, 0, W, H)
  ctx.fillStyle = C.data; ctx.globalAlpha = 0.35
  for (const [x, y] of real) { ctx.beginPath(); ctx.arc(X(x), Y(y), 2, 0, 7); ctx.fill() }
  ctx.globalAlpha = 0.85; ctx.fillStyle = C.noise
  for (let i = 0; i < d.samples.length / 2; i++) {
    const x = d.samples[2 * i], y = d.samples[2 * i + 1]
    ctx.beginPath(); ctx.arc(X(x), Y(y), 2.6, 0, 7); ctx.fill()
  }
  ctx.globalAlpha = 1
}

function drawSpark() {
  const w = 360, h = 76, hs = history.value
  sctx.fillStyle = C.card; sctx.fillRect(0, 0, w, h)
  sctx.strokeStyle = C.grid
  for (const m of [0, 4, 8]) { const y = h - 6 - (m / 8) * (h - 12); sctx.beginPath(); sctx.moveTo(0, y); sctx.lineTo(w, y); sctx.stroke() }
  if (hs.length < 2) return
  sctx.strokeStyle = C.ink; sctx.lineWidth = 2; sctx.beginPath()
  hs.forEach((m, i) => { const x = (i / Math.max(hs.length - 1, 1)) * w, y = h - 6 - (m / 8) * (h - 12); i ? sctx.lineTo(x, y) : sctx.moveTo(x, y) })
  sctx.stroke()
}

function reset() {
  worker?.terminate()
  running.value = false
  history.value = []
  const cfg: GanConfig = { dataset: 'gauss8', lr: lr.value, dSteps: 1, loss: loss.value, hidden: 64, seed: 1, batch: 64, ...PRESETS[preset.value].cfg }
  // Real data points (same mode width, for drawing only)
  const s = cfg.modeStd ?? 0.12
  real = sampleDataset('gauss8', 500, 5).map(([x, y]) => {
    const k = Math.round(Math.atan2(y, x) / (Math.PI / 4)), a = k * Math.PI / 4, cx = 2 * Math.cos(a), cy = 2 * Math.sin(a)
    return [cx + (x - cx) * s / 0.12, cy + (y - cy) * s / 0.12]
  })
  worker = new Worker(new URL('../lib/gan.worker.ts', import.meta.url), { type: 'module' })
  worker.onmessage = (e) => {
    const d = e.data
    Object.assign(st, { iter: d.iter, lossD: d.lossD, lossG: d.lossG, modes: d.cov.modes, quality: d.cov.quality, counts: d.cov.counts })
    if (d.iter > 0) history.value = [...history.value, d.cov.modes].slice(-400)
    draw(d); drawSpark()
  }
  worker.postMessage({ type: 'init', cfg })
}

function toggle() {
  running.value = !running.value
  worker?.postMessage({ type: running.value ? 'run' : 'pause' })
}
function setLr(v: number) { lr.value = v; worker?.postMessage({ type: 'set', lr: v }) }
function setLoss(v: GanLoss) { loss.value = v; worker?.postMessage({ type: 'set', loss: v }) }
function choose(p: keyof typeof PRESETS) { preset.value = p; reset() }

onMounted(() => {
  ctx = setupCanvas(cv.value!, W, H)
  sctx = setupCanvas(spark.value!, 360, 76)
  reset()
})
onSlideLeave(() => { if (running.value) toggle() })
onUnmounted(() => worker?.terminate())
</script>

<template>
  <div class="demo flex gap-7 items-start">
    <canvas ref="cv" class="rounded-xl border border-[var(--c-line)] shrink-0" />
    <div class="card flex flex-col gap-3 flex-1" style="max-width: 31rem">
      <div class="flex flex-col gap-1.5">
        <button v-for="(p, k) in PRESETS" :key="k" :class="{ active: preset === k }" @click="choose(k)">{{ p.label }}</button>
      </div>
      <div class="flex gap-2">
        <button class="primary flex-1" @click="toggle">{{ running ? t('⏸ durdur', '⏸ pause') : t('▶ eğit', '▶ train') }}</button>
        <button @click="reset">{{ t('↺ sıfırla', '↺ reset') }}</button>
      </div>
      <div class="readout leading-relaxed text-[0.86rem]">
        <div>{{ t('iterasyon', 'iteration') }} <b>{{ st.iter }}</b></div>
        <div>L<sub>D</sub> <b>{{ st.lossD.toFixed(3) }}</b> · L<sub>G</sub> <b>{{ st.lossG.toFixed(3) }}</b></div>
        <div>{{ t('kapsanan mod', 'modes covered') }} <b :class="st.modes < 6 ? 'noise' : 'data'">{{ st.modes }} / 8</b> · {{ t('kalite', 'quality') }} {{ (st.quality * 100).toFixed(0) }}%</div>
      </div>
      <div>
        <div class="text-[0.82rem] muted mb-1">{{ t('mod başına örnek', 'samples per mode') }}</div>
        <div class="flex items-end gap-1.5 h-10">
          <div v-for="(c, i) in st.counts" :key="i" class="flex-1 rounded-sm" :style="{ height: `${Math.min(100, c / 4)}%`, background: c >= 20 ? 'var(--c-data)' : 'var(--c-line)' }" />
        </div>
      </div>
      <div>
        <div class="text-[0.82rem] muted mb-1">{{ t('kapsanan mod sayısı (zaman)', 'modes covered (over time)') }}</div>
        <canvas ref="spark" class="rounded border border-[var(--c-line)] w-full" />
      </div>
      <div class="flex gap-2">
        <button class="flex-1" :class="{ active: loss === 'nonsat' }" @click="setLoss('nonsat')">−log D(G(z))</button>
        <button class="flex-1" :class="{ active: loss === 'sat' }" @click="setLoss('sat')">log(1−D(G(z)))</button>
      </div>
      <label>lr <input type="range" min="-4" max="-2.3" step="0.1" style="width: 12rem" :value="Math.log10(lr)" @input="setLr(10 ** +($event.target as HTMLInputElement).value)"> <span class="readout">{{ lr.toExponential(0) }}</span></label>
      <div class="text-[0.8rem] muted">{{ t('Arka plan', 'Background') }}: σ(D(x)); <span class="data">{{ t('mavi = “gerçek”', 'blue = “real”') }}</span>, <span class="noise">{{ t('turuncu = “sahte”', 'orange = “fake”') }}</span></div>
    </div>
  </div>
</template>
