<script setup lang="ts">
// Forward process: x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε, on a real image and a 1D distribution.
import { computed, onMounted, ref, watch } from 'vue'
import { onSlideLeave } from '@slidev/client'
import { gaussian, mulberry32 } from '../lib/rng'
import { alphaBar, type ScheduleName, T } from '../lib/schedules'
import { C, fmt, setupCanvas } from '../lib/plot'
import { t as tr } from '../lib/i18n'

const IMG = 240 // image side (px)
const PW = 450, PH = 224 // curve plot
const HW = 450, HH = 180 // histogram

const t = ref(0)
const schedule = ref<ScheduleName>('linear')
const ab = { linear: alphaBar('linear'), cosine: alphaBar('cosine') }
const a = computed(() => ab[schedule.value][t.value])
const snr = computed(() => a.value / (1 - a.value))

const imgCv = ref<HTMLCanvasElement>()
const plotCv = ref<HTMLCanvasElement>()
const histCv = ref<HTMLCanvasElement>()
let ictx: CanvasRenderingContext2D, pctx: CanvasRenderingContext2D, hctx: CanvasRenderingContext2D
let x0: Float32Array | null = null // [-1, 1], RGB
const rng = mulberry32(11)
const eps = Float32Array.from({ length: IMG * IMG * 3 }, () => gaussian(rng))
const out = new ImageData(IMG, IMG)
// 1D: bimodal data resembling black/white pixels (±0.8)
const N1 = 6000
const d0 = Float32Array.from({ length: N1 }, () => (rng() < 0.5 ? -0.8 : 0.8) + 0.08 * gaussian(rng))
const e1 = Float32Array.from({ length: N1 }, () => gaussian(rng))

function proceduralImage(): Float32Array {
  // Without a photo: a sun, mountains and a sky gradient.
  const c = document.createElement('canvas'); c.width = c.height = IMG
  const g = c.getContext('2d')!
  const sky = g.createLinearGradient(0, 0, 0, IMG); sky.addColorStop(0, '#2b5fb8'); sky.addColorStop(1, '#f2c48a')
  g.fillStyle = sky; g.fillRect(0, 0, IMG, IMG)
  g.fillStyle = '#f6e27a'; g.beginPath(); g.arc(140, 70, 28, 0, 7); g.fill()
  g.fillStyle = '#3c3f58'; g.beginPath(); g.moveTo(0, 150); g.lineTo(60, 80); g.lineTo(120, 150); g.fill()
  g.fillStyle = '#23263a'; g.beginPath(); g.moveTo(60, 200); g.lineTo(150, 100); g.lineTo(240, 200); g.fill()
  return toArray(g)
}
function toArray(g: CanvasRenderingContext2D) {
  const d = g.getImageData(0, 0, IMG, IMG).data
  const arr = new Float32Array(IMG * IMG * 3)
  for (let i = 0; i < IMG * IMG; i++) for (let k = 0; k < 3; k++) arr[i * 3 + k] = d[i * 4 + k] / 127.5 - 1
  return arr
}
// Order: the photo (assets/foto.jpg) → SD 1.5 Galata image → drawn scene
async function loadImage() {
  for (const src of ['assets/foto.jpg', 'assets/sd/galata_sd15.png']) {
    const im = new Image()
    im.src = `${import.meta.env.BASE_URL}${src}`
    try {
      await im.decode()
      const c = document.createElement('canvas'); c.width = c.height = IMG
      const g = c.getContext('2d')!
      const s = Math.min(im.width, im.height)
      g.drawImage(im, (im.width - s) / 2, (im.height - s) / 2, s, s, 0, 0, IMG, IMG)
      x0 = toArray(g)
      return
    }
    catch {}
  }
  x0 = proceduralImage()
}

function drawImage() {
  if (!x0 || !ictx) return
  const sa = Math.sqrt(a.value), sn = Math.sqrt(1 - a.value)
  for (let i = 0; i < IMG * IMG; i++) {
    for (let k = 0; k < 3; k++) {
      const v = sa * x0[i * 3 + k] + sn * eps[i * 3 + k]
      out.data[i * 4 + k] = Math.max(0, Math.min(255, (v + 1) * 127.5))
    }
    out.data[i * 4 + 3] = 255
  }
  const c = document.createElement('canvas'); c.width = c.height = IMG
  c.getContext('2d')!.putImageData(out, 0, 0)
  ictx.imageSmoothingEnabled = false
  ictx.drawImage(c, 0, 0, IMG, IMG)
}

function drawPlot() {
  const g = pctx; if (!g) return
  g.fillStyle = C.card; g.fillRect(0, 0, PW, PH)
  const X = (tt: number) => 10 + (tt / T) * (PW - 20)
  const Y = (v: number) => PH - 10 - v * (PH - 20)
  g.strokeStyle = C.grid; g.lineWidth = 1
  for (const v of [0, 0.5, 1]) { g.beginPath(); g.moveTo(10, Y(v)); g.lineTo(PW - 10, Y(v)); g.stroke() }
  const curve = (arr: Float64Array, f: (v: number) => number, col: string, dash: number[]) => {
    g.strokeStyle = col; g.setLineDash(dash); g.lineWidth = dash.length ? 1.5 : 3; g.beginPath()
    for (let tt = 0; tt <= T; tt += 5) { const p = [X(tt), Y(f(arr[tt]))]; tt ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]) }
    g.stroke(); g.setLineDash([])
  }
  const other = schedule.value === 'linear' ? ab.cosine : ab.linear
  curve(other, v => Math.sqrt(v), C.data, [4, 4])
  curve(other, v => Math.sqrt(1 - v), C.noise, [4, 4])
  curve(ab[schedule.value], v => Math.sqrt(v), C.data, [])
  curve(ab[schedule.value], v => Math.sqrt(1 - v), C.noise, [])
  g.strokeStyle = C.ink; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(t.value), 6); g.lineTo(X(t.value), PH - 6); g.stroke()
  for (const [v, col] of [[Math.sqrt(a.value), C.data], [Math.sqrt(1 - a.value), C.noise]] as const) {
    g.fillStyle = col; g.beginPath(); g.arc(X(t.value), Y(v), 5, 0, 7); g.fill()
  }
}

function drawHist() {
  const g = hctx; if (!g) return
  g.fillStyle = C.card; g.fillRect(0, 0, HW, HH)
  const bins = 80, lo = -3.5, hi = 3.5, cnt = new Float32Array(bins)
  const sa = Math.sqrt(a.value), sn = Math.sqrt(1 - a.value)
  for (let i = 0; i < N1; i++) {
    const v = sa * d0[i] + sn * e1[i]
    const b = Math.floor(((v - lo) / (hi - lo)) * bins)
    if (b >= 0 && b < bins) cnt[b]++
  }
  const bw = (HW - 20) / bins
  const dens = (c: number) => c / (N1 * ((hi - lo) / bins))
  const Y = (d: number) => HH - 8 - Math.min(d, 2.2) / 2.2 * (HH - 16)
  g.fillStyle = C.data; g.globalAlpha = 0.55 + 0.4 * sa
  for (let b = 0; b < bins; b++) g.fillRect(10 + b * bw, Y(dens(cnt[b])), bw - 1, HH - 8 - Y(dens(cnt[b])))
  g.globalAlpha = 1
  g.strokeStyle = C.noise; g.setLineDash([5, 4]); g.lineWidth = 2; g.beginPath()
  for (let i = 0; i <= 200; i++) {
    const v = lo + (hi - lo) * i / 200, p = Math.exp(-v * v / 2) / Math.sqrt(2 * Math.PI)
    const px = 10 + (v - lo) / (hi - lo) * (HW - 20); i ? g.lineTo(px, Y(p)) : g.moveTo(px, Y(p))
  }
  g.stroke(); g.setLineDash([])
}

function drawAll() { drawImage(); drawPlot(); drawHist() }

let raf = 0
function play() {
  cancelAnimationFrame(raf)
  if (t.value >= T) t.value = 0
  const step = () => { t.value = Math.min(T, t.value + 6); if (t.value < T) raf = requestAnimationFrame(step) }
  raf = requestAnimationFrame(step)
}
onSlideLeave(() => cancelAnimationFrame(raf))

watch([t, schedule], drawAll)
onMounted(async () => {
  ictx = setupCanvas(imgCv.value!, IMG, IMG)
  pctx = setupCanvas(plotCv.value!, PW, PH)
  hctx = setupCanvas(histCv.value!, HW, HH)
  await loadImage(); drawAll()
})
</script>

<template>
  <div class="demo grid grid-cols-[240px_450px] gap-x-5 gap-y-3.5 items-start">
    <div class="flex flex-col gap-3.5">
      <canvas ref="imgCv" class="rounded-xl border border-[var(--c-line)]" style="width:240px;height:240px" />
      <div class="card readout !p-4 leading-relaxed text-[0.92rem] flex flex-col gap-1">
        <div>t = <b>{{ t }}</b></div>
        <div>ᾱ<sub>t</sub> = <b>{{ fmt(a, 4) }}</b></div>
        <div class="data">√ᾱ<sub>t</sub> = <b>{{ fmt(Math.sqrt(a)) }}</b></div>
        <div class="noise">√(1−ᾱ<sub>t</sub>) = <b>{{ fmt(Math.sqrt(1 - a)) }}</b></div>
        <div>SNR = <b>{{ !isFinite(snr) ? '∞' : snr > 100 ? snr.toFixed(0) : fmt(snr) }}</b><template v-if="isFinite(snr)"> <span class="muted">({{ (10 * Math.log10(snr)).toFixed(0) }} dB)</span></template></div>
      </div>
    </div>
    <div class="flex flex-col gap-1.5">
      <div class="text-[0.82rem] muted">{{ tr('katsayılar', 'coefficients') }} · <span class="data">√ᾱ<sub>t</sub></span>, <span class="noise">√(1−ᾱ<sub>t</sub>)</span> ({{ tr('kesikli: diğer takvim', 'dashed: other schedule') }})</div>
      <canvas ref="plotCv" class="rounded-xl border border-[var(--c-line)]" />
      <div class="text-[0.82rem] muted mt-1.5">{{ tr('1B iki modlu veri', '1D bimodal data') }} q(x<sub>t</sub>) · <span class="noise">{{ tr('kesikli', 'dashed') }}: N(0, 1)</span></div>
      <canvas ref="histCv" class="rounded-xl border border-[var(--c-line)]" />
    </div>
    <div class="demo-controls col-span-2 card !py-2.5 !px-3.5 justify-between">
      <button class="primary" @click="play">{{ tr('▶ gürültü ekle', '▶ add noise') }}</button>
      <label class="flex-1 mx-2">t <input v-model.number="t" type="range" min="0" :max="T" step="1" class="flex-1" style="width: auto"></label>
      <div class="flex gap-1.5">
        <button :class="{ active: schedule === 'linear' }" @click="schedule = 'linear'">{{ tr('lineer β', 'linear β') }}</button>
        <button :class="{ active: schedule === 'cosine' }" @click="schedule = 'cosine'">cosine</button>
      </div>
    </div>
  </div>
</template>
