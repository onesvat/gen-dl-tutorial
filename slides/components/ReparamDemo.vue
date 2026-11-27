<script setup lang="ts">
// Reparameterisation: z = μ + σ·ε. The ε values are fixed; when μ, σ change, each z moves deterministically.
import { computed, onMounted, ref, watch } from 'vue'
import { C, fmt, setupCanvas } from '../lib/plot'
import { t } from '../lib/i18n'

const W = 720, H = 395
const mu = ref(0.5)
const sigma = ref(0.8)
const E_HI = 1.2 // highlighted sample
// Evenly spaced quantiles of the standard normal: a fixed set of ε values
const eps = Array.from({ length: 21 }, (_, i) => {
  const p = (i + 0.5) / 21
  // Simple inverse-erf approximation instead of Acklam's (good enough for a visual)
  const a = 0.147, x = 2 * p - 1, ln = Math.log(1 - x * x)
  const t1 = 2 / (Math.PI * a) + ln / 2
  return Math.SQRT2 * Math.sign(x) * Math.sqrt(Math.sqrt(t1 * t1 - ln / a) - t1)
})

const z = computed(() => mu.value + sigma.value * E_HI)
const klMu = computed(() => 0.5 * mu.value ** 2)
const klSig = computed(() => 0.5 * (sigma.value ** 2 - 1 - Math.log(sigma.value ** 2)))
const kl = computed(() => klMu.value + klSig.value)

const cv = ref<HTMLCanvasElement>()
let ctx: CanvasRenderingContext2D
const X = (v: number) => 20 + ((v + 4) / 8) * (W - 40)
const pdf = (v: number, m: number, s: number) => Math.exp(-0.5 * ((v - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI))

function draw() {
  if (!ctx) return
  ctx.fillStyle = C.card; ctx.fillRect(0, 0, W, H)
  const base = 215, top = 24, epsY = 345
  const pmax = Math.max(pdf(0, 0, 1), pdf(0, 0, sigma.value)) * 1.05
  const Y = (p: number) => base - (p / pmax) * (base - top)
  const curve = (m: number, s: number, col: string, fill: boolean) => {
    ctx.beginPath()
    for (let i = 0; i <= 200; i++) { const v = -4 + 8 * i / 200; i ? ctx.lineTo(X(v), Y(pdf(v, m, s))) : ctx.moveTo(X(v), Y(pdf(v, m, s))) }
    if (fill) { ctx.lineTo(X(4), base); ctx.lineTo(X(-4), base); ctx.closePath(); ctx.fillStyle = 'rgba(37,86,196,0.12)'; ctx.fill() }
    ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.stroke()
  }
  ctx.setLineDash([6, 5]); curve(0, 1, C.noise, false); ctx.setLineDash([])
  curve(mu.value, sigma.value, C.data, true)
  // rails
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1.5
  for (const y of [base, epsY]) { ctx.beginPath(); ctx.moveTo(10, y); ctx.lineTo(W - 10, y); ctx.stroke() }
  // ε → z mapping
  for (const e of eps) {
    const zx = X(mu.value + sigma.value * e)
    ctx.strokeStyle = 'rgba(74,80,100,0.25)'; ctx.lineWidth = 1.2
    ctx.beginPath(); ctx.moveTo(X(e), epsY); ctx.lineTo(zx, base); ctx.stroke()
    ctx.fillStyle = C.noise; ctx.beginPath(); ctx.arc(X(e), epsY, 4, 0, 7); ctx.fill()
    ctx.fillStyle = C.data; ctx.beginPath(); ctx.arc(zx, base, 4, 0, 7); ctx.fill()
  }
  const zx = X(z.value)
  ctx.strokeStyle = C.ink; ctx.lineWidth = 3
  ctx.beginPath(); ctx.moveTo(X(E_HI), epsY); ctx.lineTo(zx, base); ctx.stroke()
  ctx.fillStyle = C.ink
  ctx.beginPath(); ctx.arc(X(E_HI), epsY, 6.5, 0, 7); ctx.fill()
  ctx.beginPath(); ctx.arc(zx, base, 6.5, 0, 7); ctx.fill()
  ctx.font = '13px "JetBrains Mono Variable", monospace'; ctx.fillStyle = C.muted
  ctx.fillText(t('ε ~ N(0,1) (sabit örnekler)', 'ε ~ N(0,1) (fixed samples)'), 16, epsY + 28)
  ctx.fillText('z = μ + σ·ε', 16, base + 20)
}
watch([mu, sigma], draw)
onMounted(() => { ctx = setupCanvas(cv.value!, W, H); draw() })
</script>

<template>
  <div class="demo flex flex-col gap-3">
    <canvas ref="cv" class="rounded-xl border border-[var(--c-line)]" />
    <div class="demo-controls">
      <label>μ <input v-model.number="mu" type="range" min="-2" max="2" step="0.05" style="width: 11rem"> <span class="readout">{{ fmt(mu, 2) }}</span></label>
      <label>σ <input v-model.number="sigma" type="range" min="0.2" max="2" step="0.02" style="width: 11rem"> <span class="readout">{{ fmt(sigma, 2) }}</span></label>
      <button @click="mu = 0.5; sigma = 0.8">{{ t('örnek', 'example') }}</button>
      <button @click="mu = 0; sigma = 1">prior</button>
    </div>
    <div class="mathbox readout leading-relaxed text-[0.84rem]">
      <div>ε = 1.2 → z = {{ fmt(mu, 2) }} + {{ fmt(sigma, 2) }}·1.2 = <b>{{ fmt(z, 2) }}</b> · ∂z/∂μ = <b>1</b>, ∂z/∂σ = ε = <b>1.2</b></div>
      <div>KL = <span class="data">½μ²</span> + <span class="noise">½(σ²−1−ln σ²)</span> = {{ fmt(klMu) }} + {{ fmt(klSig) }} = <b>{{ fmt(kl) }}</b></div>
    </div>
  </div>
</template>
