<script setup lang="ts">
// Single pixel: forward step and how an error in ε̂ propagates to x̂₀ (gain √(1−ᾱ)/√ᾱ).
import { computed, onMounted, ref, watch } from 'vue'
import { alphaBar, T } from '../lib/schedules'
import { C, fmt, setupCanvas } from '../lib/plot'
import { isEn, t as tr } from '../lib/i18n'

const ab = alphaBar('linear')
const x0 = ref(2.0)
const eps = ref(0.5)
const t = ref(500)
const delta = ref(-0.05)

const a = computed(() => ab[t.value])
const sa = computed(() => Math.sqrt(a.value))
const sn = computed(() => Math.sqrt(1 - a.value))
const xt = computed(() => sa.value * x0.value + sn.value * eps.value)
const epsHat = computed(() => eps.value + delta.value)
const x0Hat = computed(() => (xt.value - sn.value * epsHat.value) / sa.value)
const x0Err = computed(() => { const e = x0Hat.value - x0.value; return Math.abs(e) < 5e-4 ? 0 : e })
const gain = computed(() => sn.value / sa.value)

const W = 540, H = 375
const cv = ref<HTMLCanvasElement>()
let ctx: CanvasRenderingContext2D
function draw() {
  if (!ctx) return
  ctx.fillStyle = C.card; ctx.fillRect(0, 0, W, H)
  // error gain √(1−ᾱ)/√ᾱ on a log10 scale
  const lo = -2, hi = 2.5
  const X = (tt: number) => 46 + (tt / T) * (W - 76)
  const Y = (g: number) => H - 36 - ((Math.log10(g) - lo) / (hi - lo)) * (H - 54)
  ctx.strokeStyle = C.grid; ctx.fillStyle = C.muted; ctx.font = '12.5px "JetBrains Mono Variable", monospace'
  for (const g of [0.01, 0.1, 1, 10, 100]) {
    ctx.beginPath(); ctx.moveTo(46, Y(g)); ctx.lineTo(W - 30, Y(g)); ctx.stroke()
    ctx.fillText(g >= 1 ? `${g}×` : `${g}`, 4, Y(g) + 4)
  }
  ctx.textAlign = 'center'
  for (const tt of [0, 250, 500, 750, 1000]) {
    ctx.beginPath(); ctx.moveTo(X(tt), 14); ctx.lineTo(X(tt), H - 34); ctx.stroke()
    ctx.fillText(`t=${tt}`, X(tt), H - 12)
  }
  ctx.textAlign = 'left'
  ctx.strokeStyle = C.noise; ctx.lineWidth = 3; ctx.beginPath()
  for (let tt = 1; tt <= T; tt += 4) {
    const g = Math.sqrt(1 - ab[tt]) / Math.sqrt(ab[tt])
    tt === 1 ? ctx.moveTo(X(tt), Y(g)) : ctx.lineTo(X(tt), Y(Math.min(g, 10 ** hi)))
  }
  ctx.stroke()
  ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(X(t.value), Y(Math.min(gain.value, 10 ** hi)), 6, 0, 7); ctx.fill()
}
watch([t], draw)
onMounted(() => { ctx = setupCanvas(cv.value!, W, H); draw() })
</script>

<template>
  <div class="demo grid grid-cols-2 gap-8 items-start mt-5">
    <div class="flex flex-col gap-5">
      <div class="card roomy !py-5 flex flex-col gap-4">
        <label class="text-[0.94rem]"><span class="w-24">x₀</span> <input v-model.number="x0" type="range" min="-3" max="3" step="0.1" style="width: 15rem"> <span class="readout text-[0.94rem]">{{ fmt(x0, 1) }}</span></label>
        <label class="text-[0.94rem]"><span class="w-24">ε</span> <input v-model.number="eps" type="range" min="-2" max="2" step="0.05" style="width: 15rem"> <span class="readout text-[0.94rem]">{{ fmt(eps, 2) }}</span></label>
        <label class="text-[0.94rem]"><span class="w-24">t</span> <input v-model.number="t" type="range" min="1" :max="T" step="1" style="width: 15rem"> <span class="readout text-[0.94rem]">{{ t }}</span></label>
        <label class="text-[0.94rem]"><span class="w-24">{{ tr('ε̂ hatası δ', 'ε̂ error δ') }}</span> <input v-model.number="delta" type="range" min="-0.3" max="0.3" step="0.01" style="width: 15rem"> <span class="readout text-[0.94rem]">{{ fmt(delta, 2) }}</span></label>
        <div class="flex gap-2 pt-1">
          <button @click="x0 = 2.0; eps = 0.5; t = 500; delta = -0.05">{{ tr('örnek', 'example') }} (t=500)</button>
          <button @click="delta = 0">δ = 0 ({{ tr('tam', 'exact') }})</button>
          <button @click="t = 900; delta = -0.05">t = 900 ({{ tr('yüksek', 'high') }})</button>
        </div>
      </div>
      <div class="mathbox roomy !py-4 readout leading-loose text-[0.9rem]">
        <div>x_t = <span class="data">{{ fmt(sa) }}</span>·{{ fmt(x0, 1) }} + <span class="noise">{{ fmt(sn) }}</span>·{{ fmt(eps, 2) }} = <b>{{ fmt(xt) }}</b></div>
        <div>ε̂ = {{ fmt(epsHat, 2) }} → x̂₀ = ({{ fmt(xt) }} − {{ fmt(sn) }}·{{ fmt(epsHat, 2) }}) / {{ fmt(sa) }} = <b>{{ fmt(x0Hat) }}</b></div>
        <div>x̂₀ {{ tr('hatası', 'error') }} = <b class="noise">{{ fmt(x0Err) }}</b> = −δ · √(1−ᾱ)/√ᾱ  ({{ tr('kazanç', 'gain') }} <b>{{ gain > 100 ? gain.toFixed(0) : fmt(gain, 2) }}×</b>)</div>
      </div>
    </div>
    <div>
      <div class="text-[0.86rem] muted mb-2"><template v-if="isEn">Gain of the ε error on x̂<sub>0</sub>: √(1−ᾱ<sub>t</sub>)/√ᾱ<sub>t</sub> (log scale), t = 0 → 1000</template><template v-else>ε hatasının x̂<sub>0</sub>'a kazancı √(1−ᾱ<sub>t</sub>)/√ᾱ<sub>t</sub> (log ölçek), t = 0 → 1000</template></div>
      <canvas ref="cv" class="rounded-xl border border-[var(--c-line)]" />
    </div>
  </div>
</template>
