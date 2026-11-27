<script setup lang="ts">
// Single-pair calculator (1D). x0 (noise) → x1 (data), K Euler steps.
//   straight (FM):    x_t = (1−t)x0 + t·x1,              u_t = x1 − x0 (constant)
//   circular arc (VP): x_t = cos(πt/2)x0 + sin(πt/2)x1,  u_t = (π/2)(cos(πt/2)x1 − sin(πt/2)x0)
// For a single pair the velocity depends only on t; the Euler error is the quadrature error of the changing velocity.
import { computed, ref } from 'vue'
import { t } from '../lib/i18n'

const x0 = ref(-1), x1 = ref(3), K = ref(4)
const path = ref<'fm' | 'vp'>('fm')
const KS = [1, 2, 4, 8]

const pos = (t: number) => path.value === 'fm'
  ? (1 - t) * x0.value + t * x1.value
  : Math.cos(Math.PI * t / 2) * x0.value + Math.sin(Math.PI * t / 2) * x1.value
const vel = (t: number) => path.value === 'fm'
  ? x1.value - x0.value
  : (Math.PI / 2) * (Math.cos(Math.PI * t / 2) * x1.value - Math.sin(Math.PI * t / 2) * x0.value)

const steps = computed(() => {
  const out = [{ t: 0, x: x0.value, v: vel(0) }]
  let x = x0.value
  for (let k = 0; k < K.value; k++) {
    const t = k / K.value
    x += vel(t) / K.value
    out.push({ t: (k + 1) / K.value, x, v: vel((k + 1) / K.value) })
  }
  return out
})
const err = computed(() => steps.value[steps.value.length - 1].x - x1.value)

const W = 710, H = 375, ML = 40, MR = 18, MT = 18, MB = 32, R = 4.2
const X = (t: number) => ML + t * (W - ML - MR)
const Y = (x: number) => MT + (1 - (x + R) / (2 * R)) * (H - MT - MB)
const truePath = computed(() => Array.from({ length: 61 }, (_, i) => `${X(i / 60)},${Y(pos(i / 60))}`).join(' '))
const f2 = (v: number) => (Math.abs(v) < 5e-3 ? 0 : v).toFixed(2)
</script>

<template>
  <div class="demo flex flex-col gap-3">
    <svg :width="W" :height="H" class="rounded-xl" style="background: var(--c-card); border: 1.5px solid var(--c-line)">
      <line v-for="v in [-4, -2, 0, 2, 4]" :key="v" :x1="ML" :x2="W - MR" :y1="Y(v)" :y2="Y(v)" stroke="var(--c-line)" />
      <text v-for="v in [-4, -2, 0, 2, 4]" :key="`l${v}`" :x="ML - 8" :y="Y(v) + 4" text-anchor="end" style="font: 12.5px var(--f-mono); fill: var(--c-muted)">{{ v }}</text>
      <text v-for="t in [0, 0.25, 0.5, 0.75, 1]" :key="`t${t}`" :x="X(t)" :y="H - 8" text-anchor="middle" style="font: 12.5px var(--f-mono); fill: var(--c-muted)">t={{ t }}</text>
      <polyline :points="truePath" fill="none" stroke="var(--c-muted)" stroke-width="2.5" stroke-dasharray="6 4" />
      <polyline :points="steps.map(s => `${X(s.t)},${Y(s.x)}`).join(' ')" fill="none" stroke="var(--c-ink)" stroke-width="2.5" />
      <circle v-for="(s, i) in steps" :key="i" :cx="X(s.t)" :cy="Y(s.x)" r="5.5" :fill="i === 0 ? 'var(--c-noise)' : 'var(--c-ink)'" />
      <circle :cx="X(1)" :cy="Y(x1)" r="8.5" fill="none" stroke="var(--c-data)" stroke-width="2.8" />
    </svg>
    <div class="flex flex-wrap gap-5 items-center text-sm">
      <label>x₀ <input v-model.number="x0" type="range" min="-3" max="3" step="0.5" style="width: 8rem"> <b class="readout noise">{{ x0 }}</b></label>
      <label>x₁ <input v-model.number="x1" type="range" min="-3" max="3" step="0.5" style="width: 8rem"> <b class="readout data">{{ x1 }}</b></label>
      <span class="flex gap-1 items-center">K <button v-for="k in KS" :key="k" :class="{ active: K === k }" @click="K = k">{{ k }}</button></span>
      <span class="flex gap-1">
        <button :class="{ active: path === 'fm' }" @click="path = 'fm'">{{ t('düz yol (FM)', 'straight path (FM)') }}</button>
        <button :class="{ active: path === 'vp' }" @click="path = 'vp'">{{ t('çember yayı (VP)', 'circular arc (VP)') }}</button>
      </span>
    </div>
    <div class="mathbox readout leading-relaxed text-[0.84rem]">
      <div>x_t: <template v-for="(s, i) in steps" :key="i"><span v-if="i"> → </span><b>{{ f2(s.x) }}</b></template></div>
      <div>v(t): <template v-for="(s, i) in steps.slice(0, -1)" :key="i"><span v-if="i"> · </span>{{ f2(s.v) }}</template>
        &nbsp;|&nbsp; {{ t('varış hatası', 'arrival error') }} <b :class="Math.abs(err) < 1e-9 ? 'data' : 'noise'">{{ f2(err) }}</b></div>
    </div>
  </div>
</template>
