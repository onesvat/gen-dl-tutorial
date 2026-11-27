<script setup lang="ts">
// adaLN-Zero: a d = 8 token passes through one DiT sub-block.
//   h_out = h + α ⊙ f((1 + γ) ⊙ LN(h) + β),  (γ, β, α) = MLP(c),  c = emb(t) + emb(y)
// f: fixed random linear + tanh (a toy stand-in for Attn/MLP). "Zero": the last layer starts at zero (γ = β = α = 0).
import { computed, ref } from 'vue'
import { gaussian, mulberry32 } from '../lib/rng'
import { t } from '../lib/i18n'

const d = 8
const rng = mulberry32(12)
const h = Float64Array.from({ length: d }, () => 1.2 * gaussian(rng) + 0.4)
const Wf = Array.from({ length: d * d }, () => gaussian(rng) / Math.sqrt(d) * 1.4)
// toy conditioning MLP: c (8) → 3·8; the α part is scaled separately (training progress)
const Wc = Array.from({ length: 3 * d * d }, () => gaussian(rng) * 0.45)
const embY = [0, 1, 2].map(() => Array.from({ length: d }, () => gaussian(rng)))
const CLASSES = [t('kedi', 'cat'), t('köpek', 'dog'), t('kule', 'tower')]

const mode = ref<'hand' | 'cond'>('hand')
const g = ref(0), b = ref(0), a = ref(1)
const tt = ref(500), y = ref(2), train = ref(0)

function embT(tt: number) {
  return Array.from({ length: d }, (_, k) => k % 2 ? Math.cos((tt / 1000) * (1 + k) * 2) : Math.sin((tt / 1000) * (1 + k) * 2))
}
const mod = computed(() => {
  if (mode.value === 'hand') return { G: Array(d).fill(1 + g.value), B: Array(d).fill(b.value), A: Array(d).fill(a.value) }
  const c = embT(tt.value).map((v, k) => v + embY[y.value][k])
  const out = (blk: number) => Array.from({ length: d }, (_, o) => {
    let s = 0; for (let k = 0; k < d; k++) s += Wc[blk * d * d + k * d + o] * c[k]; return s
  })
  return {
    G: out(0).map(v => 1 + train.value * v),
    B: out(1).map(v => train.value * v),
    A: out(2).map(v => train.value * v),
  }
})

const stages = computed(() => {
  const mu = h.reduce((s, v) => s + v, 0) / d
  const sd = Math.sqrt(h.reduce((s, v) => s + (v - mu) ** 2, 0) / d + 1e-5)
  const ln = Array.from(h, v => (v - mu) / sd)
  const { G, B, A } = mod.value
  const m = ln.map((v, k) => G[k] * v + B[k])
  const f = Array.from({ length: d }, (_, o) => { let s = 0; for (let k = 0; k < d; k++) s += Wf[k * d + o] * m[k]; return Math.tanh(s) * 1.5 })
  const af = f.map((v, k) => A[k] * v)
  const out = Array.from(h, (v, k) => v + af[k])
  return [
    { k: 'h', lab: t('h (girdi)', 'h (input)'), v: Array.from(h) },
    { k: 'ln', lab: 'LN(h)', v: ln },
    { k: 'm', lab: '(1+γ) ⊙ LN + β', v: m },
    { k: 'f', lab: 'f(·) Attn/MLP', v: f },
    { k: 'af', lab: 'α ⊙ f', v: af },
    { k: 'out', lab: 'h + α ⊙ f', v: out },
  ]
})
const delta = computed(() => Math.sqrt(stages.value[5].v.reduce((s, v, k) => s + (v - h[k]) ** 2, 0)))

const BW = 158, BH = 212, SC = 3.2
const bar = (v: number, k: number) => {
  const w = (BW - 10) / d, x = 5 + k * w, y0 = BH / 2, hgt = Math.max(-1, Math.min(1, v / SC)) * (BH / 2 - 6)
  return { x: x + 1, w: w - 2, y: hgt >= 0 ? y0 - hgt : y0, hh: Math.abs(hgt) }
}
const BLOCKS = [
  { n: 'in-context', fid: 35.24, gf: 119.37 },
  { n: 'cross-attention', fid: 26.14, gf: 137.62 },
  { n: 'adaLN', fid: 25.21, gf: 118.56 },
  { n: 'adaLN-Zero', fid: 19.47, gf: 118.64 },
]
</script>

<template>
  <div class="demo flex flex-col gap-7 mt-5">
    <div class="flex justify-between items-end gap-2">
      <template v-for="(s, i) in stages" :key="s.k">
        <div class="flex flex-col items-center">
          <svg :width="BW" :height="BH" class="rounded-lg" :style="{ background: s.k === 'out' && delta < 1e-9 ? 'var(--c-data-soft)' : 'var(--c-card)', border: '1.5px solid var(--c-line)' }">
            <line x1="0" :y1="BH / 2" :x2="BW" :y2="BH / 2" stroke="var(--c-line)" />
            <rect v-for="(v, k) in s.v" :key="k" v-bind="{ x: bar(v, k).x, width: bar(v, k).w, y: bar(v, k).y, height: bar(v, k).hh }"
                  :fill="s.k === 'h' || s.k === 'out' ? 'var(--c-data)' : s.k === 'af' ? 'var(--c-noise)' : 'var(--c-ink)'" rx="2" />
          </svg>
          <span class="readout mt-2 text-[0.86rem]">{{ s.lab }}</span>
        </div>
        <span v-if="i < stages.length - 1" class="muted pb-16 text-lg">→</span>
      </template>
    </div>

    <div class="grid grid-cols-2 gap-7 items-stretch">
      <div class="card roomy !py-5 flex flex-col gap-3.5">
        <div class="flex gap-1.5">
          <button :class="{ active: mode === 'hand' }" @click="mode = 'hand'">{{ t('γ, β, α elle', 'γ, β, α by hand') }}</button>
          <button :class="{ active: mode === 'cond' }" @click="mode = 'cond'">c = emb(t) + emb(y) → MLP</button>
        </div>
        <template v-if="mode === 'hand'">
          <label class="text-sm"><span class="w-5">γ</span> <input v-model.number="g" type="range" min="-1" max="1.5" step="0.05" style="width: 14rem"> <span class="readout text-sm"><b>{{ g.toFixed(2) }}</b> <span class="muted text-[0.82rem]">(1+γ={{ (1 + g).toFixed(2) }})</span></span></label>
          <label class="text-sm"><span class="w-5">β</span> <input v-model.number="b" type="range" min="-1.5" max="1.5" step="0.05" style="width: 14rem"> <span class="readout text-sm"><b>{{ b.toFixed(2) }}</b></span></label>
          <label class="text-sm"><span class="w-5">α</span> <input v-model.number="a" type="range" min="0" max="1.5" step="0.05" style="width: 14rem"> <span class="readout text-sm"><b>{{ a.toFixed(2) }}</b></span></label>
          <div class="flex gap-1.5">
            <button @click="g = 0; b = 0; a = 0">Zero (γ=β=α=0)</button>
            <button @click="g = 0.5; b = 0.1; a = 0.2">{{ t('eğitim örneği', 'training example') }}</button>
            <button @click="g = 0; b = 0; a = 1">{{ t('sıfırla', 'reset') }}</button>
          </div>
        </template>
        <template v-else>
          <label class="text-sm"><span class="w-12">t</span> <input v-model.number="tt" type="range" min="0" max="1000" step="10" style="width: 14rem"> <span class="readout text-sm"><b>{{ tt }}</b></span></label>
          <div class="flex gap-1.5 items-center"><span class="text-[0.84rem] muted mr-1">{{ t('sınıf y', 'class y') }}</span>
            <button v-for="(cn, i) in CLASSES" :key="cn" :class="{ active: y === i }" @click="y = i">{{ cn }}</button></div>
          <label class="text-sm"><span class="w-12">{{ t('eğitim', 'training') }}</span> <input v-model.number="train" type="range" min="0" max="1" step="0.02" style="width: 14rem"> <span class="readout text-sm"><b>{{ train === 0 ? t('başlangıç (Zero)', 'initial (Zero)') : train.toFixed(2) }}</b></span></label>
        </template>
        <div class="mathbox readout text-sm mt-auto">‖h<sub>out</sub> − h‖ = <b :class="delta < 1e-9 ? 'data' : ''">{{ delta.toFixed(3) }}</b>
          <b v-if="delta < 1e-9" class="data"> · {{ t('blok = özdeşlik', 'block = identity') }}</b></div>
      </div>
      <div class="card roomy flex flex-col gap-3 justify-between">
        <div class="text-[0.95rem] font-semibold" style="color: var(--c-ink)">{{ t('DiT-XL/2, 400K adım: koşullandırma bloğu → FID (↓)', 'DiT-XL/2, 400K steps: conditioning block → FID (↓)') }}</div>
        <div class="flex flex-col gap-2.5">
          <div v-for="bk in BLOCKS" :key="bk.n" class="flex items-center gap-3 readout text-sm">
            <span style="width: 8.5rem">{{ bk.n }}</span>
            <div class="h-3.5 rounded-sm" :style="{ width: `${(bk.fid / 36) * 14}rem`, background: bk.n === 'adaLN-Zero' ? 'var(--c-data)' : 'var(--c-line)' }" />
            <b>{{ bk.fid }}</b>
          </div>
        </div>
        <div class="text-[0.84rem] muted">Gflops: 119.4 · 137.6 · 118.6 · 118.6 ({{ t('DiT makalesi, blok ablasyonu', 'DiT paper, block ablation') }})</div>
      </div>
    </div>
  </div>
</template>
