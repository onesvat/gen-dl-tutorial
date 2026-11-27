<script setup lang="ts">
// On a real flow matching model (Lumina-Image-2.0, 2.6B DiT):
//  (a) a sweep over the number of Euler steps with the same initial noise,
//  (b) x_t and the model's data prediction x̂₁ along one 30-step sampling run.
// Generated with precompute/lumina_assets.py on an RTX 3090. Convention: t = 1 − σ (t = 0 noise, t = 1 data).
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { isEn, t } from '../lib/i18n'

interface SweepMeta { runs: { steps: number, sec: number }[], transformer_params: number, tokens: number, latent: number[], guidance: number, prompt: string }
interface FlowMeta { steps: number, frames: { i: number, t: number, sigma: number }[] }
const base = `${import.meta.env.BASE_URL}assets/lumina/`
const sweep = ref<SweepMeta | null>(null)
const flow = ref<FlowMeta | null>(null)
const tab = ref<'sweep' | 'flow'>('sweep')
const pick = ref(3)
const i = ref(0)
const playing = ref(false)
let timer = 0
const pad = (n: number) => String(n).padStart(2, '0')
const fr = computed(() => flow.value?.frames[i.value])
// t versus step (dashed: uniform grid)
const SW = 260, SH = 90
const PX = (u: number) => 10 + u * (SW - 20)
const PY = (t: number) => SH - 8 - t * (SH - 16)
const curve = computed(() => flow.value ? [...flow.value.frames.map(f => `${PX(f.i / flow.value!.steps)},${PY(f.t)}`), `${PX(1)},${PY(1)}`].join(' ') : '')

function play() {
  if (playing.value) { stop(); return }
  if (flow.value && i.value >= flow.value.frames.length - 1) i.value = 0
  playing.value = true
  timer = window.setInterval(() => {
    if (!flow.value || i.value >= flow.value.frames.length - 1) { stop(); return }
    i.value++
  }, 220)
}
function stop() { playing.value = false; clearInterval(timer) }

onMounted(async () => {
  sweep.value = await (await fetch(`${base}d18/meta.json`)).json()
  flow.value = await (await fetch(`${base}flow/meta.json`)).json()
  for (const f of flow.value!.frames) for (const k of ['xt', 'x1']) { const im = new Image(); im.src = `${base}flow/${k}_${pad(f.i)}.webp` }
})
onUnmounted(stop)
</script>

<template>
  <div v-if="sweep && flow" class="demo flex flex-col gap-4">
    <div class="flex gap-2 items-center">
      <button :class="{ active: tab === 'sweep' }" @click="tab = 'sweep'">{{ t('adım sayısı taraması', 'step-count sweep') }}</button>
      <button :class="{ active: tab === 'flow' }" @click="tab = 'flow'">{{ t('tek örnekleme, adım adım', 'one sampling run, step by step') }}</button>
      <span class="text-[0.86rem] muted ml-3">
        Lumina-Image-2.0 · {{ (sweep.transformer_params / 1e9).toFixed(1) }}B DiT · flow matching · latent {{ sweep.latent.join('×') }} → {{ sweep.tokens }} {{ t('token', 'tokens') }} · CFG {{ sweep.guidance }} · RTX 3090
      </span>
    </div>

    <div v-if="tab === 'sweep'" class="flex flex-col gap-4">
      <div class="grid grid-cols-6 gap-3">
        <button v-for="(r, j) in sweep.runs" :key="r.steps" class="cell" :class="{ on: pick === j }" @click="pick = j">
          <img :src="`${base}d18/steps${r.steps}.webp`" class="block rounded-md w-full aspect-square object-cover">
          <span class="readout py-1 text-[0.86rem]"><b>{{ r.steps }}</b> {{ t('adım', 'steps') }} · {{ r.sec.toFixed(1) }} s</span>
        </button>
      </div>
      <div class="card !py-3 !px-4 flex items-center justify-between gap-6 text-[0.9rem]">
        <div class="readout flex items-center gap-5 shrink-0">
          <span>{{ t('seçili', 'selected') }}: <b class="data">{{ sweep.runs[pick].steps }} {{ t('adım', 'steps') }}</b></span>
          <span>{{ t('süre', 'time') }}: <b>{{ sweep.runs[pick].sec.toFixed(1) }} s</b></span>
          <span class="muted"><template v-if="isEn">(<b>{{ (sweep.runs[sweep.runs.length - 1].sec / sweep.runs[pick].sec).toFixed(1) }}×</b> faster than 30 steps)</template><template v-else>(30 adıma göre <b>{{ (sweep.runs[sweep.runs.length - 1].sec / sweep.runs[pick].sec).toFixed(1) }}×</b> hızlı)</template></span>
        </div>
        <div class="muted text-[0.84rem] truncate">prompt: “{{ sweep.prompt }}”</div>
      </div>
    </div>

    <div v-else-if="fr" class="grid grid-cols-[296px_296px_1fr] gap-6 items-start">
      <figure class="m-0">
        <img :src="`${base}flow/xt_${pad(fr.i)}.webp`" width="296" height="296" class="rounded-lg block border border-[var(--c-line)]">
        <figcaption class="readout mt-1.5 noise">D(x<sub>t</sub>)</figcaption>
      </figure>
      <figure class="m-0">
        <img :src="`${base}flow/x1_${pad(fr.i)}.webp`" width="296" height="296" class="rounded-lg block border border-[var(--c-line)]">
        <figcaption class="readout mt-1.5 data">D(x̂<sub>1</sub>) · x̂<sub>1</sub> = x<sub>t</sub> + (1 − t) v<sub>θ</sub></figcaption>
      </figure>
      <div class="card roomy flex flex-col justify-between" style="height: 296px">
        <div class="flex gap-3 items-center">
          <button class="primary shrink-0" @click="play">{{ playing ? t('⏸ durdur', '⏸ pause') : t('▶ oynat', '▶ play') }}</button>
          <input v-model.number="i" type="range" min="0" :max="flow.frames.length - 1" step="1" class="flex-1" style="width: auto" @input="stop">
        </div>
        <div class="readout leading-relaxed text-[0.9rem]">
          <div>{{ t('adım', 'step') }} <b>{{ fr.i + 1 }} / {{ flow.steps }}</b> · t = <b>{{ fr.t.toFixed(3) }}</b> <span class="muted">(0 → 1)</span></div>
        </div>
        <svg :width="SW" :height="SH" class="rounded border border-[var(--c-line)] w-full" :viewBox="`0 0 ${SW} ${SH}`" style="background: var(--c-paper)">
          <line :x1="PX(0)" :y1="PY(0)" :x2="PX(1)" :y2="PY(1)" stroke="var(--c-line)" stroke-dasharray="4 3" />
          <polyline :points="curve" fill="none" stroke="var(--c-data)" stroke-width="2" />
          <circle :cx="PX(fr.i / flow.steps)" :cy="PY(fr.t)" r="4.5" fill="var(--c-noise)" />
          <text :x="PX(0) + 2" :y="13" style="font-size: 11px; font-family: var(--f-mono)" fill="var(--c-muted)">t</text>
          <text :x="PX(1) - 34" :y="SH - 4" style="font-size: 11px; font-family: var(--f-mono)" fill="var(--c-muted)">{{ t('adım →', 'step →') }}</text>
        </svg>
        <div class="text-[0.8rem] muted leading-snug">
          {{ t('Zaman ızgarası düzgün değil (shift = 6; kesikli: düzgün): adımların çoğu yüksek gürültü bölgesinde harcanıyor.', 'The time grid is not uniform (shift = 6; dashed: uniform): most steps are spent in the high-noise region.') }}
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.demo .cell { padding: 3px; border-radius: 10px; display: flex; flex-direction: column; align-items: center; gap: 2px; }
.demo .cell.on { border-color: var(--c-data); background: var(--c-data-soft); }
</style>
