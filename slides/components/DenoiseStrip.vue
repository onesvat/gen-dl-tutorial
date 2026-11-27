<script setup lang="ts">
// On a real model (SD 1.5, DDIM 50 steps, w = 7.5): decode(x_t) and decode(x̂₀) at every step.
// Frames generated with precompute/sd_assets.py on an RTX 3090.
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { t } from '../lib/i18n'

interface Meta { prompt: string, w: number, steps: number, frames: { i: number, t: number, sigma: number }[] }
const base = `${import.meta.env.BASE_URL}assets/sd/d7/`
const meta = ref<Meta | null>(null)
const i = ref(0)
const playing = ref(false)
let timer = 0

const f = computed(() => meta.value?.frames[i.value])
const pad = (n: number) => String(n).padStart(2, '0')
const strip = computed(() => meta.value ? meta.value.frames.filter(x => x.i % 5 === 0 || x.i === meta.value!.frames.length - 1) : [])

function play() {
  if (playing.value) { stop(); return }
  if (meta.value && i.value >= meta.value.frames.length - 1) i.value = 0
  playing.value = true
  timer = window.setInterval(() => {
    if (!meta.value || i.value >= meta.value.frames.length - 1) { stop(); return }
    i.value++
  }, 140)
}
function stop() { playing.value = false; clearInterval(timer) }

onMounted(async () => {
  meta.value = await (await fetch(`${base}meta.json`)).json()
  // Preload all frames so the slider does not stutter
  for (const fr of meta.value!.frames) for (const k of ['xt', 'x0']) { const im = new Image(); im.src = `${base}${k}_${pad(fr.i)}.webp` }
})
onUnmounted(stop)
</script>

<template>
  <div v-if="meta && f" class="demo flex flex-col gap-3.5">
    <div class="grid grid-cols-[305px_305px_1fr] gap-6 items-start">
      <figure class="m-0">
        <img :src="`${base}xt_${pad(f.i)}.webp`" class="rounded-xl block border border-[var(--c-line)]" width="305" height="305">
        <figcaption class="readout mt-1.5 text-[0.86rem] noise">D(z<sub>t</sub>) · {{ t("gürültülü latent'in decode'u", 'decode of the noisy latent') }}</figcaption>
      </figure>
      <figure class="m-0">
        <img :src="`${base}x0_${pad(f.i)}.webp`" class="rounded-xl block border border-[var(--c-line)]" width="305" height="305">
        <figcaption class="readout mt-1.5 text-[0.86rem] data">D(ẑ<sub>0</sub>) · {{ t('ağın temiz tahmini', "the network's clean estimate") }}</figcaption>
      </figure>
      <div class="card roomy flex flex-col justify-between" style="height: 305px">
        <div class="flex gap-3 items-center">
          <button class="primary shrink-0" @click="play">{{ playing ? t('⏸ durdur', '⏸ pause') : t('▶ oynat', '▶ play') }}</button>
          <input v-model.number="i" type="range" min="0" :max="meta.frames.length - 1" step="1" class="flex-1" style="width: auto" @input="stop">
        </div>
        <div class="readout leading-relaxed text-[0.94rem] flex flex-col gap-1">
          <div>{{ t('adım', 'step') }} <b>{{ f.i + 1 }} / {{ meta.steps }}</b> · t = <b>{{ f.t }}</b></div>
          <div class="noise">σ<sub>t</sub> = √(1−ᾱ<sub>t</sub>) = <b>{{ f.sigma.toFixed(3) }}</b></div>
          <div class="data">√ᾱ<sub>t</sub> = <b>{{ Math.sqrt(1 - f.sigma ** 2).toFixed(3) }}</b></div>
        </div>
        <div class="flex flex-col gap-1">
          <div class="h-2.5 rounded-full overflow-hidden" style="background: var(--c-data-soft)">
            <div class="h-full" style="background: var(--c-noise)" :style="{ width: `${f.sigma * 100}%` }" />
          </div>
          <div class="flex justify-between text-[0.76rem] mono muted">
            <span class="noise">{{ t('gürültü', 'noise') }}</span>
            <span class="data">{{ t('sinyal', 'signal') }}</span>
          </div>
        </div>
        <div class="mathbox !py-2 !px-3 text-[0.8rem] muted leading-snug">
          <div><b>SD 1.5</b> · DDIM {{ meta.steps }} {{ t('adım', 'steps') }} · CFG w = {{ meta.w }}</div>
          <div class="mt-0.5">prompt: <i>“{{ meta.prompt }}”</i></div>
        </div>
      </div>
    </div>
    <div class="grid grid-cols-11 gap-2 w-full">
      <button v-for="s in strip" :key="s.i" class="thumb" :class="{ on: s.i === i }" @click="stop(); i = s.i">
        <img :src="`${base}x0_${pad(s.i)}.webp`" class="block rounded w-full aspect-square object-cover">
        <span class="readout !text-[0.78rem]">{{ s.i + 1 }}</span>
      </button>
    </div>
  </div>
</template>

<style scoped>
.demo .thumb { padding: 3px; border-radius: 9px; display: flex; flex-direction: column; align-items: center; gap: 2px; }
.demo .thumb.on { border-color: var(--c-data); background: var(--c-data-soft); }
</style>
