<script setup lang="ts">
// Real model: SD 1.5 with the same initial noise, only w differs. precompute/sd_assets.py d8
import { onMounted, ref } from 'vue'
import { t } from '../lib/i18n'

interface Meta { prompt: string, ws: number[], seeds: number[], steps: number }
const base = `${import.meta.env.BASE_URL}assets/sd/d8/`
const meta = ref<Meta | null>(null)
const hover = ref(-1)
const NOTE: Record<string, string> = {
  0: t('koşulsuz', 'unconditional'), 1: t('saf koşullu', 'pure conditional'), 3: '', 7.5: t('SD varsayılanı', 'SD default'), 15: t('aşırı', 'extreme'),
}

onMounted(async () => { meta.value = await (await fetch(`${base}meta.json`)).json() })
</script>

<template>
  <div v-if="meta" class="demo mx-auto" style="max-width: 63rem">
    <div class="grid gap-2" :style="{ gridTemplateColumns: `repeat(${meta.ws.length}, 1fr)` }">
      <div v-for="(w, j) in meta.ws" :key="`h${w}`" class="text-center readout text-[0.86rem]" :class="{ on: hover === j }">
        w = <b>{{ w }}</b> <span class="muted">{{ NOTE[w] }}</span>
      </div>
      <template v-for="s in meta.seeds" :key="s">
        <img v-for="(w, j) in meta.ws" :key="`${s}-${w}`" :src="`${base}s${s}_w${w}.webp`" class="cell rounded-lg w-full block"
             :class="{ dim: hover >= 0 && hover !== j }" @pointerenter="hover = j" @pointerleave="hover = -1">
      </template>
    </div>
    <div class="text-[0.82rem] muted mt-2">
      SD 1.5 · DDIM {{ meta.steps }} {{ t('adım', 'steps') }} · {{ t('her satır aynı tohum (aynı z<sub>T</sub>)', 'each row uses the same seed (same z<sub>T</sub>)') }} · prompt: <i>“{{ meta.prompt }}”</i> · ∅ = {{ t('boş prompt', 'empty prompt') }}
    </div>
  </div>
</template>

<style scoped>
.cell { transition: opacity .2s, transform .2s; aspect-ratio: 1; }
.cell.dim { opacity: 0.35; }
.cell:hover { transform: scale(1.04); }
.on b { color: var(--c-data); }
</style>
