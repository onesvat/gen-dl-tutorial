<script setup lang="ts">
// Compression explorer: photo → VAE encoder → latent channels → decoder.
// Clicking a channel shows the decode with that channel fixed to its mean (precomputed).
// SD-VAE (4 channels, sd_assets.py d9) and FLUX-VAE (16 channels, lumina_assets.py vae16).
import { computed, onMounted, ref } from 'vue'
import { fmtInt, t } from '../lib/i18n'

interface Meta { source: string, pixels: number, values: number, psnr: number, flux?: { values: number, psnr: number } }
const base = `${import.meta.env.BASE_URL}assets/sd/d9/`
const meta = ref<Meta | null>(null)
const kind = ref<'sd' | 'flux'>('sd')
const off = ref(-1)

const nch = computed(() => kind.value === 'sd' ? 4 : 16)
const tile = computed(() => kind.value === 'sd' ? 156 : 76)
const chSrc = (c: number) => kind.value === 'sd' ? `${base}ch${c}.png` : `${base}flux_ch${String(c).padStart(2, '0')}.png`
const out = computed(() => {
  if (off.value < 0) return kind.value === 'sd' ? `${base}recon.webp` : `${base}flux_recon.webp`
  return kind.value === 'sd' ? `${base}abl${off.value}.webp` : `${base}flux_abl${String(off.value).padStart(2, '0')}.webp`
})
const values = computed(() => kind.value === 'sd' ? meta.value!.values : meta.value!.flux!.values)
const psnr = computed(() => kind.value === 'sd' ? meta.value!.psnr : meta.value!.flux!.psnr)
const fmtN = fmtInt

function setKind(k: 'sd' | 'flux') { kind.value = k; off.value = -1 }

onMounted(async () => { meta.value = await (await fetch(`${base}meta.json`)).json() })
</script>

<template>
  <div v-if="meta" class="demo flex flex-col gap-4 mt-2">
    <div class="flex items-center justify-between gap-4">
      <figure class="m-0">
        <img :src="`${base}input.webp`" width="316" height="316" class="rounded-lg block">
        <figcaption class="readout mt-2">x · 512×512×3</figcaption>
      </figure>
      <div class="arrow">E →</div>
      <figure class="m-0">
        <div class="grid gap-1" :style="{ gridTemplateColumns: `repeat(${kind === 'sd' ? 2 : 4}, ${tile}px)` }">
          <button v-for="c in nch" :key="`${kind}${c}`" class="tile" :class="{ off: off === c - 1 }" :title="`${t('kanal', 'channel')} ${c - 1}`" @click="off = off === c - 1 ? -1 : c - 1">
            <img :src="chSrc(c - 1)" :width="tile" :height="tile" class="block">
          </button>
        </div>
        <figcaption class="readout mt-2">z · {{ nch }}×64×64 <span class="muted">({{ t('kanala tıkla: sabitle', 'click a channel: fix it') }})</span></figcaption>
      </figure>
      <div class="arrow">→ D</div>
      <figure class="m-0">
        <img :src="out" width="316" height="316" class="rounded-lg block">
        <figcaption class="readout mt-2" :class="off >= 0 ? 'noise' : 'data'">{{ off >= 0 ? t(`D(z), kanal ${off} sabit`, `D(z), channel ${off} fixed`) : t('D(z) · yeniden oluşturma', 'D(z) · reconstruction') }}</figcaption>
      </figure>
    </div>
    <div class="flex items-center justify-between gap-6">
      <div class="flex gap-1.5">
        <button :class="{ active: kind === 'sd' }" @click="setKind('sd')">{{ t('SD-VAE · 4 kanal', 'SD-VAE · 4 channels') }}</button>
        <button v-if="meta.flux" :class="{ active: kind === 'flux' }" @click="setKind('flux')">{{ t('FLUX-VAE · 16 kanal', 'FLUX-VAE · 16 channels') }}</button>
      </div>
      <div class="readout flex gap-6 items-baseline text-sm">
        <span><b>{{ fmtN(meta.pixels) }}</b> → <b class="data">{{ fmtN(values) }}</b></span>
        <span class="text-base"><b class="data">{{ Math.round(meta.pixels / values) }}×</b> {{ t('küçük', 'smaller') }}</span>
        <span>PSNR <b>{{ psnr.toFixed(1) }} dB</b></span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.arrow { font-family: var(--f-mono); font-size: 0.9rem; color: var(--c-muted); }
.demo .tile { padding: 0; border-radius: 4px; overflow: hidden; border: 2px solid transparent; image-rendering: pixelated; }
.demo .tile img { image-rendering: pixelated; }
.demo .tile.off { border-color: var(--c-noise); opacity: 0.45; }
</style>
