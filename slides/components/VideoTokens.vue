<script setup lang="ts">
// Video token calculator. 3D VAE (Wan-VAE style): time ÷4 (first frame separate: 1 + (F−1)/4), space ÷8, 16 channels;
// then (1, p, p) space-time patches. Token count and full-attention cost update live.
// Right: clip generated with Wan 2.1 T2V 1.3B on an RTX 3090 (precompute/wan_clip.py); meta.json holds the real latent shape.
import { computed, onMounted, ref } from 'vue'
import { fmtInt, isEn, t } from '../lib/i18n'

const RES = [
  { k: '480p', w: 832, h: 480 },
  { k: '720p', w: 1280, h: 720 },
  { k: '1080p', w: 1920, h: 1080 },
]
const res = ref(1)
const F = ref(121)
const p = ref(2)
const base = `${import.meta.env.BASE_URL}assets/wan/`
const meta = ref<any>(null)

const r = computed(() => RES[res.value])
const lf = computed(() => 1 + Math.floor((F.value - 1) / 4))
const lh = computed(() => Math.floor(r.value.h / 8)), lw = computed(() => Math.floor(r.value.w / 8))
const pix = computed(() => F.value * r.value.h * r.value.w * 3)
const lat = computed(() => lf.value * lh.value * lw.value * 16)
const N = computed(() => lf.value * Math.floor(lh.value / p.value) * Math.floor(lw.value / p.value))
const att = computed(() => N.value ** 2)
const IMG = 4096 // 1024² image, 8× VAE, patch 2

function fmt(v: number) {
  if (v >= 1e9) { const e = Math.floor(Math.log10(v)); return `${(v / 10 ** e).toFixed(2)}·10${String(e).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('')}` }
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)} M`
  return fmtInt(v)
}
const gb = (b: number) => b >= 1e12 ? `${(b / 1e12).toFixed(1)} TB` : b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${(b / 1e6).toFixed(0)} MB`

// pseudo-3D frame stacks
const stack = (n: number, w: number, h: number, x: number, maxShow = 14) => {
  const k = Math.min(n, maxShow), dx = k > 1 ? Math.min(5, 60 / (k - 1)) : 0
  return Array.from({ length: k }, (_, i) => ({ x: x + i * dx, y: 20 + (k - 1 - i) * dx * 0.6, w, h }))
}
const pixStack = computed(() => stack(F.value, 92 * r.value.w / 1920 + 40, 52 * r.value.h / 1080 + 22, 6))
const latStack = computed(() => stack(lf.value, (92 * r.value.w / 1920 + 40) / 2.4, (52 * r.value.h / 1080 + 22) / 2.4, 262))
onMounted(async () => { try { const q = await fetch(`${base}meta.json`); if (q.ok) meta.value = await q.json() } catch {} })
</script>

<template>
  <div class="demo grid grid-cols-[1fr_29rem] gap-7 items-start mt-5">
    <div class="flex flex-col gap-5">
      <svg viewBox="0 0 765 206" class="w-full h-auto rounded-xl" style="background: var(--c-card); border: 1.5px solid var(--c-line)">
        <rect v-for="(s, i) in pixStack" :key="`p${i}`" :x="s.x + 8" :y="s.y + 14" :width="s.w" :height="s.h" rx="2" fill="#FFFDF8" stroke="var(--c-data)" stroke-width="1" />
        <text x="14" y="184" style="font: 600 13.5px var(--f-mono); fill: var(--c-data)">{{ F }} × {{ r.h }} × {{ r.w }} × 3</text>
        <text x="220" y="84" text-anchor="middle" style="font: 600 12.5px var(--f-mono); fill: var(--c-muted)">{{ t('3B VAE →', '3D VAE →') }}</text>
        <text x="220" y="102" text-anchor="middle" style="font: 11px var(--f-mono); fill: var(--c-muted)">t ÷4, h,w ÷8</text>
        <rect v-for="(s, i) in latStack" :key="`l${i}`" :x="s.x + 8" :y="s.y + 34" :width="s.w" :height="s.h" rx="2" fill="#FBEEE3" stroke="var(--c-noise)" stroke-width="1" />
        <text x="270" y="184" style="font: 600 13.5px var(--f-mono); fill: var(--c-noise-text)">{{ lf }} × {{ lh }} × {{ lw }} × 16</text>
        <text x="422" y="92" text-anchor="middle" style="font: 600 12.5px var(--f-mono); fill: var(--c-muted)">patch 1×{{ p }}×{{ p }} →</text>
        <rect x="472" y="70" :width="Math.max(4, 265 * Math.log10(N) / Math.log10(4e6))" height="26" rx="3" fill="var(--c-ink)" />
        <rect x="472" y="104" :width="265 * Math.log10(IMG) / Math.log10(4e6)" height="13" rx="2" fill="var(--c-line)" />
        <text x="472" y="58" style="font: 600 15px var(--f-mono); fill: var(--c-ink)">{{ fmt(N) }} {{ t('token', 'tokens') }}</text>
        <text x="472" y="140" style="font: 12px var(--f-mono); fill: var(--c-muted)">{{ t('gri: 1024² görüntü = 4 096 token (log)', 'grey: 1024² image = 4,096 tokens (log)') }}</text>
      </svg>
      <div class="card !py-2.5 !px-3.5 flex flex-nowrap gap-2 items-center justify-between text-[0.82rem]">
        <span class="flex gap-1 shrink-0"><button v-for="(x, i) in RES" :key="x.k" class="!px-2.5 !py-1 !text-[0.8rem]" :class="{ active: res === i }" @click="res = i">{{ x.k }}</button></span>
        <label class="flex items-center gap-1.5 whitespace-nowrap !text-[0.82rem]">{{ t('kare F', 'frames F') }} <input v-model.number="F" type="range" min="1" max="241" step="4" style="width: 6.2rem"> <b class="readout">{{ F }}</b>
          <span class="muted">({{ (F / 16).toFixed(1) }} s)</span></label>
        <span class="flex gap-1 items-center shrink-0">patch <button v-for="q in [1, 2, 4]" :key="q" class="!px-2 !py-1 !text-[0.8rem]" :class="{ active: p === q }" @click="p = q">{{ q }}</button></span>
      </div>
      <div class="grid grid-cols-4 gap-3.5 text-center">
        <div class="card" style="padding: 1.15rem 0.65rem"><div class="text-[1.75rem] font-semibold" style="font-family: var(--f-display)">{{ fmt(pix) }}</div><div class="muted text-[0.84rem] mt-1.5">{{ t('piksel değeri', 'pixel values') }}</div></div>
        <div class="card" style="padding: 1.15rem 0.65rem"><div class="text-[1.75rem] font-semibold" style="font-family: var(--f-display)">{{ fmt(lat) }}</div><div class="muted text-[0.84rem] mt-1.5">{{ t('latent değeri', 'latent values') }} (÷{{ (pix / lat).toFixed(0) }})</div></div>
        <div class="card" style="padding: 1.15rem 0.65rem"><div class="text-[1.75rem] font-semibold data" style="font-family: var(--f-display)">{{ fmt(N) }}</div><div class="muted text-[0.84rem] mt-1.5"><template v-if="isEn">tokens · {{ (N / IMG).toFixed(0) }}× the image</template><template v-else>token · görüntünün {{ (N / IMG).toFixed(0) }}×'i</template></div></div>
        <div class="card" style="padding: 1.15rem 0.65rem"><div class="text-[1.75rem] font-semibold noise" style="font-family: var(--f-display)">{{ fmt(att) }}</div><div class="muted text-[0.84rem] mt-1.5">attention / head · {{ gb(2 * att) }}</div></div>
      </div>
      <div class="mathbox roomy text-[0.94rem] muted leading-relaxed">
        <template v-if="isEn">The score matrix (N×N) exists for every layer and head; it is not kept in memory (FlashAttention computes it block by block), but the compute is still N²: <b class="noise">{{ fmt(Math.round((N / IMG) ** 2)) }}×</b> that of a 1024² image.</template>
        <template v-else>Skor matrisi (N×N) her katman ve head için; bellekte tutulmaz (FlashAttention parça parça hesaplar), ama hesap yine N²: 1024² görüntüye göre <b class="noise">{{ fmt(Math.round((N / IMG) ** 2)) }}×</b>.</template>
      </div>
    </div>
    <div class="flex flex-col gap-4">
      <video v-if="meta" :src="`${base}clip.mp4`" :poster="`${base}poster.webp`" autoplay loop muted playsinline class="rounded-xl w-full" style="border: 1.5px solid var(--c-line)" />
      <div v-else class="card muted text-sm" style="min-height: 16rem">{{ t('Video klibi bulunamadı', 'Video clip not found') }} (precompute/wan_clip.py).</div>
      <div v-if="meta" class="card roomy readout leading-relaxed text-[0.8rem] flex flex-col gap-2">
        <div><b>Wan 2.1 T2V 1.3B</b> · {{ meta.frames }} {{ t('kare', 'frames') }} {{ meta.size[1] }}×{{ meta.size[0] }} · {{ meta.steps }} {{ t('adım', 'steps') }} · CFG {{ meta.cfg }}</div>
        <div>latent: <b>{{ meta.latent_shape.slice(1).join('×') }}</b> → <b class="data">{{ fmt(meta.tokens) }}</b> {{ t('token', 'tokens') }} ({{ t('formül', 'formula') }} {{ fmt(meta.formula_tokens) }})</div>
        <div>RTX 3090: <b>{{ Math.round(meta.seconds) }} s</b> denoising · {{ (meta.transformer_params / 1e9).toFixed(2) }}B, {{ meta.layers }} {{ t('blok', 'blocks') }}</div>
      </div>
    </div>
  </div>
</template>
