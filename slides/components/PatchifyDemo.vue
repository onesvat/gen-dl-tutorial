<script setup lang="ts">
// Patchify: a 32×32×4 latent (a real SD-VAE latent, first 3 channels as false colour) is split into p×p patches
// that flow into a token sequence. Cost: DiT-XL (L = 28, d = 1152), Gflops ≈ L·(12·N·d² + 2·N²·d) / 1e9.
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { C, setupCanvas } from '../lib/plot'
import { fmtInt, t as tr } from '../lib/i18n'

const I = 32, CH = 4, L = 28, D = 1152
const PAPER: Record<number, number> = { 8: 7.39, 4: 29.05, 2: 118.64 } // DiT paper, Table 4 (XL)
const FID: Record<number, number> = { 8: 106.41, 4: 43.01, 2: 19.47 } // 400K steps, no guidance
const PS = [8, 4, 2, 1]
const p = ref(2)
const W = 990, HH = 250, G = 212, SX = 250
const cv = ref<HTMLCanvasElement>()
let ctx: CanvasRenderingContext2D
const src = new Image()
const base = `${import.meta.env.BASE_URL}assets/sd/d11/`
let raf = 0

const n = computed(() => (I / p.value) ** 2)
const gfl = (pp: number) => { const N = (I / pp) ** 2; return (L * (12 * N * D * D + 2 * N * N * D)) / 1e9 }
const fmtN = fmtInt

// Position of token i in the strip: a sequence wrapped row by row
function slot(i: number, N: number) {
  const cols = N <= 16 ? 8 : N <= 64 ? 16 : N <= 256 ? 32 : 64
  const gap = N <= 64 ? 3 : 1.5
  const size = Math.min(54, (W - SX - 8) / cols - gap)
  return { x: SX + (i % cols) * (size + gap), y: 34 + Math.floor(i / cols) * (size + gap), s: size }
}

function draw(t: number) {
  const pp = p.value, k = I / pp, N = k * k, cell = G / k
  ctx.fillStyle = C.paper; ctx.fillRect(0, 0, W, HH)
  ctx.imageSmoothingEnabled = false
  ctx.drawImage(src, 0, 34, G, G)
  // patch grid
  ctx.strokeStyle = 'rgba(22,27,46,0.6)'; ctx.lineWidth = 1
  for (let j = 0; j <= k; j++) {
    ctx.beginPath(); ctx.moveTo(j * cell + 0.5, 34); ctx.lineTo(j * cell + 0.5, 34 + G); ctx.stroke()
    ctx.beginPath(); ctx.moveTo(0, 34 + j * cell + 0.5); ctx.lineTo(G, 34 + j * cell + 0.5); ctx.stroke()
  }
  const e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2
  for (let i = 0; i < N; i++) {
    const r = Math.floor(i / k), c = i % k
    const a = { x: c * cell, y: 34 + r * cell, s: cell }, b = slot(i, N)
    const x = a.x + (b.x - a.x) * e, y = a.y + (b.y - a.y) * e, s = a.s + (b.s - a.s) * e
    ctx.drawImage(src, c * pp, r * pp, pp, pp, x, y, s, s)
    if (pp >= 2) { ctx.strokeStyle = 'rgba(22,27,46,0.55)'; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, s - 1, s - 1) }
  }
  ctx.fillStyle = C.ink; ctx.font = '600 13.5px "JetBrains Mono", monospace'
  ctx.fillText(`z: ${I}×${I}×${CH} · p = ${pp}`, 0, 19)
  ctx.fillText(tr(`${N} token × ${pp * pp * CH} değer  →  Linear  →  ${N} × ${D}`, `${N} tokens × ${pp * pp * CH} values  →  Linear  →  ${N} × ${D}`), SX, 19)
}

function animate() {
  cancelAnimationFrame(raf)
  const t0 = performance.now()
  const step = (now: number) => {
    const t = Math.min(1, (now - t0) / 1100)
    draw(t)
    if (t < 1) raf = requestAnimationFrame(step)
  }
  raf = requestAnimationFrame(step)
}

watch(p, animate)
onMounted(async () => {
  ctx = setupCanvas(cv.value!, W, HH)
  src.src = `${base}latent_rgb.png`
  await src.decode()
  draw(0)
  setTimeout(animate, 300)
})
onUnmounted(() => cancelAnimationFrame(raf))
</script>

<template>
  <div class="demo flex flex-col gap-2.5">
    <div class="flex gap-5 items-start">
      <figure class="m-0 mt-8 shrink-0">
        <img :src="`${base}input.webp`" width="132" height="132" class="rounded-lg block border border-[var(--c-line)]">
        <figcaption class="readout mt-1.5 text-[0.78rem]">x: 256²×3 → E →</figcaption>
      </figure>
      <canvas ref="cv" />
    </div>
    <div class="card !py-2 !px-4 flex items-center justify-between gap-4">
      <div class="flex gap-1.5 items-center shrink-0">
        <span class="text-[0.84rem] muted mr-1">patch p</span>
        <button v-for="q in PS" :key="q" :class="{ active: p === q }" @click="p = q">{{ q }}</button>
        <button class="ml-1" @click="animate">↻</button>
      </div>
      <div class="readout flex gap-5 text-[0.88rem]">
        <span>N = (32/{{ p }})² = <b>{{ fmtN(n) }}</b></span>
        <span>attention: <b>{{ fmtN(n) }}×{{ fmtN(n) }}</b> = <b>{{ fmtN(n * n) }}</b></span>
        <span>DiT-XL: <b :class="p <= 2 ? 'noise' : ''">{{ gfl(p).toFixed(1) }} Gflops</b>
          <span v-if="PAPER[p]" class="muted"> ({{ tr('makale', 'paper') }} {{ PAPER[p] }}, FID {{ FID[p] }})</span>
          <span v-else class="muted"> ({{ tr('formül', 'formula') }})</span>
        </span>
      </div>
    </div>
  </div>
</template>
