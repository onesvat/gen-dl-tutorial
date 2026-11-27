<script setup lang="ts">
// MNIST VAE latent explorer: hover → live decode; two clicks → interpolation; sample from the prior.
import { onMounted, ref, shallowRef } from 'vue'
import { type Decoder, loadDecoder } from '../lib/vaeDecoder'
import { gaussian, mulberry32 } from '../lib/rng'
import { C, setupCanvas } from '../lib/plot'
import { t } from '../lib/i18n'

const M = 440, R = 4 // latent map size (px) and the [-R, R]² range
const BIG = 180, SMALL = 43, NI = 8
// Tableau 10: categorical colours for the digit labels
const PALETTE = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F', '#EDC948', '#B07AA1', '#FF9DA7', '#9C755F', '#79706E']

const map = ref<HTMLCanvasElement>()
const big = ref<HTMLCanvasElement>()
const strip = ref<HTMLCanvasElement>()
const z = ref<[number, number]>([0, 0])
const A = ref<[number, number] | null>(null)
const B = ref<[number, number] | null>(null)
const mode = ref<'interp' | 'prior' | null>(null)
const ready = ref(false)
const dec = shallowRef<Decoder>()
let mctx: CanvasRenderingContext2D, bctx: CanvasRenderingContext2D, sctx: CanvasRenderingContext2D
let pts: [number, number, number][] = []
const base = `${import.meta.env.BASE_URL}assets/vae/`
const tile = document.createElement('canvas'); tile.width = tile.height = 28

const X = (v: number) => M / 2 + v * (M / (2 * R))
const Y = (v: number) => M / 2 - v * (M / (2 * R))
const inv = (px: number, py: number): [number, number] => [(px - M / 2) / (M / (2 * R)), -(py - M / 2) / (M / (2 * R))]

function paint(ctx: CanvasRenderingContext2D, img: Float32Array, x: number, y: number, s: number) {
  const id = new ImageData(28, 28)
  for (let i = 0; i < 784; i++) {
    // dark ink, light paper
    const v = img[i]
    id.data[4 * i] = 255 - v * (255 - 22); id.data[4 * i + 1] = 253 - v * (253 - 27); id.data[4 * i + 2] = 248 - v * (248 - 46); id.data[4 * i + 3] = 255
  }
  tile.getContext('2d')!.putImageData(id, 0, 0)
  ctx.imageSmoothingEnabled = false
  ctx.drawImage(tile, x, y, s, s)
}

function drawMap() {
  mctx.fillStyle = C.card; mctx.fillRect(0, 0, M, M)
  // prior N(0, I): 1σ and 2σ circles
  mctx.strokeStyle = C.noise; mctx.setLineDash([5, 5]); mctx.lineWidth = 1.5
  for (const r of [1, 2]) { mctx.beginPath(); mctx.arc(X(0), Y(0), r * M / (2 * R), 0, 7); mctx.stroke() }
  mctx.setLineDash([])
  mctx.globalAlpha = 0.55
  for (const [a, b, c] of pts) { mctx.fillStyle = PALETTE[c]; mctx.fillRect(X(a) - 1.5, Y(b) - 1.5, 3, 3) }
  mctx.globalAlpha = 1
  if (A.value) mark(A.value, 'A')
  if (B.value) mark(B.value, 'B')
  if (A.value && B.value) {
    mctx.strokeStyle = C.ink; mctx.lineWidth = 2; mctx.setLineDash([6, 4])
    mctx.beginPath(); mctx.moveTo(X(A.value[0]), Y(A.value[1])); mctx.lineTo(X(B.value[0]), Y(B.value[1])); mctx.stroke(); mctx.setLineDash([])
  }
  mctx.strokeStyle = C.ink; mctx.lineWidth = 2
  mctx.beginPath(); mctx.arc(X(z.value[0]), Y(z.value[1]), 7, 0, 7); mctx.stroke()
}
function mark(p: [number, number], label: string) {
  mctx.fillStyle = C.ink; mctx.beginPath(); mctx.arc(X(p[0]), Y(p[1]), 6, 0, 7); mctx.fill()
  mctx.font = '600 13px "IBM Plex Sans", sans-serif'; mctx.fillText(label, X(p[0]) + 9, Y(p[1]) - 7)
}

function update() {
  if (!dec.value) return
  drawMap()
  paint(bctx, dec.value.decode(z.value), 0, 0, BIG)
}

function drawInterp() {
  if (!dec.value || !A.value || !B.value) return
  sctx.fillStyle = C.paper; sctx.fillRect(0, 0, NI * (SMALL + 6), SMALL)
  for (let i = 0; i < NI; i++) {
    const l = i / (NI - 1)
    const zz: [number, number] = [(1 - l) * A.value[0] + l * B.value[0], (1 - l) * A.value[1] + l * B.value[1]]
    paint(sctx, dec.value.decode(zz), i * (SMALL + 6), 0, SMALL)
  }
}
function samplePrior() {
  if (!dec.value) return
  mode.value = 'prior'; A.value = B.value = null
  const r = mulberry32(Math.floor(Math.random() * 1e9))
  sctx.fillStyle = C.paper; sctx.fillRect(0, 0, NI * (SMALL + 6), SMALL)
  for (let i = 0; i < NI; i++) paint(sctx, dec.value.decode([gaussian(r), gaussian(r)]), i * (SMALL + 6), 0, SMALL)
  drawMap()
}

function onMove(e: MouseEvent) {
  const r = map.value!.getBoundingClientRect()
  // account for Slidev scaling
  z.value = inv((e.clientX - r.left) * M / r.width, (e.clientY - r.top) * M / r.height)
  update()
}
function onClick() {
  mode.value = 'interp'
  if (!A.value || B.value) { A.value = [...z.value]; B.value = null }
  else { B.value = [...z.value]; drawInterp() }
  drawMap()
}

onMounted(async () => {
  mctx = setupCanvas(map.value!, M, M)
  bctx = setupCanvas(big.value!, BIG, BIG)
  sctx = setupCanvas(strip.value!, NI * (SMALL + 6), SMALL)
  const [d, p] = await Promise.all([loadDecoder(base), fetch(`${base}latents.json`).then(r => r.json())])
  dec.value = d; pts = p; ready.value = true
  A.value = [-1, 0.5]; B.value = [1, -0.5]; mode.value = 'interp'
  update(); drawInterp()
})
</script>

<template>
  <div class="demo flex gap-4 items-start">
    <div class="flex flex-col gap-2 shrink-0">
      <canvas ref="map" class="rounded-xl border border-[var(--c-line)] cursor-crosshair" @mousemove="onMove" @click="onClick" />
      <div class="flex gap-1.5 items-center flex-wrap text-[0.78rem] mono" style="width: 440px">
        <span v-for="(c, i) in PALETTE" :key="i" :style="{ color: c }">■{{ i }}</span>
        <span class="noise ml-auto">- - N(0,I): 1σ, 2σ</span>
      </div>
    </div>
    <div class="flex flex-col gap-4 justify-between" style="min-height: 440px">
      <div class="flex gap-4 items-center">
        <canvas ref="big" class="rounded-lg border border-[var(--c-line)] shrink-0" />
        <div class="readout leading-relaxed flex flex-col gap-2">
          <div class="text-[0.84rem] muted">{{ t('fare konumu', 'mouse position') }}</div>
          <div class="text-[1rem]">z = (<b>{{ z[0].toFixed(2) }}</b>, <b>{{ z[1].toFixed(2) }}</b>)</div>
          <div class="text-[0.84rem] muted mt-1">decoder:<br>2 → 256 → 512 → 784</div>
          <div v-if="!ready" class="noise">{{ t('yükleniyor…', 'loading…') }}</div>
        </div>
      </div>
      <div>
        <div class="text-[0.86rem] muted mb-2">
          <template v-if="mode === 'prior'">{{ t('z ~ N(0, I) ile 8 yeni örnek', '8 new samples with z ~ N(0, I)') }}</template>
          <template v-else>{{ t('A → B interpolasyonu (haritaya iki kez tıkla)', 'A → B interpolation (click the map twice)') }}</template>
        </div>
        <canvas ref="strip" />
      </div>
      <div class="demo-controls"><button class="primary !px-4 !py-1.5 !text-[0.88rem]" @click="samplePrior">{{ t("🎲 prior'dan örnekle", '🎲 sample from the prior') }}</button></div>
    </div>
  </div>
</template>
