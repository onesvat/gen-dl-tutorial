<script setup lang="ts">
// Generative model = a transformation that carries a simple distribution to the data distribution.
// Each noise point z is paired with a data point x and moved along x_t = (1−t)·z + t·x.
import { onMounted, ref, watch } from 'vue'
import { onSlideEnter, onSlideLeave } from '@slidev/client'
import { DATASETS, type DatasetName, sampleDataset, sampleGaussian } from '../lib/datasets'
import { C, drawAxes, drawPoints, lerpColor, makeView, setupCanvas } from '../lib/plot'
import { isEn, t as tr } from '../lib/i18n'

const props = withDefaults(defineProps<{ width?: number, height?: number, n?: number }>(), { width: 760, height: 505, n: 1500 })

const cv = ref<HTMLCanvasElement>()
const dataset = ref<DatasetName>('gauss8')
const t = ref(0)
const trails = ref(false)
const playing = ref(false)
let z = sampleGaussian(props.n)
let x = sampleDataset(dataset.value, props.n)
let ctx: CanvasRenderingContext2D
let raf = 0

function draw() {
  if (!ctx) return
  const { width: w, height: h } = props
  const view = makeView(w, h)
  ctx.fillStyle = C.card
  ctx.fillRect(0, 0, w, h)
  drawAxes(ctx, w, h)
  if (trails.value) {
    ctx.strokeStyle = C.muted
    ctx.globalAlpha = 0.12
    ctx.lineWidth = 0.8
    ctx.beginPath()
    for (let i = 0; i < props.n; i += 3) {
      ctx.moveTo(view.x(z[i][0]), view.y(z[i][1]))
      ctx.lineTo(view.x(x[i][0]), view.y(x[i][1]))
    }
    ctx.stroke()
    ctx.globalAlpha = 1
  }
  const s = t.value
  const pts = z.map((p, i) => [(1 - s) * p[0] + s * x[i][0], (1 - s) * p[1] + s * x[i][1]] as [number, number])
  drawPoints(ctx, pts, view, lerpColor(C.noise, C.data, s), 2.4, 0.65)
}

function play() {
  cancelAnimationFrame(raf)
  const from = t.value >= 0.999 ? 0 : t.value
  const start = performance.now()
  const dur = 2200 * (1 - from)
  playing.value = true
  const step = (now: number) => {
    const u = Math.min(1, (now - start) / dur)
    const e = u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2
    t.value = from + (1 - from) * e
    if (u < 1) raf = requestAnimationFrame(step)
    else playing.value = false
  }
  raf = requestAnimationFrame(step)
}

watch(dataset, (d) => { x = sampleDataset(d, props.n); draw() })
watch([t, trails], draw)
onMounted(() => { ctx = setupCanvas(cv.value!, props.width, props.height); draw() })
onSlideEnter(() => { t.value = 0; draw() })
onSlideLeave(() => cancelAnimationFrame(raf))
</script>

<template>
  <div class="demo">
    <canvas ref="cv" class="rounded-xl border border-[var(--c-line)]" />
    <div class="demo-controls mt-2.5 !flex-nowrap !gap-2 justify-between">
      <div class="flex gap-1">
        <button v-for="d in DATASETS" :key="d.id" class="!px-2.5 !py-1 !text-[0.78rem]" :class="{ active: dataset === d.id }" @click="dataset = d.id">{{ isEn ? d.labelEn : d.label }}</button>
      </div>
      <div class="flex items-center gap-2.5">
        <button class="primary !px-3 !py-1 !text-[0.78rem]" @click="play">{{ playing ? '…' : tr('▶ taşı', '▶ move') }}</button>
        <label class="!text-[0.8rem]">t <input v-model.number="t" type="range" min="0" max="1" step="0.005" style="width: 6.5rem"> <span class="readout !text-[0.8rem]">{{ t.toFixed(2) }}</span></label>
        <label class="!text-[0.8rem] whitespace-nowrap"><input v-model="trails" type="checkbox"> {{ tr('eşleşme çizgileri', 'pairing lines') }}</label>
      </div>
    </div>
  </div>
</template>
