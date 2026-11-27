<script setup lang="ts">
// Latent diffusion architecture: training-path / generation-path animation and
// real cross-attention maps from SD 1.5 (precompute/sd_assets.py d10).
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import { isEn, t } from '../lib/i18n'

type Mode = 'train' | 'gen' | 'xattn'
const mode = ref<Mode>('train')

// Diagram nodes (SVG coordinates)
interface Node { id: string, x: number, y: number, w: number, label: string, sub?: string, kind?: 'net' | 'noise' | 'data' }
const N: Node[] = [
  { id: 'x', x: 10, y: 42, w: 62, label: 'x', sub: '512²×3', kind: 'data' },
  { id: 'E', x: 100, y: 42, w: 50, label: 'E', sub: 'encoder', kind: 'net' },
  { id: 'z0', x: 178, y: 42, w: 62, label: 'z₀', sub: '64²×4' },
  { id: 'add', x: 258, y: 42, w: 124, label: '√ᾱ z₀ + √(1−ᾱ) ε', sub: 't ~ U, ε ~ N', kind: 'noise' },
  { id: 'unet', x: 392, y: 128, w: 92, label: 'U-Net ε_θ', sub: 'cross-attn', kind: 'net' },
  { id: 'loss', x: 518, y: 42, w: 94, label: '‖ε − ε̂ ‖²', sub: t('kayıp', 'loss') },
  { id: 'zT', x: 258, y: 222, w: 124, label: 'z_T ~ N(0, I)', sub: '64²×4', kind: 'noise' },
  { id: 'z0g', x: 520, y: 222, w: 62, label: 'z₀', sub: t('T adım sonra', 'after T steps') },
  { id: 'D', x: 610, y: 222, w: 50, label: 'D', sub: 'decoder', kind: 'net' },
  { id: 'xh', x: 688, y: 222, w: 54, label: 'x̂', sub: '512²×3', kind: 'data' },
  { id: 'txt', x: 100, y: 136, w: 50, label: 'τ', sub: 'CLIP', kind: 'net' },
  { id: 'p', x: 10, y: 136, w: 62, label: 'prompt', sub: t('77 token', '77 tokens') },
]
const H = 42
const node = (id: string) => N.find(n => n.id === id)!
const R = (id: string) => { const n = node(id); return { l: n.x, r: n.x + n.w, cy: n.y + H / 2, cx: n.x + n.w / 2, t: n.y, b: n.y + H } }

interface Edge { from: string, to: string, path: 'train' | 'gen' | 'both', d: string }
const E_: Edge[] = [
  { from: 'x', to: 'E', path: 'train', d: `M${R('x').r},${R('x').cy} H${R('E').l}` },
  { from: 'E', to: 'z0', path: 'train', d: `M${R('E').r},${R('E').cy} H${R('z0').l}` },
  { from: 'z0', to: 'add', path: 'train', d: `M${R('z0').r},${R('z0').cy} H${R('add').l}` },
  { from: 'add', to: 'unet', path: 'train', d: `M${R('add').r},${R('add').cy} C${R('unet').cx - 20},${R('add').cy} ${R('unet').cx - 20},${R('unet').t - 30} ${R('unet').cx - 20},${R('unet').t}` },
  { from: 'unet', to: 'loss', path: 'train', d: `M${R('unet').cx + 20},${R('unet').t} C${R('unet').cx + 20},${R('loss').cy} ${R('loss').l - 30},${R('loss').cy} ${R('loss').l},${R('loss').cy}` },
  { from: 'zT', to: 'unet', path: 'gen', d: `M${R('zT').r},${R('zT').cy} C${R('unet').cx - 20},${R('zT').cy} ${R('unet').cx - 20},${R('unet').b + 30} ${R('unet').cx - 20},${R('unet').b}` },
  { from: 'unet', to: 'z0g', path: 'gen', d: `M${R('unet').cx + 20},${R('unet').b} C${R('unet').cx + 20},${R('z0g').cy} ${R('z0g').l - 30},${R('z0g').cy} ${R('z0g').l},${R('z0g').cy}` },
  { from: 'z0g', to: 'D', path: 'gen', d: `M${R('z0g').r},${R('z0g').cy} H${R('D').l}` },
  { from: 'D', to: 'xh', path: 'gen', d: `M${R('D').r},${R('D').cy} H${R('xh').l}` },
  { from: 'p', to: 'txt', path: 'both', d: `M${R('p').r},${R('p').cy} H${R('txt').l}` },
  { from: 'txt', to: 'unet', path: 'both', d: `M${R('txt').r},${R('txt').cy} C${R('unet').l - 80},${R('txt').cy} ${R('unet').l - 80},${R('unet').cy} ${R('unet').l},${R('unet').cy}` },
]
const active = (p: Edge['path']) => mode.value === 'xattn' ? p === 'both' : (p === 'both' || p === mode.value)
const nodeOn = (id: string) => {
  if (mode.value === 'xattn') return ['p', 'txt', 'unet'].includes(id)
  const tr = ['x', 'E', 'z0', 'add', 'unet', 'loss', 'p', 'txt'], gn = ['zT', 'unet', 'z0g', 'D', 'xh', 'p', 'txt']
  return (mode.value === 'train' ? tr : gn).includes(id)
}
const fill = (n: Node) => n.kind === 'net' ? 'var(--c-ink)' : n.kind === 'noise' ? '#FBEBDD' : n.kind === 'data' ? 'var(--c-data-soft)' : 'var(--c-card)'
const color = (n: Node) => n.kind === 'net' ? '#F3F1EA' : n.kind === 'noise' ? 'var(--c-noise-text)' : n.kind === 'data' ? 'var(--c-data)' : 'var(--c-ink)'

// Cross-attention maps
interface Tok { i: number, word: string, mass: number }
const base = `${import.meta.env.BASE_URL}assets/sd/d10/`
const toks = ref<Tok[]>([])
const sel = ref(3)
const cv = ref<HTMLCanvasElement>()
const img = new Image()
const S = 440

async function drawAttn() {
  await nextTick()
  const c = cv.value; if (!c || !img.complete) return
  const ctx = c.getContext('2d')!
  c.width = S; c.height = S
  const m = new Image(); m.src = `${base}tok${String(sel.value).padStart(2, '0')}.png`
  await m.decode()
  const off = document.createElement('canvas'); off.width = S; off.height = S
  const o = off.getContext('2d')!
  o.imageSmoothingEnabled = true; o.drawImage(m, 0, 0, S, S)
  const a = o.getImageData(0, 0, S, S).data
  ctx.drawImage(img, 0, 0, S, S)
  const im = ctx.getImageData(0, 0, S, S), p = im.data
  for (let k = 0; k < S * S; k++) {
    const v = a[4 * k] / 255, g = 0.35 + 0.65 * v
    // heat: low attention darkens, high attention is painted orange
    p[4 * k] = p[4 * k] * g * (1 - 0.5 * v) + 240 * 0.5 * v
    p[4 * k + 1] = p[4 * k + 1] * g * (1 - 0.5 * v) + 120 * 0.5 * v
    p[4 * k + 2] = p[4 * k + 2] * g * (1 - 0.5 * v) + 30 * 0.5 * v
  }
  ctx.putImageData(im, 0, 0)
}
const selWord = computed(() => toks.value.find(t => t.i === sel.value)?.word ?? '')

watch([mode, sel], () => { if (mode.value === 'xattn') drawAttn() })
onMounted(async () => {
  const m = await (await fetch(`${base}meta.json`)).json()
  toks.value = m.tokens
  img.src = `${base}image.webp`
  await img.decode()
})
</script>

<template>
  <div class="demo flex flex-col gap-5 mt-4">
    <div class="flex gap-2">
      <button :class="{ active: mode === 'train' }" @click="mode = 'train'">{{ t('eğitim yolu', 'training path') }}</button>
      <button :class="{ active: mode === 'gen' }" @click="mode = 'gen'">{{ t('üretim yolu', 'generation path') }}</button>
      <button :class="{ active: mode === 'xattn' }" @click="mode = 'xattn'">cross-attention</button>
    </div>

    <svg v-if="mode !== 'xattn'" viewBox="0 0 750 296" class="w-full h-auto" style="max-width: 1140px">
      <defs>
        <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="var(--c-muted)" />
        </marker>
      </defs>
      <path v-for="(e, k) in E_" :key="k" :d="e.d" fill="none" marker-end="url(#ah)"
            :class="['edge', { on: active(e.path), gen: e.path === 'gen', both: e.path === 'both' }]" />
      <!-- U-Net loop during generation -->
      <path v-if="mode === 'gen'" :d="`M${R('unet').r},${R('unet').cy - 6} c34,0 34,24 0,24`" fill="none" class="edge on gen" marker-end="url(#ah)" />
      <text v-if="mode === 'gen'" :x="R('unet').r + 36" :y="R('unet').cy + 4" class="lbl noise">× T</text>
      <g v-for="n in N" :key="n.id" :class="['nd', { off: !nodeOn(n.id) }]">
        <rect :x="n.x" :y="n.y" :width="n.w" :height="H" rx="8" :fill="fill(n)" :stroke="n.kind === 'noise' ? 'var(--c-noise)' : n.kind === 'data' ? 'var(--c-data)' : 'var(--c-line)'" stroke-width="1.5" />
        <text :x="n.x + n.w / 2" :y="n.y + 18" text-anchor="middle" class="nl" :fill="color(n)">{{ n.label }}</text>
        <text :x="n.x + n.w / 2" :y="n.y + 33" text-anchor="middle" class="ns" :fill="color(n)">{{ n.sub }}</text>
      </g>
      <text x="10" y="20" class="lbl" :class="{ data: mode === 'train' }">{{ t('EĞİTİM · bir adım: rastgele t, tek U-Net çağrısı', 'TRAINING · one step: random t, one U-Net call') }}</text>
      <text x="258" y="286" class="lbl" :class="{ noise: mode === 'gen' }">{{ t('ÜRETİM · T kez U-Net, sonra bir kez D', 'GENERATION · U-Net T times, then D once') }}</text>
    </svg>

    <div v-else class="flex gap-8 items-start">
      <canvas ref="cv" class="rounded-xl shrink-0" :style="{ width: `${S}px`, height: `${S}px` }" />
      <div class="flex flex-col gap-5 flex-1" style="max-width: 38rem">
        <div class="flex flex-wrap gap-2">
          <button v-for="t in toks.filter(t => t.word !== ',')" :key="t.i" :class="{ active: sel === t.i }" class="tok" @click="sel = t.i">{{ t.word }}</button>
        </div>
        <div class="card roomy !py-5 readout leading-relaxed text-[0.94rem] flex flex-col gap-1.5">
          <div><b>Q</b> = W_Q φ(z_t) : <b>HW × d</b> <span class="muted">(64² … 8² piksel; d = 320 … 1280)</span></div>
          <div><b>K, V</b> = W_K τ(y), W_V τ(y) : <b>77 × 768</b> → d</div>
          <div>softmax(QKᵀ/√d) : <b>HW × 77</b> <span class="muted">— {{ t("her piksel 77 token'a dağılır", 'each pixel spreads over 77 tokens') }}</span></div>
        </div>
        <div class="mathbox roomy text-[0.92rem] muted leading-relaxed">
          <template v-if="isEn">Attention column of the “<b class="noise">{{ selWord }}</b>” token; 16² and 32² layers, averaged over 8 heads and 50 steps. SD 1.5, the same Galata sampling run.</template>
          <template v-else>“<b class="noise">{{ selWord }}</b>” token'ının dikkat sütunu; 16² ve 32² katmanları, 8 head ve 50 adımın ortalaması. SD 1.5, aynı Galata örneklemesi.</template>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.edge { stroke: var(--c-line); stroke-width: 1.6; transition: stroke .3s; }
.edge.on { stroke: var(--c-data); stroke-width: 2.4; stroke-dasharray: 7 5; animation: flow 0.9s linear infinite; }
.edge.on.gen { stroke: var(--c-noise); }
.edge.on.both { stroke: var(--c-ink); }
@keyframes flow { to { stroke-dashoffset: -24; } }
.nd { transition: opacity .3s; }
.nd.off { opacity: 0.25; }
.nl { font: 600 12.5px var(--f-mono); }
.ns { font: 10px var(--f-sans, sans-serif); opacity: 0.85; }
.lbl { font: 600 11.5px var(--f-mono); fill: var(--c-muted); letter-spacing: 0.04em; }
.lbl.data { fill: var(--c-data); }
.lbl.noise { fill: var(--c-noise-text); }
.demo button.tok { padding: 0.2rem 0.65rem; font-size: 0.82rem; }
</style>
