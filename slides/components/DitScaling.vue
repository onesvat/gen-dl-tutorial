<script setup lang="ts">
// DiT scaling: 12 models (S/B/L/XL × p = 8/4/2), Gflops (log) vs FID-50K.
// Data: DiT paper, Table 4 (ImageNet 256, 400K steps, no guidance). Peebles & Xie, ICCV 2023.
import { computed, ref } from 'vue'
import { isEn, t } from '../lib/i18n'

const ROWS = [
  ['S', 8, 0.36, 33, 153.60], ['S', 4, 1.41, 33, 100.41], ['S', 2, 6.06, 33, 68.40],
  ['B', 8, 1.42, 131, 122.74], ['B', 4, 5.56, 130, 68.38], ['B', 2, 23.01, 130, 43.47],
  ['L', 8, 5.01, 459, 118.87], ['L', 4, 19.70, 458, 45.64], ['L', 2, 80.71, 458, 23.33],
  ['XL', 8, 7.39, 676, 106.41], ['XL', 4, 29.05, 675, 43.01], ['XL', 2, 118.64, 675, 19.47],
] as const
type Row = { m: string, p: number, gf: number, par: number, fid: number }
const pts: Row[] = ROWS.map(([m, p, gf, par, fid]) => ({ m, p, gf, par, fid }))
const SIZES = ['S', 'B', 'L', 'XL']
const COL: Record<string, string> = { S: '#9DB2E3', B: '#6C8BD6', L: '#3F67C9', XL: '#1B3C8F' }

const W = 820, H = 520, ML = 54, MR = 24, MT = 18, MB = 44
const X = (gf: number) => ML + ((Math.log10(gf) - Math.log10(0.25)) / (Math.log10(200) - Math.log10(0.25))) * (W - ML - MR)
const Y = (fid: number) => MT + (1 - fid / 160) * (H - MT - MB)
const XT = [0.3, 1, 3, 10, 30, 100]
const YT = [0, 40, 80, 120, 160]

const view = ref<'none' | 'patch' | 'size'>('patch')
const hov = ref<Row | null>(pts[11])
const lines = computed(() => {
  if (view.value === 'patch') return SIZES.map(m => ({ c: COL[m], pts: pts.filter(r => r.m === m) }))
  if (view.value === 'size') return [8, 4, 2].map(p => ({ c: 'var(--c-noise)', pts: pts.filter(r => r.p === p) }))
  return []
})
// Label offsets for overlapping points (S/2 ≈ B/4, B/2 ≈ L/4)
const OFF: Record<string, [number, number]> = { S2: [11, 16], B4: [-36, 18], B2: [10, 17], L4: [-38, 16] }
const lx = (r: Row) => X(r.gf) + (OFF[r.m + r.p]?.[0] ?? 9)
const ly = (r: Row) => Y(r.fid) + (OFF[r.m + r.p]?.[1] ?? -7)
const poly = (r: Row[]) => r.map(q => `${X(q.gf)},${Y(q.fid)}`).join(' ')
</script>

<template>
  <div class="demo flex gap-7 items-start mt-4">
    <svg :width="W" :height="H" class="rounded-xl shrink-0" style="background: var(--c-card); border: 1.5px solid var(--c-line)">
      <g v-for="t in XT" :key="`x${t}`">
        <line :x1="X(t)" :x2="X(t)" :y1="MT" :y2="H - MB" stroke="var(--c-line)" />
        <text :x="X(t)" :y="H - MB + 16" text-anchor="middle" class="ax">{{ t }}</text>
      </g>
      <g v-for="t in YT" :key="`y${t}`">
        <line :x1="ML" :x2="W - MR" :y1="Y(t)" :y2="Y(t)" stroke="var(--c-line)" />
        <text :x="ML - 8" :y="Y(t) + 4" text-anchor="end" class="ax">{{ t }}</text>
      </g>
      <text :x="(W + ML) / 2" :y="H - 6" text-anchor="middle" class="ax b">Transformer Gflops (log) →</text>
      <text :x="16" :y="(H - MB) / 2" text-anchor="middle" class="ax b" :transform="`rotate(-90 16 ${(H - MB) / 2})`">FID-50K ↓</text>
      <polyline v-for="(l, i) in lines" :key="`l${i}`" :points="poly(l.pts)" fill="none" :stroke="l.c" stroke-width="2.6" :stroke-dasharray="view === 'size' ? '6 4' : ''" />
      <g v-for="r in pts" :key="`${r.m}${r.p}`" style="cursor: pointer" @pointerenter="hov = r">
        <circle :cx="X(r.gf)" :cy="Y(r.fid)" :r="hov === r ? 9 : 7" :fill="COL[r.m]" stroke="white" stroke-width="1.8" />
        <text :x="lx(r)" :y="ly(r)" class="pl">{{ r.m }}/{{ r.p }}</text>
      </g>
    </svg>
    <div class="flex flex-col gap-5 flex-1 justify-between" style="min-height: 520px">
      <div class="flex flex-col gap-2">
        <button class="!py-1.5 !text-[0.88rem]" :class="{ active: view === 'patch' }" @click="view = 'patch'">{{ t('aynı model', 'same model') }}, p ↓ (8 → 4 → 2)</button>
        <button class="!py-1.5 !text-[0.88rem]" :class="{ active: view === 'size' }" @click="view = 'size'">{{ t('aynı p, model', 'same p, model') }} ↑ (S → XL)</button>
        <button class="!py-1.5 !text-[0.88rem]" :class="{ active: view === 'none' }" @click="view = 'none'">{{ t('yalnız noktalar', 'points only') }}</button>
      </div>
      <div v-if="hov" class="card roomy !py-5 readout leading-relaxed text-[0.94rem] flex flex-col gap-1.5">
        <div class="text-lg"><b>DiT-{{ hov.m }}/{{ hov.p }}</b></div>
        <div>Gflops <b>{{ hov.gf }}</b></div>
        <div>{{ t('parametre', 'parameters') }} <b>{{ hov.par }}M</b></div>
        <div>{{ t('token', 'tokens') }} <b>{{ (32 / hov.p) ** 2 }}</b></div>
        <div>FID <b class="data">{{ hov.fid }}</b></div>
      </div>
      <div class="mathbox roomy text-[0.92rem] muted leading-relaxed">
        <template v-if="isEn">The parameter count hardly changes with p; what determines quality is <b>compute</b>. In the paper the Gflops–FID correlation is <b>−0.93</b>.
        ImageNet 256, 400K steps, no guidance.</template>
        <template v-else>Parametre sayısı p ile neredeyse hiç değişmiyor; kaliteyi belirleyen <b>hesap</b>. Makalede Gflops–FID korelasyonu <b>−0.93</b>.
        ImageNet 256, 400K adım, guidance yok.</template>
      </div>
    </div>
  </div>
</template>

<style scoped>
.ax { font: 12px var(--f-mono); fill: var(--c-muted); }
.ax.b { font-weight: 600; }
.pl { font: 600 12px var(--f-mono); fill: var(--c-ink); }
</style>
