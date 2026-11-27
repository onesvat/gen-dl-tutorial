<script setup lang="ts">
// Modern text-to-image pipeline; clicking a part's label jumps to the related section.
// The return slide number is stored in sessionStorage; global-top.vue shows the "↩ hatta dön" button.
import { useNav } from '@slidev/client'
import { t } from '../lib/i18n'

const nav = useNav()
interface Link { t: string, to: string }
interface Box { label: string, kind?: 'noise' | 'data' | 'net', sub: string, links: Link[] }
const BOXES: Box[] = [
  { label: 'Prompt', sub: t('metin', 'text'), links: [] },
  { label: t('Metin encoder', 'Text encoder'), kind: 'net', sub: 'CLIP+T5 · Gemma-2', links: [{ t: 'cross-attn', to: 'xattn' }] },
  { label: 'z ~ N(0, I)', kind: 'noise', sub: t('latent gürültü', 'latent noise'), links: [{ t: t('gürültü', 'noise'), to: 'diffusion' }, { t: 'latent', to: 'ldm' }] },
  { label: 'DiT × N', kind: 'net', sub: 'v<sub>θ</sub>(z<sub>t</sub>, t, c)', links: [{ t: 'DiT', to: 'dit' }, { t: 'flow ODE', to: 'flow' }, { t: 'CFG', to: 'cfg' }] },
  { label: 'VAE decoder', kind: 'net', sub: 'z → x', links: [{ t: 'VAE', to: 'vae' }] },
  { label: t('Görüntü', 'Image'), kind: 'data', sub: '1024²×3', links: [] },
]
function jump(to: string) {
  try { sessionStorage.setItem('returnTo', String(nav.currentSlideNo.value)) }
  catch {}
  nav.go(to)
}
</script>

<template>
  <div class="pl">
    <template v-for="(b, i) in BOXES" :key="i">
      <div class="col">
        <div class="node" :class="b.kind ?? 'op'">
          <div class="lab" v-html="b.label" />
          <div class="sub" v-html="b.sub" />
        </div>
        <div class="links">
          <button v-for="l in b.links" :key="l.to" class="chip" @click="jump(l.to)">↗ {{ l.t }}</button>
        </div>
      </div>
      <div v-if="i < BOXES.length - 1" class="arrow">→</div>
    </template>
  </div>
</template>

<style scoped>
.pl { display: flex; align-items: flex-start; justify-content: space-between; gap: 0.45rem; width: 100%; }
.col { display: flex; flex-direction: column; align-items: center; gap: 0.35rem; flex: 1; }
.node { border-radius: 11px; padding: 0.56rem 0.9rem; text-align: center; border: 1.5px solid #C9C3B4; background: var(--c-card); width: 100%; }
.node .lab { font-family: var(--f-mono); font-size: 0.95rem; font-weight: 500; white-space: nowrap; }
.node .sub { font-size: 0.74rem; color: var(--c-muted); margin-top: 0.14rem; white-space: nowrap; }
.node.noise { background: #FBEEE3; border-color: var(--c-noise); }
.node.data { background: var(--c-data-soft); border-color: var(--c-data); }
.node.net { background: var(--c-ink); border-color: var(--c-ink); }
.node.net .lab { color: #F3F1EA; font-family: var(--f-display); font-weight: 600; }
.node.net .sub { color: #C9CEDC; }
.links { display: flex; gap: 0.22rem; flex-wrap: nowrap; justify-content: center; }
.chip { font: 500 0.68rem var(--f-mono); padding: 0.12rem 0.42rem; border-radius: 999px; border: 1px solid var(--c-data); color: var(--c-data); background: var(--c-card); cursor: pointer; white-space: nowrap; }
.chip:hover { background: var(--c-data); color: white; }
.arrow { color: #8A8F9E; font-size: 1.15rem; font-weight: 600; margin-top: 0.8rem; flex-shrink: 0; }
</style>
