<script setup lang="ts">
// Return buttons: back to the pipeline overview ("↩ hatta dön") and back from appendix demos ("↩ Ek dizinine dön" / "↩ Kapanışa dön").
import { useNav } from '@slidev/client'
import { computed, ref, watch } from 'vue'
import { t } from './lib/i18n'

const EK_DEMOS = new Set([
  'ek-reparam', 'ek-pixel', 'ek-cfg', 'ek-ldm',
  'ek-adaln', 'ek-scaling', 'ek-pair', 'ek-reflow',
])

const nav = useNav()
const ret = ref<string | null>(null)
const read = () => { try { ret.value = sessionStorage.getItem('returnTo') } catch { ret.value = null } }
watch(() => nav.currentSlideNo.value, read, { immediate: true })

const alias = computed(() => {
  const r = nav.currentSlideRoute.value as any
  return (r?.meta?.slide?.frontmatter?.routeAlias ?? r?.alias ?? '') as string
})
const showPipelineBack = computed(() => ret.value !== null && String(nav.currentSlideNo.value) !== ret.value)
const showEkIndexBack = computed(() => !showPipelineBack.value && EK_DEMOS.has(alias.value))
const showClosingBack = computed(() => !showPipelineBack.value && alias.value === 'ek')

function back() {
  const to = Number(ret.value)
  try { sessionStorage.removeItem('returnTo') } catch {}
  ret.value = null
  nav.go(to)
}
</script>

<template>
  <button v-if="showPipelineBack" class="ret" @click="back">{{ t('↩ hatta dön', '↩ back to pipeline') }} ({{ ret }})</button>
  <button v-else-if="showEkIndexBack" class="ret ek-ret" @click="nav.go('ek')">{{ t('↩ Ek dizinine dön', '↩ Back to Appendix index') }}</button>
  <button v-else-if="showClosingBack" class="ret ek-ret" @click="nav.go('kapanis')">{{ t('↩ Kapanışa dön', '↩ Back to closing') }}</button>
</template>

<style scoped>
.ret { position: absolute; top: 14px; right: 18px; z-index: 50; font: 600 0.72rem var(--f-mono); padding: 0.32rem 0.85rem; border-radius: 999px; background: var(--c-data); color: white; border: none; cursor: pointer; transition: opacity .15s; }
.ret:hover { opacity: 0.9; }
.ret.ek-ret { background: var(--c-ink); color: #F3F1EA; }
</style>
