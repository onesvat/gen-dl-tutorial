<script setup lang="ts">
// Mounts a slide-deck demo in the browser only and scales its fixed slide-sized layout to the page width.
import { computed, defineAsyncComponent, onBeforeUnmount, onMounted, ref, useSlots } from 'vue'
const props = defineProps<{ name: string, title: string, slide?: number | string, width?: number, opts?: Record<string, unknown> }>()
const all = import.meta.glob('../../../slides/components/*.vue')
const Comp = computed(() => defineAsyncComponent(all[`../../../slides/components/${props.name}.vue`] as any))
const ready = ref(false), open = ref(false)
const box = ref<HTMLElement>(), scale = ref(1)
const w = props.width ?? 1184 // content width of a 1280 px slide
const big = ref(false)
const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') big.value = false }
let ro: ResizeObserver | undefined
onMounted(() => {
  ready.value = true
  window.addEventListener('keydown', onKey)
  ro = new ResizeObserver(() => { if (box.value) scale.value = Math.min(1, (box.value.clientWidth - 28) / w) })
  if (box.value) ro.observe(box.value)
})
onBeforeUnmount(() => { ro?.disconnect(); window.removeEventListener('keydown', onKey) })
const slots = useSlots()
</script>

<template>
  <figure class="demo-frame vp-raw" :class="{ big }">
    <figcaption>
      <b>Interactive demo.</b> {{ title }}
      <a v-if="slide" class="slide-link" :href="`https://onesvat.github.io/gen-dl-tutorial/en/${slide}`" target="_blank" rel="noreferrer">slide {{ slide }} ↗</a>
      <button v-if="open" class="demo-expand" @click="big = !big">{{ big ? 'Close' : 'Expand' }}</button>
    </figcaption>
    <div ref="box" class="demo-box">
      <button v-if="!open" class="demo-open" @click="open = true">▶ Open the demo</button>
      <div v-else-if="ready" class="demo-scale" :style="{ width: `${w}px`, zoom: scale }">
        <component :is="Comp" v-bind="opts || {}" />
      </div>
    </div>
    <p v-if="slots.default" class="demo-note"><slot /></p>
  </figure>
</template>
