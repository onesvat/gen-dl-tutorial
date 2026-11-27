<script setup lang="ts">
// Expandable derivation panel: a "∑" button at the bottom right of the slide; when clicked,
// the steps inside the slot (each top-level element is one step) open one by one.
import { computed, onBeforeUnmount, ref, useSlots, watch } from 'vue'
import { onSlideLeave } from '@slidev/client'
import { t } from '../lib/i18n'

const props = defineProps<{ title: string }>()
const slots = useSlots()
const open = ref(false)
const shown = ref(1)

const steps = computed(() => (slots.default?.() ?? []).filter(v => typeof v.type !== 'symbol' || (v.children && String(v.children).trim())))
const total = computed(() => steps.value.length)

function toggle() { open.value = !open.value; shown.value = 1 }
onSlideLeave(() => { open.value = false })

// While the panel is open, the remote/keyboard advances the derivation instead of the slide.
function onKey(e: KeyboardEvent) {
  const next = ['ArrowRight', 'ArrowDown', ' ', 'PageDown', 'Enter']
  const prev = ['ArrowLeft', 'ArrowUp', 'PageUp']
  if (next.includes(e.key)) shown.value = Math.min(total.value, shown.value + 1)
  else if (prev.includes(e.key)) shown.value = Math.max(1, shown.value - 1)
  else if (e.key === 'Escape') open.value = false
  else return
  e.preventDefault()
  e.stopImmediatePropagation()
}
watch(open, (o) => {
  if (o) window.addEventListener('keydown', onKey, true)
  else window.removeEventListener('keydown', onKey, true)
})
onBeforeUnmount(() => window.removeEventListener('keydown', onKey, true))
</script>

<template>
  <button class="deriv-btn" :title="props.title" @click.stop="toggle">∑ {{ props.title }}</button>
  <Transition name="deriv">
    <div v-if="open" class="deriv-panel" @click.stop @keydown.stop>
      <div class="deriv-head">
        <span class="eyebrow">{{ t('Türetim', 'Derivation') }}</span>
        <h2>{{ props.title }}</h2>
        <button class="deriv-x" @click="open = false">✕</button>
      </div>
      <div class="deriv-body">
        <component :is="s" v-for="(s, i) in steps.slice(0, shown)" :key="i" />
      </div>
      <div class="deriv-foot">
        <span class="mono muted">{{ shown }} / {{ total }}</span>
        <button :disabled="shown <= 1" @click="shown--">{{ t('← geri', '← back') }}</button>
        <button :disabled="shown >= total" class="primary" @click="shown++">{{ t('sonraki adım →', 'next step →') }}</button>
        <button @click="shown = total">{{ t('tümü', 'all') }}</button>
      </div>
    </div>
  </Transition>
</template>

<style scoped>
.deriv-btn {
  position: absolute; right: 1.2rem; bottom: 1rem; z-index: 20;
  font-family: var(--f-mono); font-size: 0.68rem; padding: 0.25rem 0.7rem;
  border-radius: 999px; border: 1.5px solid var(--c-ink); background: var(--c-card); color: var(--c-ink);
  cursor: pointer;
}
.deriv-btn:hover { background: var(--c-ink); color: #F3F1EA; }
.deriv-panel {
  position: absolute; inset: 1.2rem; z-index: 30; display: flex; flex-direction: column;
  background: var(--c-card); border: 1.5px solid var(--c-ink); border-radius: 14px;
  box-shadow: 0 20px 60px rgba(22, 27, 46, .25); padding: 1.1rem 1.6rem;
}
.deriv-head { position: relative; }
.deriv-head h2 { font-family: var(--f-display); font-size: 1.3rem; margin: 0; }
.deriv-x { position: absolute; right: 0; top: 0; border: none; background: none; font-size: 1rem; cursor: pointer; }
.deriv-body { flex: 1; overflow: auto; padding: 0.8rem 0; font-size: 1rem; line-height: 1.6; }
.deriv-body :deep(p) { margin: 0 0 1.1rem; }
.deriv-foot { display: flex; gap: 0.6rem; align-items: center; justify-content: flex-end; }
.deriv-foot button {
  font-size: 0.7rem; padding: 0.25rem 0.8rem; border-radius: 999px;
  border: 1.5px solid var(--c-line); background: var(--c-card); cursor: pointer;
}
.deriv-foot button.primary { background: var(--c-ink); color: #F3F1EA; border-color: var(--c-ink); }
.deriv-foot button:disabled { opacity: .35; cursor: default; }
.deriv-enter-active, .deriv-leave-active { transition: all .2s ease; }
.deriv-enter-from, .deriv-leave-to { opacity: 0; transform: translateY(8px); }
</style>
