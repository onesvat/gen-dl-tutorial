<script setup lang="ts">
// Simple data-flow strip: boxes with arrows between them.
// kind: 'noise' | 'data' | 'net' | 'op' (default op)
defineProps<{
  items: { label: string, kind?: 'noise' | 'data' | 'net' | 'op', sub?: string }[]
  compact?: boolean
}>()
</script>

<template>
  <div class="flowrow" :class="{ compact }">
    <template v-for="(it, i) in items" :key="i">
      <div class="node" :class="it.kind ?? 'op'">
        <div class="lab" v-html="it.label" />
        <div v-if="it.sub" class="sub" v-html="it.sub" />
      </div>
      <div v-if="i < items.length - 1" class="arrow">→</div>
    </template>
  </div>
</template>

<style scoped>
.flowrow { display: flex; align-items: center; gap: 0.6rem; flex-wrap: nowrap; }
.node { border-radius: 11px; padding: 0.56rem 1.05rem; text-align: center; border: 1.5px solid #C9C3B4; background: var(--c-card); }
.node .lab { font-family: var(--f-mono); font-size: 1rem; font-weight: 500; white-space: nowrap; line-height: 1.25; }
.node .sub { font-size: 0.76rem; color: var(--c-muted); margin-top: 0.16rem; white-space: nowrap; line-height: 1.2; }
.node.noise { background: #FBEEE3; border-color: var(--c-noise); }
.node.data { background: var(--c-data-soft); border-color: var(--c-data); }
.node.net { background: var(--c-ink); border-color: var(--c-ink); }
.node.net .lab { color: #F3F1EA; font-family: var(--f-display); font-weight: 600; }
.node.net .sub { color: #C9CEDC; }
.arrow { color: #8A8F9E; font-size: 1.2rem; font-weight: 600; flex-shrink: 0; }

.flowrow.compact { gap: 0.45rem; }
.flowrow.compact .node { padding: 0.48rem 0.78rem; }
.flowrow.compact .node .lab { font-size: 0.9rem; }
.flowrow.compact .node .sub { font-size: 0.72rem; }
.flowrow.compact .arrow { font-size: 1.05rem; }
</style>
