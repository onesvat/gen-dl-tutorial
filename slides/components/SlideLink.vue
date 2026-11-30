<script setup lang="ts">
import { useNav } from '@slidev/client'

defineProps<{ to: string }>()
const { isPresenter, isPrintMode } = useNav()
</script>

<template>
  <Link :to="isPrintMode ? to : `${isPresenter ? '/presenter' : ''}/${to}`">
    <slot />
  </Link>
</template>
