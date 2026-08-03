<script setup>
import { computed } from 'vue'
import { BookOpen, Clock3, CloudSun, Search, TerminalSquare, Wrench } from '@lucide/vue'

const props = defineProps({ name: { type: String, default: '' } })
const icons = {
  get_time: Clock3,
  get_weather: CloudSun,
  search_web: Search,
  rag_search: BookOpen,
  exec_command: TerminalSquare,
}
const icon = computed(() => icons[String(props.name || '')] || Wrench)
</script>

<template>
  <component :is="icon" :size="16" :stroke-width="1.9" aria-hidden="true" />
</template>
