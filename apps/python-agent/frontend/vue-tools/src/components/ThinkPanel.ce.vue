<script setup>
import { computed, ref, watch } from 'vue'
import { ChevronRight, LoaderCircle, Sparkles } from '@lucide/vue'

const props = defineProps({
  label: { type: String, default: 'AI-Saber 助手' },
  badge: { type: String, default: '处理过程' },
  tone: { type: String, default: 'react' },
  payload: { type: String, default: '' },
  initialOpen: { type: Boolean, default: false },
  running: { type: Boolean, default: false },
})

const open = ref(props.initialOpen || props.running)
watch(() => props.running, value => { if (value) open.value = true })

const rows = computed(() => {
  try {
    const value = JSON.parse(decodeURIComponent(props.payload || ''))
    return Array.isArray(value) ? value.filter(Boolean) : []
  } catch {
    return []
  }
})
</script>

<template>
  <section v-if="rows.length" class="think-wrap process-panel vue-think-panel">
    <button class="think-header vue-think-header" :class="{ open }" type="button" :aria-expanded="open" @click="open = !open">
      <LoaderCircle v-if="running" :size="14" class="spinning" aria-hidden="true" />
      <Sparkles v-else :size="14" class="vue-panel-symbol" aria-hidden="true" />
      <span class="think-label">{{ label }}</span>
      <span class="think-badge" :class="`badge-${tone}`">{{ badge }}</span>
      <ChevronRight :size="15" class="vue-panel-chevron" aria-hidden="true" />
    </button>
    <div v-show="open" class="think-body open vue-think-body">
      <div v-for="(row, index) in rows" :key="index" class="vue-process-row" v-html="row"></div>
    </div>
  </section>
</template>
