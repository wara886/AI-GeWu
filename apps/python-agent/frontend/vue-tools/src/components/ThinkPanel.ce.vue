<script setup>
import { computed, ref, watch } from 'vue'
import { ChevronRight, LoaderCircle, Sparkles } from '@lucide/vue'

const props = defineProps({
  label: { type: String, default: 'AI-GeWu 助手' },
  badge: { type: String, default: '处理过程' },
  tone: { type: String, default: 'react' },
  payload: { type: String, default: '' },
  initialOpen: { type: Boolean, default: false },
  running: { type: Boolean, default: false },
})

const open = ref(props.initialOpen || props.running)
watch(() => props.running, (value, previous) => {
  if (value) open.value = true
  else if (previous) open.value = false
})

function parseLegacyRow(value) {
  if (value && typeof value === 'object') {
    return {
      category: String(value.category || value.type || 'planning'),
      label: String(value.label || value.type || '步骤'),
      tone: String(value.tone || value.type || 'thought').toLowerCase(),
      title: String(value.title || ''),
      content: String(value.content || ''),
      meta: String(value.meta || ''),
    }
  }
  const raw = String(value || '')
  if (!raw || typeof DOMParser === 'undefined') {
    return { category: 'planning', label: '步骤', tone: 'thought', title: '', content: raw, meta: '' }
  }
  const document = new DOMParser().parseFromString(raw, 'text/html')
  const typeNode = document.querySelector('.step-type')
  const titleNode = document.querySelector('.step-title')
  const metaNode = document.querySelector('.step-meta')
  const contentNode = document.querySelector('.step-content')
  const body = contentNode?.cloneNode(true)
  body?.querySelectorAll('.step-title,.step-meta').forEach(node => node.remove())
  const toneClass = Array.from(typeNode?.classList || []).find(item => item.startsWith('step-')) || 'step-thought'
  return {
    category: 'legacy',
    label: String(typeNode?.textContent || '步骤').trim(),
    tone: toneClass.replace(/^step-/, ''),
    title: String(titleNode?.textContent || '').trim(),
    content: String(body?.textContent || document.body.textContent || '').replace(/\s+/g, ' ').trim(),
    meta: String(metaNode?.textContent || '').trim(),
  }
}

const rows = computed(() => {
  try {
    const value = JSON.parse(decodeURIComponent(props.payload || ''))
    return Array.isArray(value) ? value.filter(Boolean).map(parseLegacyRow) : []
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
      <div v-for="(row, index) in rows" :key="index" class="step-row vue-process-row">
        <span class="step-type" :class="`step-${row.tone}`">{{ row.label }}</span>
        <div class="step-content">
          <div v-if="row.title" class="step-title">{{ row.title }}</div>
          <div v-if="row.content" class="vue-process-content">{{ row.content }}</div>
          <div v-if="row.meta" class="step-meta">{{ row.meta }}</div>
        </div>
      </div>
    </div>
  </section>
</template>
