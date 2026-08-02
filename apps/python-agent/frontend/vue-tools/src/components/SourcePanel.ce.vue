<script setup>
import { computed, ref } from 'vue'
import { BookOpen, ChevronRight, ExternalLink } from '@lucide/vue'
import { boundedSourcePreview } from '../sourcePreview'

const props = defineProps({ payload: { type: String, default: '' } })
const open = ref(false)

const data = computed(() => {
  try {
    return JSON.parse(decodeURIComponent(props.payload || '')) || {}
  } catch {
    return {}
  }
})

const sources = computed(() => {
  const seen = new Set()
  const result = []
  for (const item of Array.isArray(data.value.sources) ? data.value.sources : []) {
    const key = [item.title, item.source_path, item.source_url, item.doc_id, item.domain].join('|')
    if (seen.has(key)) continue
    seen.add(key)
    result.push(item)
    if (result.length >= 5) break
  }
  return result
})

const gate = computed(() => {
  const diagnostics = data.value.diagnostics || {}
  const decision = diagnostics?.answer_gate?.decision || ''
  const routes = Array.isArray(diagnostics.active_routes) ? diagnostics.active_routes : []
  if (diagnostics.fallback_to_chat || decision === 'fallback') return { label: '接近资料', badge: '未用于回答', tone: 'partial' }
  if (decision === 'block') return { label: '接近资料', badge: '证据不足', tone: 'block' }
  if (decision === 'partial') return { label: '部分来源', badge: '部分命中', tone: 'partial' }
  if (routes.includes('kg') || Number(diagnostics.kg_result_hits || 0) > 0) return { label: '图谱来源', badge: 'GraphRAG', tone: 'rag' }
  return { label: '检索来源', badge: '知识检索', tone: 'rag' }
})

const degradation = computed(() => {
  const diagnostics = data.value.diagnostics || {}
  const active = Array.isArray(diagnostics.active_routes) ? diagnostics.active_routes : []
  const failed = Array.isArray(diagnostics.failed_routes) ? diagnostics.failed_routes : []
  const fallback = String(diagnostics.fallback || '')
  if (!failed.length && !fallback) return ''
  const parts = []
  if (failed.length) parts.push(`不可用：${failed.join('、')}`)
  if (active.length) parts.push(`本轮使用：${active.join(' + ')}`)
  if (fallback) parts.push(`降级策略：${fallback}`)
  return parts.join(' · ')
})

function preview(item) {
  return boundedSourcePreview(item.content || item?.chunk?.content || '')
}

function title(item) {
  return String(item.title || item.source_path || item.source || 'Knowledge Base')
    .replace(/^#+\s*/, '')
    .replace(/\s*\{#[^}]+\}\s*$/, '')
    .trim()
}

function sourceType(item) {
  const value = String(item.source_path || item.source || item?.metadata?.source_path || '').toLowerCase()
  if (value.includes('upload')) return '上传文档'
  if (value.includes('bm25') || value.includes('elastic')) return 'BM25'
  if (value.includes('kg') || value.includes('graph') || value.includes('neo4j')) return '图谱'
  if (value.includes('vector') || value.includes('milvus') || value.includes('dense')) return '向量'
  return '融合检索'
}

function relevance(item) {
  const explicit = String(item.relevance_level || '').toLowerCase()
  if (['high', '高', 'highly_relevant'].includes(explicit)) return '高相关'
  if (['medium', '中', 'relevant'].includes(explicit)) return '中相关'
  if (['low', '低'].includes(explicit)) return '低相关'
  return '相关来源'
}

function safeUrl(value) {
  try {
    const parsed = new URL(String(value || ''))
    return ['http:', 'https:'].includes(parsed.protocol) ? parsed.href : ''
  } catch {
    return ''
  }
}
</script>

<template>
  <section v-if="sources.length || data.summary" class="vue-source-panel">
    <button class="vue-source-header" type="button" :aria-expanded="open" @click="open = !open">
      <BookOpen :size="15" aria-hidden="true" />
      <span>{{ gate.label }}</span>
      <span class="vue-source-count">{{ sources.length }}</span>
      <span class="think-badge" :class="{ 'badge-rag': gate.tone === 'rag', 'badge-rag-partial': gate.tone === 'partial', 'badge-rag-block': gate.tone === 'block' }">{{ gate.badge }}</span>
      <ChevronRight :size="15" class="vue-panel-chevron" :class="{ open }" aria-hidden="true" />
    </button>
    <div v-show="open" class="vue-source-list">
      <p v-if="data.summary" class="vue-source-summary">{{ data.summary }}</p>
      <p v-if="degradation" class="vue-source-summary">{{ degradation }}</p>
      <article v-for="(item, index) in sources" :key="index" class="vue-source-card">
        <div class="vue-source-title">{{ title(item) }}</div>
        <div class="vue-source-meta">
          <span>{{ sourceType(item) }}</span>
          <span>{{ relevance(item) }}</span>
          <span v-if="item.domain">{{ item.domain }}</span>
        </div>
        <p v-if="preview(item).text" class="vue-source-preview">{{ preview(item).text }}{{ preview(item).truncated ? '…' : '' }}</p>
        <a v-if="safeUrl(item.source_url)" :href="safeUrl(item.source_url)" target="_blank" rel="noopener noreferrer">查看来源 <ExternalLink :size="12" aria-hidden="true" /></a>
      </article>
    </div>
  </section>
</template>
