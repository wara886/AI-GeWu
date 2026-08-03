<script setup>
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { Check, ChevronDown, Eye, FileText, LoaderCircle, RefreshCw, Trash2, Upload } from '@lucide/vue'
import { bridge, hasAuthToken } from '../api'
import { useDocumentStore } from '../stores/documents'
import { DOCUMENT_ACCEPT, DOCUMENT_ATTACHMENT_SUFFIXES } from '../attachments'

const store = useDocumentStore()
const personalOpen = ref(typeof window === 'undefined' || !window.matchMedia('(max-width: 760px)').matches)
const libraryOpen = ref(false)
const dragging = ref(false)
const input = ref(null)
const authenticated = ref(hasAuthToken())

function togglePersonal() {
  personalOpen.value = !personalOpen.value
  if (personalOpen.value) libraryOpen.value = false
}

function toggleLibrary() {
  libraryOpen.value = !libraryOpen.value
  if (libraryOpen.value) personalOpen.value = false
}

function documentId(item) {
  return String(item.id || item.doc_id || item.doc_hash || '')
}

async function uploadFiles(files) {
  for (const file of Array.from(files || [])) {
    const suffix = String(file.name || '').toLowerCase().split('.').pop()
    if (!DOCUMENT_ATTACHMENT_SUFFIXES.has(suffix)) {
      store.error = `${file.name} 不是支持的文档格式`
      continue
    }
    try {
      await store.upload(file)
    } catch (error) {
      store.error = error.message || '上传失败'
    }
  }
}

async function onFileChange(event) {
  await uploadFiles(event.target.files)
  event.target.value = ''
}

async function onDrop(event) {
  dragging.value = false
  await uploadFiles(event.dataTransfer.files)
}

async function remove(item) {
  try {
    await store.remove(documentId(item))
  } catch {
    // The store restores the optimistic row and exposes the error inline.
  }
}

async function ingest(item) {
  try {
    await store.ingest(documentId(item), item.latest_version_id || '')
  } catch {
    // The store exposes the actionable error inline.
  }
}

function openDocument(item) {
  bridge().openDocument?.(documentId(item))
}

function toggleSelection(item) {
  store.toggleSelection(documentId(item))
}

function syncAuthentication() {
  authenticated.value = hasAuthToken()
}

onMounted(() => {
  syncAuthentication()
  window.addEventListener('agi:user-changed', syncAuthentication)
  store.load()
})
onBeforeUnmount(() => window.removeEventListener('agi:user-changed', syncAuthentication))
</script>

<template>
  <section class="vue-documents" aria-label="资料与技术文档">
    <button class="sec-label kb-label foldable vue-section-toggle" :class="{ open: personalOpen }" type="button" :aria-expanded="personalOpen" :aria-label="personalOpen ? '收起个人资料' : '展开个人资料'" aria-controls="vue-personal-documents" @click="togglePersonal">
      <span>个人资料</span>
      <ChevronDown :size="17" class="vue-section-chevron" aria-hidden="true" />
    </button>
    <div v-show="personalOpen" id="vue-personal-documents" class="blackhole vue-personal-documents">
      <button class="upload-zone vue-upload-zone" :class="{ drag: dragging, busy: store.uploading }" type="button" :disabled="store.uploading || !authenticated" @click="input?.click()" @dragover.prevent="dragging = true" @dragleave="dragging = false" @drop.prevent="onDrop">
        <LoaderCircle v-if="store.uploading" :size="21" class="spinning" aria-hidden="true" />
        <Upload v-else :size="21" aria-hidden="true" />
        <span class="uz-text">{{ !authenticated ? '登录后上传学习资料' : (store.uploading ? '正在处理资料' : '上传学习资料') }}</span>
        <span class="uz-sub">{{ authenticated ? '代码、文本、PDF、Word、PPT 或 Excel' : '匿名会话不保存个人文件' }}</span>
      </button>
      <input ref="input" class="vue-file-input" type="file" :accept="DOCUMENT_ACCEPT" multiple :disabled="!authenticated" @change="onFileChange">

      <div v-if="store.error" class="vue-document-message error" role="alert">{{ store.error }}</div>
      <div v-else-if="store.notice" class="vue-document-message">{{ store.notice }}</div>
      <div class="doc-list">
        <div v-if="store.loading && !store.uploaded.length" class="doc-empty vue-inline-state"><LoaderCircle :size="14" class="spinning" aria-hidden="true" />正在读取资料</div>
        <div v-else-if="!store.uploaded.length" class="doc-empty">暂无上传文件；内置技术文档仍可检索</div>
        <template v-else>
          <div v-for="item in store.uploaded.slice(0, 6)" :key="documentId(item)" class="doc-item vue-doc-item">
            <button class="vue-doc-select" :class="{ selected: store.selectedIds.includes(documentId(item)) }" type="button" :title="store.selectedIds.includes(documentId(item)) ? '取消限定此文档' : '限定检索此文档'" :aria-pressed="store.selectedIds.includes(documentId(item))" @click="toggleSelection(item)">
              <Check :size="13" aria-hidden="true" />
            </button>
            <span class="doc-name" :title="item.title || item.name">{{ item.title || item.name || documentId(item) }}</span>
            <span class="doc-chunks">{{ Number(item.chunk_count ?? item.chunks ?? 0) }} 块</span>
            <button class="vue-doc-icon-button danger" type="button" :disabled="store.removingIds.includes(documentId(item))" :aria-label="`删除 ${item.title || item.name || '文档'}`" title="删除" @click="remove(item)">
              <LoaderCircle v-if="store.removingIds.includes(documentId(item))" :size="14" class="spinning" aria-hidden="true" />
              <Trash2 v-else :size="14" aria-hidden="true" />
            </button>
          </div>
        </template>
      </div>
    </div>

    <button class="sec-label library-label foldable vue-section-toggle" :class="{ open: libraryOpen }" type="button" :aria-expanded="libraryOpen" :aria-label="libraryOpen ? '收起技术文档库' : '展开技术文档库'" aria-controls="vue-library-documents" @click="toggleLibrary">
      <span>技术文档库</span>
      <ChevronDown :size="17" class="vue-section-chevron" aria-hidden="true" />
    </button>
    <div v-show="libraryOpen" id="vue-library-documents" class="blackhole vue-library-documents">
      <div class="section-helper in-panel">内置技术资料，已用于知识库检索</div>
      <div class="doc-list">
        <div v-if="store.loading && !store.library.length" class="doc-empty vue-inline-state"><LoaderCircle :size="14" class="spinning" aria-hidden="true" />正在读取文档库</div>
        <div v-else-if="!store.library.length" class="doc-empty">暂无文档记录；内置技术文档仍在知识库中</div>
        <template v-else>
          <article v-for="item in store.library.slice(0, 6)" :key="documentId(item)" class="vue-library-row">
            <button class="vue-doc-select" :class="{ selected: store.selectedIds.includes(documentId(item)) }" type="button" :title="store.selectedIds.includes(documentId(item)) ? '取消限定此文档' : '限定检索此文档'" :aria-pressed="store.selectedIds.includes(documentId(item))" @click="toggleSelection(item)">
              <Check v-if="store.selectedIds.includes(documentId(item))" :size="13" aria-hidden="true" />
              <FileText v-else :size="14" aria-hidden="true" />
            </button>
            <div class="vue-library-body">
              <div class="vue-library-title" :title="item.title || documentId(item)">{{ item.title || documentId(item) }}</div>
              <div class="vue-library-meta">
                <span v-if="item.latest_version">v{{ item.latest_version }}</span>
                <span class="doc-index-status" :class="{ pending: item.rag_index_status !== 'indexed' }">{{ item.rag_index_status === 'indexed' ? `已入库 ${Number(item.rag_chunk_count || item.chunk_count || 0)} 块` : '未入库' }}</span>
              </div>
            </div>
            <div class="vue-library-actions">
              <button class="vue-doc-icon-button" type="button" title="查看" :aria-label="`查看 ${item.title || '文档'}`" @click="openDocument(item)"><Eye :size="14" aria-hidden="true" /></button>
              <button v-if="authenticated" class="vue-doc-icon-button" type="button" :disabled="store.ingestingIds.includes(documentId(item))" :title="item.rag_index_status === 'indexed' ? '重建索引' : '生成索引'" :aria-label="`${item.rag_index_status === 'indexed' ? '重建索引' : '生成索引'} ${item.title || '文档'}`" @click="ingest(item)">
                <LoaderCircle v-if="store.ingestingIds.includes(documentId(item))" :size="14" class="spinning" aria-hidden="true" />
                <RefreshCw v-else :size="14" aria-hidden="true" />
              </button>
            </div>
          </article>
        </template>
      </div>
    </div>
  </section>
</template>
