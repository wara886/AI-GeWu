<script setup>
import { ref } from 'vue'
import { ChevronDown, Pencil, Plus, Trash2 } from '@lucide/vue'
import { bridge } from '../api'
import { useSessionStore } from '../stores/sessions'

const store = useSessionStore()
const open = ref(false)

function refresh() {
  store.syncFromLegacy()
}

function createSession() {
  bridge().createSession?.()
  refresh()
}

function selectSession(id) {
  bridge().selectSession?.(id)
  refresh()
}

function renameSession(event, session) {
  event.stopPropagation()
  const next = window.prompt('重命名对话', session.title || '新对话')
  if (next === null) return
  bridge().renameSession?.(session.id, next)
  refresh()
}

function removeSession(event, id) {
  event.stopPropagation()
  bridge().removeSession?.(id)
  refresh()
}

function formatDate(timestamp) {
  if (!timestamp) return ''
  return new Date(timestamp).toLocaleDateString('zh-CN', { month: 'short', day: 'numeric' })
}

refresh()
</script>

<template>
  <section class="vue-session-section" aria-label="近期对话">
    <button
      class="sec-label recent-label foldable vue-section-toggle"
      :class="{ open }"
      type="button"
      :aria-expanded="open"
      :aria-label="open ? '收起近期对话' : '展开近期对话'"
      aria-controls="vue-session-list"
      @click="open = !open"
    >
      <span>近期对话</span>
      <ChevronDown :size="17" class="vue-section-chevron" aria-hidden="true" />
    </button>

    <div v-show="open" id="vue-session-list" class="recent vue-session-list">
      <div v-if="!store.sessions.length" class="sess-empty">暂无对话记录</div>
      <div
        v-for="session in store.sessions"
        :key="session.id"
        class="session-item"
        :class="{ active: session.id === store.currentId }"
        role="button"
        tabindex="0"
        @click="selectSession(session.id)"
        @keydown.enter="selectSession(session.id)"
      >
        <div class="sess-info">
          <div class="sess-title">{{ session.title || '新对话' }}</div>
          <div class="sess-meta">{{ formatDate(session.ts) }}</div>
        </div>
        <button class="vue-session-action rename" type="button" title="重命名" aria-label="重命名对话" @click="renameSession($event, session)">
          <Pencil :size="14" aria-hidden="true" />
        </button>
        <button class="vue-session-action remove" type="button" title="删除" aria-label="删除对话" @click="removeSession($event, session.id)">
          <Trash2 :size="14" aria-hidden="true" />
        </button>
      </div>
    </div>

    <Teleport to="#sidebar-new-chat-root">
      <button class="new-chat-btn vue-new-chat" type="button" aria-label="新建对话" title="新建对话" @click="createSession">
        <Plus :size="16" aria-hidden="true" />
        <span>新建对话</span>
      </button>
    </Teleport>
  </section>
</template>
