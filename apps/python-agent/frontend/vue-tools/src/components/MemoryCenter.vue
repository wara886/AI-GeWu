<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { Brain, LoaderCircle, RefreshCw, RotateCcw, Trash2, X } from '@lucide/vue'
import { bridge, hasAuthToken } from '../api'
import { useMemoryStore } from '../stores/memory'

const store = useMemoryStore()
const open = ref(false)
const tab = ref('active')
const temporary = ref(Boolean(bridge().getMemoryMode?.()?.temporary))
const authenticated = ref(hasAuthToken())
const items = computed(() => tab.value === 'active' ? store.active : store.removed)

function setTemporary(event) {
  temporary.value = Boolean(event.target.checked)
  bridge().setTemporaryMemory?.(temporary.value)
}

function syncMode(event) {
  temporary.value = Boolean(event?.detail?.temporary ?? bridge().getMemoryMode?.()?.temporary)
}

function syncUser() {
  authenticated.value = hasAuthToken()
  if (authenticated.value) store.load()
}

function handleEscape(event) {
  if (event.key === 'Escape' && open.value) open.value = false
}

function formatTime(value) {
  if (!value) return '时间未知'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? '时间未知' : date.toLocaleString('zh-CN', { hour12: false })
}

onMounted(() => {
  window.addEventListener('agi:memory-mode-changed', syncMode)
  window.addEventListener('agi:sessions-changed', syncMode)
  window.addEventListener('agi:user-changed', syncUser)
  window.addEventListener('keydown', handleEscape)
  syncUser()
})
onBeforeUnmount(() => {
  window.removeEventListener('agi:memory-mode-changed', syncMode)
  window.removeEventListener('agi:sessions-changed', syncMode)
  window.removeEventListener('agi:user-changed', syncUser)
  window.removeEventListener('keydown', handleEscape)
})
</script>

<template>
  <div class="memory-host">
    <button class="memory-trigger" type="button" :aria-expanded="open" title="打开记忆中心" @click="open = true">
      <Brain :size="15" :stroke-width="1.9" aria-hidden="true" />
      <span>记忆</span>
    </button>
    <Teleport to="body">
      <div v-if="open" class="memory-backdrop" @click.self="open = false">
        <aside class="memory-drawer" role="dialog" aria-modal="true" aria-labelledby="memory-center-title">
          <header class="memory-header">
            <div>
              <h2 id="memory-center-title">记忆中心</h2>
              <p>查看和管理当前账号的长期记忆</p>
            </div>
            <div class="memory-header-actions">
              <button type="button" title="刷新" aria-label="刷新记忆" :disabled="store.loading || !authenticated" @click="store.load()">
                <RefreshCw :size="17" :class="{ spinning: store.loading }" />
              </button>
              <button type="button" title="关闭" aria-label="关闭记忆中心" @click="open = false"><X :size="18" /></button>
            </div>
          </header>
          <label class="memory-temporary-toggle">
            <span>
              <strong>临时会话</strong>
              <small>本会话不读取或写入长期记忆，短期对话仍保留</small>
            </span>
            <input type="checkbox" :checked="temporary" @change="setTemporary">
          </label>
          <div class="memory-tabs">
            <button type="button" :class="{ active: tab === 'active' }" @click="tab = 'active'">使用中 {{ store.active.length }}</button>
            <button type="button" :class="{ active: tab === 'removed' }" @click="tab = 'removed'">已移除 {{ store.removed.length }}</button>
          </div>
          <main class="memory-content">
            <div v-if="!authenticated" class="memory-empty">登录后可管理持久化记忆。</div>
            <div v-else-if="store.loading && !items.length" class="memory-empty">
              <LoaderCircle :size="18" class="spinning" />正在读取记忆
            </div>
            <div v-else-if="store.error" class="memory-empty error">{{ store.error }}</div>
            <div v-else-if="!items.length" class="memory-empty">暂无{{ tab === 'active' ? '长期记忆' : '已移除记忆' }}</div>
            <template v-else>
              <article v-for="item in items" :key="item.id" class="memory-row">
                <div class="memory-row-main">
                  <p>{{ item.content }}</p>
                  <div class="memory-row-meta">
                    <span>{{ item.category || 'general' }}</span>
                    <span>重要度 {{ Number(item.importance || 0).toFixed(2) }}</span>
                    <span>{{ formatTime(item.last_accessed || item.created_at) }}</span>
                  </div>
                </div>
                <button v-if="tab === 'active'" type="button" title="移除记忆" :aria-label="`移除记忆：${item.content}`" @click="store.remove(item.id)">
                  <Trash2 :size="15" />
                </button>
                <button v-else type="button" title="恢复记忆" :aria-label="`恢复记忆：${item.content}`" @click="store.restore(item.id)">
                  <RotateCcw :size="15" />
                </button>
              </article>
            </template>
          </main>
        </aside>
      </div>
    </Teleport>
  </div>
</template>
