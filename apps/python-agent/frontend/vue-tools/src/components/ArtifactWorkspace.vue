<template>
  <div class="artifact-host">
    <button
      class="artifact-trigger"
      type="button"
      :aria-expanded="open"
      aria-controls="artifact-workspace-drawer"
      title="打开产物工作区"
      @click="open = true"
    >
      <FolderKanban :size="15" :stroke-width="1.9" aria-hidden="true" />
      <span class="artifact-trigger-label">产物</span>
      <span v-if="store.total" class="artifact-trigger-count">{{ cappedTotal }}</span>
    </button>

    <Teleport to="body">
      <div v-if="open" class="artifact-backdrop" @click.self="close">
        <aside
          id="artifact-workspace-drawer"
          class="artifact-drawer"
          role="dialog"
          aria-modal="true"
          aria-labelledby="artifact-workspace-title"
        >
          <header class="artifact-header">
            <div class="artifact-heading">
              <span class="artifact-heading-icon"><FolderKanban :size="18" aria-hidden="true" /></span>
              <div>
                <h2 id="artifact-workspace-title">产物工作区</h2>
                <p>文档、论文报告与沙箱记录</p>
              </div>
            </div>
            <div class="artifact-header-actions">
              <button type="button" title="刷新产物" aria-label="刷新产物" :disabled="store.loading" @click="store.load()">
                <RefreshCw :size="17" :class="{ spinning: store.loading }" aria-hidden="true" />
              </button>
              <button type="button" title="关闭" aria-label="关闭产物工作区" @click="close">
                <X :size="18" aria-hidden="true" />
              </button>
            </div>
          </header>

          <div class="artifact-toolbar">
            <div class="artifact-segments" role="tablist" aria-label="产物类型">
              <button
                v-for="tab in tabs"
                :key="tab.id"
                type="button"
                role="tab"
                :aria-selected="activeTab === tab.id"
                :class="{ active: activeTab === tab.id }"
                @click="activeTab = tab.id"
              >
                {{ tab.label }}
                <span>{{ tab.count }}</span>
              </button>
            </div>
            <label class="artifact-search">
              <Search :size="15" aria-hidden="true" />
              <input v-model="query" type="search" placeholder="搜索产物" aria-label="搜索产物" />
            </label>
          </div>

          <main class="artifact-content">
            <BackgroundTasks v-if="activeTab === 'tasks'" />
            <div v-else-if="store.loading && !store.items.length" class="artifact-state">
              <LoaderCircle class="spinning" :size="22" aria-hidden="true" />
              <span>正在整理产物…</span>
            </div>
            <div v-else-if="store.error" class="artifact-state error" role="alert">
              <CircleAlert :size="22" aria-hidden="true" />
              <span>{{ store.error }}</span>
              <button type="button" @click="store.load()">重试</button>
            </div>
            <div v-else-if="!filteredItems.length" class="artifact-state">
              <Archive :size="24" aria-hidden="true" />
              <strong>{{ query ? '没有匹配的产物' : '暂时没有这类产物' }}</strong>
              <span>生成报告、保存文档或运行沙箱任务后会出现在这里。</span>
            </div>
            <div v-else class="artifact-list">
              <article v-for="item in filteredItems" :key="item.id" class="artifact-row">
                <span class="artifact-kind-icon" :class="kindClass(item.kind)">
                  <component :is="kindIcon(item.kind)" :size="18" aria-hidden="true" />
                </span>
                <div class="artifact-row-body">
                  <div class="artifact-row-title" :title="item.title">{{ item.title }}</div>
                  <div class="artifact-row-subtitle">{{ item.subtitle || kindLabel(item.kind) }}</div>
                  <div class="artifact-row-meta">
                    <span>{{ kindLabel(item.kind) }}</span>
                    <span class="artifact-status" :class="statusClass(item.status)">{{ statusLabel(item.status) }}</span>
                    <span v-if="Number(item.metadata?.repeat_count || 0) > 1">同类执行 {{ item.metadata.repeat_count }} 次</span>
                    <span v-if="item.updated_at">{{ formatTime(item.updated_at) }}</span>
                  </div>
                  <pre v-if="item.kind === 'sandbox_run' && item.preview" class="artifact-preview">{{ item.preview }}</pre>
                </div>
                <div class="artifact-row-actions">
                  <button
                    v-if="item.action && item.action !== 'none'"
                    class="artifact-open"
                    type="button"
                    :title="actionLabel(item)"
                    :aria-label="`${actionLabel(item)}：${item.title}`"
                    @click="handleItem(item)"
                  >
                    <Download v-if="item.action === 'download'" :size="16" aria-hidden="true" />
                    <ExternalLink v-else :size="16" aria-hidden="true" />
                    <span>{{ actionLabel(item) }}</span>
                  </button>
                  <button
                    v-if="item.workspace_file_id"
                    class="vue-doc-icon-button danger"
                    type="button"
                    :disabled="isDeleting(item)"
                    :title="isDeleting(item) ? '正在删除产物' : '删除产物'"
                    :aria-label="isDeleting(item) ? `正在删除：${item.title}` : `删除：${item.title}`"
                    @click="removeWorkspaceItem(item)"
                  >
                    <LoaderCircle v-if="isDeleting(item)" :size="15" class="spinning" aria-hidden="true" />
                    <Trash2 v-else :size="15" aria-hidden="true" />
                  </button>
                </div>
              </article>
            </div>
          </main>

          <footer class="artifact-footer">
            <span>共 {{ store.total }} 项</span>
            <span v-if="store.loadedAt">更新于 {{ formatClock(store.loadedAt) }}</span>
          </footer>
        </aside>
      </div>
    </Teleport>
  </div>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  Archive,
  CircleAlert,
  Download,
  ExternalLink,
  FileText,
  FolderKanban,
  LoaderCircle,
  RefreshCw,
  Search,
  TerminalSquare,
  Trash2,
  X,
} from '@lucide/vue'
import { useArtifactStore } from '../stores/artifacts'
import { useBackgroundTaskStore } from '../stores/backgroundTasks'
import BackgroundTasks from './BackgroundTasks.vue'

const store = useArtifactStore()
const taskStore = useBackgroundTaskStore()
const open = ref(false)
const activeTab = ref('all')
const query = ref('')
const deletingIds = ref([])

const category = kind => {
  if (kind === 'document') return 'documents'
  if (kind === 'sandbox_run') return 'runs'
  if (kind === 'paper_task') return 'tasks'
  return 'reports'
}

const countFor = id => id === 'all'
  ? store.total
  : store.items.filter(item => category(item.kind) === id).length

const tabs = computed(() => [
  { id: 'all', label: '全部', count: countFor('all') },
  { id: 'reports', label: '报告', count: countFor('reports') },
  { id: 'documents', label: '文档', count: countFor('documents') },
  { id: 'runs', label: '执行', count: countFor('runs') },
  { id: 'tasks', label: '任务', count: taskStore.tasks.length },
])

const filteredItems = computed(() => {
  const needle = query.value.trim().toLowerCase()
  return store.items.filter(item => {
    if (activeTab.value !== 'all' && category(item.kind) !== activeTab.value) return false
    if (!needle) return true
    return [item.title, item.subtitle, item.source, item.status]
      .some(value => String(value || '').toLowerCase().includes(needle))
  })
})

const cappedTotal = computed(() => store.total > 99 ? '99+' : store.total)

function kindIcon(kind) {
  if (kind === 'sandbox_run') return TerminalSquare
  return FileText
}

function kindClass(kind) {
  if (kind === 'sandbox_run') return 'run'
  if (kind === 'document') return 'document'
  if (kind === 'paper_task') return 'task'
  return 'report'
}

function kindLabel(kind) {
  return {
    document: '技术文档',
    paper_report: 'Word 日报',
    paper_pdf: '论文 PDF',
    paper_task: '论文任务',
    sandbox_run: '沙箱记录',
    workspace_report: '研究报告',
    workspace_artifact: '任务产物',
  }[kind] || '产物'
}

function statusLabel(status) {
  const value = String(status || '').toLowerCase()
  if (['completed', 'indexed', 'active', 'available'].includes(value)) return '可用'
  if (['queued', 'running', 'cancel_requested'].includes(value)) return '进行中'
  if (['failed', 'cancelled', 'interrupted'].includes(value)) return '需处理'
  return value || '已保存'
}

function statusClass(status) {
  const value = String(status || '').toLowerCase()
  if (['failed', 'cancelled', 'interrupted'].includes(value)) return 'warning'
  if (['queued', 'running', 'cancel_requested'].includes(value)) return 'running'
  return 'ready'
}

function actionLabel(item) {
  if (item.action === 'download') return '下载'
  if (item.action === 'replay_task') return '查看'
  return '打开'
}

function formatTime(value) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return ''
  return new Intl.DateTimeFormat('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }).format(date)
}

function formatClock(value) {
  const date = new Date(value)
  return new Intl.DateTimeFormat('zh-CN', { hour: '2-digit', minute: '2-digit', second: '2-digit' }).format(date)
}

function close() {
  open.value = false
}

async function handleItem(item) {
  try {
    const result = await store.openItem(item)
    if (result === 'opened') close()
  } catch (error) {
    store.error = error.message || '产物操作失败'
  }
}

async function removeWorkspaceItem(item) {
  const id = String(item.workspace_file_id || item.id || '')
  if (!id || deletingIds.value.includes(id)) return
  deletingIds.value.push(id)
  try {
    await store.deleteWorkspaceItem(item)
    taskStore.load()
  } catch (error) {
    store.error = error.message || '产物删除失败'
  } finally {
    deletingIds.value = deletingIds.value.filter(value => value !== id)
  }
}

function isDeleting(item) {
  return deletingIds.value.includes(String(item.workspace_file_id || item.id || ''))
}

function handleEscape(event) {
  if (event.key === 'Escape' && open.value) close()
}

function refreshArtifacts() {
  store.load()
}

function handleUserChanged() {
  store.items = []
  store.total = 0
  store.load()
}

watch(open, value => {
  document.body.classList.toggle('artifact-drawer-open', value)
  if (value) {
    store.load()
    taskStore.load()
  }
})

onMounted(() => {
  store.load()
  taskStore.load()
  window.addEventListener('keydown', handleEscape)
  window.addEventListener('agi:artifacts-changed', refreshArtifacts)
  window.addEventListener('agi:background-tasks-changed', taskStore.load)
  window.addEventListener('agi:user-changed', handleUserChanged)
})

onBeforeUnmount(() => {
  document.body.classList.remove('artifact-drawer-open')
  window.removeEventListener('keydown', handleEscape)
  window.removeEventListener('agi:artifacts-changed', refreshArtifacts)
  window.removeEventListener('agi:background-tasks-changed', taskStore.load)
  window.removeEventListener('agi:user-changed', handleUserChanged)
})
</script>
