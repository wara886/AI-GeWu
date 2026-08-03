<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  BookOpen,
  Check,
  Clock3,
  CloudSun,
  Database,
  FileText,
  List,
  LoaderCircle,
  Plus,
  RefreshCw,
  Search,
  Server,
  TerminalSquare,
  Trash2,
  Wrench,
  X,
} from '@lucide/vue'
import { bridge, fetchJson, hasAuthToken, postJson } from '../api'
import { useChatStore } from '../stores/chat'
import {
  filterTools,
  isToolUsable,
  normalizeMCPParams,
  toolDisplayDescription,
  toolUnavailableReason,
  validateMCPEndpoint,
} from '../toolCenter'

const store = useChatStore()
const open = ref(false)
const loading = ref(false)
const error = ref('')
const tools = ref([])
const query = ref('')
const category = ref('all')
const selected = ref([])
const searchInput = ref(null)
const mcpOpen = ref(false)
const mcpBusy = ref('')
const mcpStatus = ref({ message: '', type: '' })
const authenticated = ref(hasAuthToken())
const mcpForm = ref({ name: '', description: '', endpoint: '', allowPrivate: false, params: [] })

const visibleTools = computed(() => filterTools(tools.value, { query: query.value, category: category.value }))
const usableTools = computed(() => tools.value.filter(isToolUsable))
const mcpCount = computed(() => tools.value.filter(tool => tool.is_mcp).length)
const selectedCount = computed(() => selected.value.length)
const categories = computed(() => [
  { id: 'all', label: '全部', count: tools.value.length },
  { id: 'builtin', label: '内置', count: tools.value.length - mcpCount.value },
  { id: 'mcp', label: 'MCP', count: mcpCount.value },
])

function iconFor(tool) {
  if (tool?.is_mcp) return Server
  return {
    get_time: Clock3,
    get_weather: CloudSun,
    search_web: Search,
    rag_search: Database,
    exec_command: TerminalSquare,
    write_document: FileText,
    list_documents: List,
    read_document: BookOpen,
    ingest_document: Database,
  }[tool?.name] || Wrench
}

function syncSelection() {
  selected.value = Array.from(store.selectedTools || [])
}

async function loadTools() {
  if (loading.value) return
  loading.value = true
  error.value = ''
  try {
    const payload = await fetchJson('/api/tools', { user: false })
    tools.value = Array.isArray(payload) ? payload : (payload.tools || [])
    const usableNames = new Set(usableTools.value.map(tool => String(tool.name || '')))
    selected.value = selected.value.filter(name => usableNames.has(name))
  } catch (loadError) {
    error.value = loadError.message || '工具列表加载失败'
  } finally {
    loading.value = false
  }
}

async function openCenter() {
  authenticated.value = hasAuthToken()
  syncSelection()
  open.value = true
  await loadTools()
  await nextTick()
  searchInput.value?.focus()
}

function closeCenter() {
  open.value = false
  mcpOpen.value = false
  mcpStatus.value = { message: '', type: '' }
}

function applySelection() {
  const next = bridge().setSelectedTools?.(selected.value) || selected.value
  store.setMode(bridge().getChatMode?.() || { selectedTools: next })
  closeCenter()
}

function clearSelection() {
  selected.value = []
}

function toggleTool(tool) {
  if (!isToolUsable(tool)) return
  const name = String(tool.name || '')
  selected.value = selected.value.includes(name)
    ? selected.value.filter(item => item !== name)
    : [...selected.value, name]
}

function openMCPForm() {
  mcpOpen.value = !mcpOpen.value
  mcpStatus.value = authenticated.value
    ? { message: '', type: '' }
    : { message: '登录后可测试并注册 MCP 工具', type: 'warning' }
}

function addParam() {
  if (mcpForm.value.params.length >= 12) return
  mcpForm.value.params.push({ name: '', description: '', required: false })
}

function removeParam(index) {
  mcpForm.value.params.splice(index, 1)
}

function mcpPayload() {
  const name = mcpForm.value.name.trim()
  if (!name) throw new Error('请输入工具名称')
  return {
    name,
    description: mcpForm.value.description.trim(),
    endpoint: validateMCPEndpoint(mcpForm.value.endpoint, mcpForm.value.allowPrivate),
    params: normalizeMCPParams(mcpForm.value.params),
  }
}

async function testMCP() {
  if (!authenticated.value || mcpBusy.value) return
  let endpoint
  try {
    endpoint = validateMCPEndpoint(mcpForm.value.endpoint, mcpForm.value.allowPrivate)
  } catch (validationError) {
    mcpStatus.value = { message: validationError.message, type: 'error' }
    return
  }
  mcpBusy.value = 'test'
  mcpStatus.value = { message: '正在测试连接…', type: '' }
  try {
    const result = await postJson('/api/tools/mcp/test', { endpoint })
    if (result.success === false) throw new Error(result.message || '连接失败')
    mcpStatus.value = { message: `连接成功 · ${Number(result.duration_ms || 0)}ms`, type: 'success' }
  } catch (testError) {
    mcpStatus.value = { message: `连接失败：${testError.message}`, type: 'error' }
  } finally {
    mcpBusy.value = ''
  }
}

async function registerMCP() {
  if (!authenticated.value || mcpBusy.value) return
  let payload
  try {
    payload = mcpPayload()
  } catch (validationError) {
    mcpStatus.value = { message: validationError.message, type: 'error' }
    return
  }
  mcpBusy.value = 'register'
  mcpStatus.value = { message: '正在校验并注册…', type: '' }
  try {
    await postJson('/api/tools/mcp', payload)
    mcpStatus.value = { message: '注册成功，工具已加入列表', type: 'success' }
    mcpForm.value = { name: '', description: '', endpoint: '', allowPrivate: false, params: [] }
    category.value = 'mcp'
    await loadTools()
  } catch (registerError) {
    mcpStatus.value = { message: `注册失败：${registerError.message}`, type: 'error' }
  } finally {
    mcpBusy.value = ''
  }
}

function handleKey(event) {
  if (event.key === 'Escape' && open.value) closeCenter()
}

function syncAuthentication() {
  authenticated.value = hasAuthToken()
}

watch(open, value => document.body.classList.toggle('tool-center-open', value))

onMounted(() => {
  syncSelection()
  window.addEventListener('keydown', handleKey)
  window.addEventListener('agi:user-changed', syncAuthentication)
})

onBeforeUnmount(() => {
  document.body.classList.remove('tool-center-open')
  window.removeEventListener('keydown', handleKey)
  window.removeEventListener('agi:user-changed', syncAuthentication)
})
</script>

<template>
  <div id="toolsBtnWrap" class="tool-center-host">
    <button
      id="toolsBtn"
      class="tool-center-trigger"
      :class="{ active: selectedCount, expanded: open }"
      type="button"
      :aria-label="selectedCount ? `工具，已选择 ${selectedCount} 个` : '工具，未选择'"
      :aria-expanded="open"
      aria-controls="tool-center-drawer"
      :title="selectedCount ? `已选择 ${selectedCount} 个工具` : '打开工具中心'"
      @click="openCenter"
    >
      <Wrench :size="15" :stroke-width="1.9" aria-hidden="true" />
      <span class="tool-center-trigger-label">工具</span>
      <span v-if="selectedCount" class="tool-center-count">{{ selectedCount }}</span>
    </button>
  </div>

  <Teleport to="body">
    <div v-if="open" class="tool-center-backdrop" @click.self="closeCenter">
      <aside id="tool-center-drawer" class="tool-center-drawer" role="dialog" aria-modal="true" aria-labelledby="tool-center-title">
        <header class="tool-center-header">
          <div class="tool-center-heading">
            <span class="tool-center-heading-icon"><Wrench :size="19" aria-hidden="true" /></span>
            <div>
              <h2 id="tool-center-title">工具中心</h2>
              <p>{{ usableTools.length }} 个可用 · {{ mcpCount }} 个 MCP</p>
            </div>
          </div>
          <div class="tool-center-header-actions">
            <button type="button" :class="{ active: mcpOpen }" :aria-expanded="mcpOpen" title="接入 MCP 工具" aria-label="接入 MCP 工具" @click="openMCPForm"><Plus :size="18" aria-hidden="true" /></button>
            <button type="button" :disabled="loading" title="刷新工具" aria-label="刷新工具" @click="loadTools"><RefreshCw :size="18" :class="{ spinning: loading }" aria-hidden="true" /></button>
            <button type="button" title="关闭" aria-label="关闭工具中心" @click="closeCenter"><X :size="20" aria-hidden="true" /></button>
          </div>
        </header>

        <form v-if="mcpOpen" class="tool-center-mcp-form" @submit.prevent="registerMCP">
          <div class="tool-center-mcp-head">
            <div>
              <strong>接入 MCP 工具</strong>
              <span>HTTP(S) 端点</span>
            </div>
            <button type="button" class="tool-center-text-action" @click="mcpOpen = false">收起</button>
          </div>
          <div class="tool-center-form-grid">
            <label>
              <span>工具名称</span>
              <input v-model="mcpForm.name" autocomplete="off" placeholder="例如 github_search" />
            </label>
            <label>
              <span>功能说明</span>
              <input v-model="mcpForm.description" autocomplete="off" placeholder="说明工具适合完成什么任务" />
            </label>
            <label class="tool-center-wide-field">
              <span>HTTP 端点</span>
              <input v-model="mcpForm.endpoint" type="url" inputmode="url" autocomplete="url" placeholder="https://example.com/tool" @input="mcpStatus = { message: '', type: '' }" />
            </label>
          </div>

          <div v-if="mcpForm.params.length" class="tool-center-param-list" aria-label="工具参数">
            <div v-for="(param, index) in mcpForm.params" :key="index" class="tool-center-param-row">
              <input v-model="param.name" :aria-label="`参数 ${index + 1} 名称`" placeholder="参数名" />
              <input v-model="param.description" :aria-label="`参数 ${index + 1} 说明`" placeholder="参数说明" />
              <label class="tool-center-required"><input v-model="param.required" type="checkbox" />必填</label>
              <button type="button" :aria-label="`删除参数 ${index + 1}`" title="删除参数" @click="removeParam(index)"><Trash2 :size="16" aria-hidden="true" /></button>
            </div>
          </div>

          <div class="tool-center-mcp-options">
            <button type="button" class="tool-center-add-param" :disabled="mcpForm.params.length >= 12" @click="addParam"><Plus :size="15" aria-hidden="true" />添加参数</button>
            <label class="tool-center-private-optin"><input v-model="mcpForm.allowPrivate" type="checkbox" />服务端已允许私网端点</label>
          </div>
          <div class="tool-center-mcp-note">本机、内网和保留地址默认禁用。</div>
          <div class="tool-center-mcp-footer">
            <div class="tool-center-mcp-status" :class="mcpStatus.type" role="status" aria-live="polite">{{ mcpStatus.message }}</div>
            <button type="button" class="tool-center-secondary" :disabled="!authenticated || Boolean(mcpBusy)" @click="testMCP">
              <LoaderCircle v-if="mcpBusy === 'test'" :size="15" class="spinning" aria-hidden="true" />
              <span>{{ authenticated ? '测试连接' : '登录后测试' }}</span>
            </button>
            <button type="submit" class="tool-center-primary" :disabled="!authenticated || Boolean(mcpBusy)">
              <LoaderCircle v-if="mcpBusy === 'register'" :size="15" class="spinning" aria-hidden="true" />
              <span>{{ authenticated ? '注册工具' : '登录后注册' }}</span>
            </button>
          </div>
        </form>

        <div class="tool-center-toolbar">
          <label class="tool-center-search">
            <Search :size="17" aria-hidden="true" />
            <input ref="searchInput" v-model="query" type="search" placeholder="搜索工具名称或能力" aria-label="搜索工具" />
          </label>
          <div class="tool-center-tabs" role="tablist" aria-label="工具分类">
            <button v-for="item in categories" :key="item.id" type="button" role="tab" :aria-selected="category === item.id" :class="{ active: category === item.id }" @click="category = item.id">{{ item.label }} <span>{{ item.count }}</span></button>
          </div>
        </div>

        <main class="tool-center-content">
          <div v-if="loading && !tools.length" class="tool-center-state"><LoaderCircle :size="20" class="spinning" aria-hidden="true" /><span>正在读取工具</span></div>
          <div v-else-if="error" class="tool-center-state error" role="alert"><span>{{ error }}</span><button type="button" @click="loadTools">重试</button></div>
          <div v-else-if="!visibleTools.length" class="tool-center-state"><Search :size="21" aria-hidden="true" /><span>{{ query ? '没有匹配的工具' : '这一分类暂时没有工具' }}</span></div>
          <div v-else class="tool-center-list" role="group" aria-label="可用工具">
            <button
              v-for="tool in visibleTools"
              :key="tool.name"
              class="tool-center-row"
              :class="{ selected: selected.includes(tool.name), disabled: !isToolUsable(tool) }"
              type="button"
              :disabled="!isToolUsable(tool)"
              :aria-pressed="selected.includes(tool.name)"
              @click="toggleTool(tool)"
            >
              <span class="tool-center-row-icon"><component :is="iconFor(tool)" :size="19" aria-hidden="true" /></span>
              <span class="tool-center-row-body">
                <span class="tool-center-row-title">
                  <strong>{{ tool.name }}</strong>
                  <span v-if="tool.is_mcp" class="tool-center-badge mcp">MCP</span>
                  <span v-if="tool.side_effecting" class="tool-center-badge warning">有副作用</span>
                  <span v-if="!isToolUsable(tool)" class="tool-center-badge unavailable">不可用</span>
                </span>
                <span class="tool-center-row-desc">{{ toolDisplayDescription(tool) }}</span>
                <span v-if="!isToolUsable(tool)" class="tool-center-row-reason">{{ toolUnavailableReason(tool) }}</span>
              </span>
              <span class="tool-center-check"><Check v-if="selected.includes(tool.name)" :size="17" aria-hidden="true" /></span>
            </button>
          </div>
        </main>

        <footer class="tool-center-footer">
          <span>已选 {{ selectedCount }} 个工具</span>
          <div>
            <button type="button" class="tool-center-text-action" :disabled="!selectedCount" @click="clearSelection">清空</button>
            <button type="button" class="tool-center-secondary" @click="closeCenter">取消</button>
            <button type="button" class="tool-center-primary" @click="applySelection">应用到对话</button>
          </div>
        </footer>
      </aside>
    </div>
  </Teleport>
</template>
