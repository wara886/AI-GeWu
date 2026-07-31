<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { Blocks, Check, Clock3, Copy, Download, ExternalLink, LoaderCircle, Play, Power, RotateCcw, Search, Trash2, X } from '@lucide/vue'
import { bridge } from '../api'
import { useSkillStore } from '../stores/skills'

const store = useSkillStore()
const open = ref(false)
const activeTab = ref('featured')
const query = ref('')
const busyIds = ref([])
const copiedId = ref('')

const installedIds = computed(() => new Set(store.installed.map(item => String(item.id || ''))))
const tabs = computed(() => [
  { id: 'installed', label: '已安装', count: store.installed.length },
  { id: 'featured', label: '官方精选', count: (store.marketplace?.featured || []).filter(item => !installedIds.value.has(String(item.id || ''))).length },
  { id: 'github', label: 'GitHub', count: (store.marketplace?.github || []).length },
])

const items = computed(() => {
  let values = []
  if (activeTab.value === 'installed') values = store.installed.map(item => ({ ...item, installed: true, local: true }))
  if (activeTab.value === 'featured') values = (store.marketplace?.featured || []).filter(item => !installedIds.value.has(String(item.id || '')))
  if (activeTab.value === 'github') values = store.marketplace?.github || []
  const needle = query.value.trim().toLowerCase()
  if (!needle) return values
  return values.filter(item => [item.name, item.description, ...(item.tags || [])].join(' ').toLowerCase().includes(needle))
})

function isBusy(id) {
  return busyIds.value.includes(String(id || ''))
}

async function mutate(item, action, value = null) {
  const id = String(item.id || '')
  if (!id || isBusy(id)) return
  busyIds.value.push(id)
  store.error = ''
  try {
    if (action === 'install') await store.install(id)
    if (action === 'uninstall') await store.uninstall(id)
    if (action === 'toggle') await store.toggle(id, value)
    if (action === 'install') activeTab.value = 'installed'
  } catch (error) {
    store.error = error.message || 'Skill 操作失败'
  } finally {
    busyIds.value = busyIds.value.filter(value => value !== id)
  }
}

async function openHub() {
  open.value = true
  await store.load()
  if (store.installed.length) activeTab.value = 'installed'
}

function close() {
  open.value = false
}

function handleEscape(event) {
  if (event.key === 'Escape' && open.value) close()
}

function sourceUrl(item) {
  return String(item.source_url || item.url || '')
}

function openSource(item) {
  const url = sourceUrl(item)
  if (url) window.open(url, '_blank', 'noopener')
}

async function copySource(item) {
  const url = sourceUrl(item)
  if (!url) return
  try {
    await navigator.clipboard.writeText(url)
    copiedId.value = item.id
    window.setTimeout(() => { copiedId.value = '' }, 1200)
  } catch {
    copiedId.value = ''
  }
}

function runPaper(mode) {
  close()
  bridge().runPaperSkill?.(mode)
}

function schedulePaper(enabled) {
  close()
  bridge().schedulePaperSkill?.(enabled)
}

function stars(value) {
  const count = Number(value || 0)
  if (count >= 1000) return `${(count / 1000).toFixed(count >= 100000 ? 0 : 1)}k stars`
  return count ? `${count} stars` : ''
}

onMounted(() => window.addEventListener('keydown', handleEscape))
onBeforeUnmount(() => window.removeEventListener('keydown', handleEscape))
</script>

<template>
  <div class="vue-skill-hub-host">
    <button class="skill-hub-btn vue-skill-trigger" type="button"
      :aria-expanded="open"
      aria-controls="vue-skill-hub-dialog"
      aria-label="打开 Skill 广场"
      title="打开 Skill 广场"
      @click="openHub"
    >
      <Blocks :size="15" aria-hidden="true" />
      <span>Skill 广场</span>
      <span v-if="store.installed.length" class="vue-skill-count">{{ store.installed.length }}</span>
    </button>

    <Teleport to="body">
      <div v-if="open" class="skill-hub-backdrop open vue-skill-backdrop" @click.self="close">
        <section id="vue-skill-hub-dialog" class="skill-hub-modal vue-skill-modal" role="dialog" aria-modal="true" aria-labelledby="vue-skill-hub-title">
          <header class="skill-hub-head vue-skill-head">
            <div>
              <div class="skill-hub-kicker">Skill Hub</div>
              <h2 id="vue-skill-hub-title" class="skill-hub-title">Skill 广场</h2>
              <p class="skill-hub-subtitle">安装保存为用户隔离的 SKILL.md；命中当前任务后才加载指令，不执行仓库代码。</p>
            </div>
            <button class="skill-hub-close vue-skill-close" type="button" aria-label="关闭 Skill 广场" @click="close"><X :size="18" aria-hidden="true" /></button>
          </header>

          <div class="vue-skill-toolbar">
            <div class="vue-skill-tabs" role="tablist" aria-label="Skill 类型">
              <button v-for="tab in tabs" :key="tab.id" type="button" role="tab" :aria-selected="activeTab === tab.id" :class="{ active: activeTab === tab.id }" @click="activeTab = tab.id">
                {{ tab.label }} <span>{{ tab.count }}</span>
              </button>
            </div>
            <label class="vue-skill-search">
              <Search :size="15" aria-hidden="true" />
              <input v-model="query" type="search" placeholder="搜索 Skill" aria-label="搜索 Skill">
            </label>
          </div>

          <main class="skill-hub-body vue-skill-body">
            <div v-if="store.loading" class="vue-skill-state"><LoaderCircle :size="22" class="spinning" aria-hidden="true" />正在加载 Skill</div>
            <div v-else-if="store.error" class="vue-skill-state error" role="alert">{{ store.error }}<button type="button" @click="store.load()">重试</button></div>
            <div v-else-if="!items.length" class="vue-skill-state">{{ query ? '没有匹配的 Skill' : '这一页暂时没有 Skill' }}</div>
            <div v-else class="skill-grid vue-skill-grid">
              <article v-for="item in items" :key="item.id" class="skill-card vue-skill-card">
                <div class="skill-card-head">
                  <div>
                    <h3 class="skill-name">{{ item.name || item.id }}</h3>
                    <div class="vue-skill-version">v{{ item.version || '1.0.0' }}<span v-if="stars(item.stars)"> · {{ stars(item.stars) }}</span></div>
                  </div>
                  <span v-if="item.installed" class="vue-skill-status" :class="{ off: item.enabled === false }">{{ item.enabled === false ? '已停用' : '已启用' }}</span>
                </div>
                <p class="skill-desc">{{ item.description || item.desc }}</p>
                <div v-if="item.permissions?.length" class="vue-skill-permissions"><span v-for="permission in item.permissions" :key="permission">{{ permission }}</span></div>
                <div class="skill-tags"><span v-for="tag in item.tags || []" :key="tag" class="skill-tag">{{ tag }}</span></div>
                <div class="vue-skill-triggers" v-if="item.installed && item.triggers?.length">触发：{{ item.triggers.slice(0, 4).join('、') }}</div>
                <footer class="skill-card-foot vue-skill-foot">
                  <span class="skill-meta">{{ item.installed ? '本地已安装 · 命中后按需加载' : (item.installable === false ? '仅提供来源链接' : '安装前校验来源与权限') }}</span>
                  <div class="skill-actions">
                    <button v-if="sourceUrl(item)" class="skill-action-btn vue-icon-action" type="button" :aria-label="copiedId === item.id ? '已复制链接' : `复制 ${item.name} 链接`" :title="copiedId === item.id ? '已复制' : '复制链接'" @click="copySource(item)">
                      <Check v-if="copiedId === item.id" :size="14" aria-hidden="true" /><Copy v-else :size="14" aria-hidden="true" />
                    </button>
                    <button v-if="sourceUrl(item)" class="skill-action-btn vue-icon-action" type="button" :aria-label="`打开 ${item.name} 的 GitHub`" title="打开 GitHub" @click="openSource(item)"><ExternalLink :size="14" aria-hidden="true" /></button>
                    <template v-if="item.installed">
                      <button v-if="item.id === 'paper-daily-digest' && item.enabled !== false" class="skill-action-btn" type="button" @click="runPaper('dry-run')">预演</button>
                      <button v-if="item.id === 'paper-daily-digest' && item.enabled !== false" class="skill-action-btn" type="button" @click="runPaper('retry-latest')"><RotateCcw :size="13" aria-hidden="true" />恢复失败</button>
                      <button v-if="item.id === 'paper-daily-digest' && item.enabled !== false" class="skill-action-btn primary" type="button" @click="runPaper('execute')"><Play :size="13" aria-hidden="true" />运行今日</button>
                      <button v-if="item.id === 'paper-daily-digest' && item.enabled !== false" class="skill-action-btn" type="button" @click="schedulePaper(true)"><Clock3 :size="13" aria-hidden="true" />每日 08:00</button>
                      <button class="skill-action-btn" type="button" :disabled="isBusy(item.id)" @click="mutate(item, 'toggle', item.enabled === false)"><Power :size="13" aria-hidden="true" />{{ item.enabled === false ? '启用' : '停用' }}</button>
                      <button class="skill-action-btn danger" type="button" :disabled="isBusy(item.id)" @click="mutate(item, 'uninstall')"><Trash2 :size="13" aria-hidden="true" />卸载</button>
                    </template>
                    <button v-else-if="item.installable !== false" class="skill-action-btn primary" type="button" :disabled="isBusy(item.id)" @click="mutate(item, 'install')">
                      <LoaderCircle v-if="isBusy(item.id)" :size="13" class="spinning" aria-hidden="true" /><Download v-else :size="13" aria-hidden="true" />安装
                    </button>
                  </div>
                </footer>
              </article>
            </div>
          </main>
        </section>
      </div>
    </Teleport>
  </div>
</template>
