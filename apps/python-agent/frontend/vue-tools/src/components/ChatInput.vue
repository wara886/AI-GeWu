<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { ArrowUp, Paperclip, Square, X } from '@lucide/vue'
import { attachmentError as validateAttachment, DOCUMENT_ACCEPT, imageFromClipboard } from '../attachments'
import { bridge } from '../api'
import { useChatStore } from '../stores/chat'
import { QUICK_PROMPTS } from '../shortcutActions'

const DRAFT_KEY = 'agi_chat_draft'
const store = useChatStore()
const input = ref(null)
const fileInput = ref(null)
const draft = ref(localStorage.getItem(DRAFT_KEY) || '')
const composing = ref(false)
const attachments = ref([])
const attachmentError = ref('')
const attachmentScope = ref('session')
const previewAttachment = ref(null)
const previewOpen = ref(false)
const activeShortcutLabel = ref('')

const hasAttachments = computed(() => attachments.value.length > 0)
function attachmentKind(item) {
  if (String(item?.file?.type || '').startsWith('audio/')) return '音频'
  if (String(item?.file?.type || '').startsWith('video/')) return '视频'
  if (String(item?.file?.type || '').startsWith('image/')) return '图片'
  return '文档'
}
const attachmentAccept = `image/jpeg,image/png,image/gif,image/webp,image/bmp,audio/mpeg,audio/wav,video/mp4,video/quicktime,video/webm,video/x-m4v,${DOCUMENT_ACCEPT}`

const prompts = QUICK_PROMPTS

const modeLabel = computed(() => {
  if (activeShortcutLabel.value) return `快捷 · ${activeShortcutLabel.value}`
  if (store.selectedTools.length) return `工具 · ${store.selectedTools.length}`
  if (store.useRag && store.useWeb) return '知识库 + 联网'
  if (store.useRag) return '知识库'
  if (store.useWeb) return '联网增强'
  return '直接对话'
})

watch(draft, value => {
  if (value) localStorage.setItem(DRAFT_KEY, value)
  else localStorage.removeItem(DRAFT_KEY)
  window.AGIChatDraft = value
  nextTick(resize)
})

watch(previewOpen, value => document.body.classList.toggle('attachment-preview-open', value))

function resize() {
  if (!input.value) return
  input.value.style.height = 'auto'
  input.value.style.height = `${Math.min(input.value.scrollHeight, 140)}px`
}

async function submit(value = draft.value, options = {}) {
  const message = String(value || '').trim()
  if ((!message && !hasAttachments.value) || store.running) return
  const selected = attachments.value.map(item => item.file)
  attachmentError.value = ''
  draft.value = ''
  if (input.value) {
    input.value.value = ''
    input.value.style.height = 'auto'
  }
  if (selected.length) {
    const completed = bridge().submitAttachments
      ? await bridge().submitAttachments(selected, message, attachmentScope.value)
      : await bridge().submitAttachment?.(selected[0], message, attachmentScope.value)
    if (completed !== false) {
      clearAttachments()
    } else {
      draft.value = message
    }
    return
  }
  await bridge().submitMessage?.(message, options)
}

async function submitQuickPrompt(prompt) {
  activeShortcutLabel.value = prompt.routeLabel || prompt.label
  try {
    await submit(prompt.message, prompt.options)
  } finally {
    activeShortcutLabel.value = ''
  }
}

function clearDraft() {
  draft.value = ''
  if (input.value) {
    input.value.value = ''
    input.value.style.height = 'auto'
  }
}

function selectAttachment(event) {
  const files = Array.from(event?.target?.files || [])
  if (event?.target) event.target.value = ''
  setAttachments(files)
}

function setAttachments(files) {
  let added = false
  for (const file of Array.from(files || [])) added = setAttachment(file) || added
  return added
}

function setAttachment(file) {
  if (!file) return false
  if (attachments.value.length >= 5) {
    attachmentError.value = '每次最多选择 5 个附件'
    return false
  }
  const error = validateAttachment(file)
  if (error) {
    attachmentError.value = error
    return false
  }
  const duplicate = attachments.value.some(item => (
    item.file.name === file.name && item.file.size === file.size && item.file.lastModified === file.lastModified
  ))
  if (duplicate) {
    attachmentError.value = `${file.name} 已在附件列表中`
    return false
  }
  attachments.value.push({
    file,
    key: `${file.name}:${file.size}:${file.lastModified}:${attachments.value.length}`,
    previewUrl: String(file.type || '').startsWith('image/') ? URL.createObjectURL(file) : '',
  })
  attachmentError.value = ''
  return true
}

function revokeAttachmentPreview(item) {
  if (item?.previewUrl) URL.revokeObjectURL(item.previewUrl)
}

function clearAttachment(index) {
  const [item] = attachments.value.splice(index, 1)
  if (previewAttachment.value?.key === item?.key) closePreview()
  revokeAttachmentPreview(item)
}

function clearAttachments() {
  for (const item of attachments.value) revokeAttachmentPreview(item)
  attachments.value = []
  closePreview()
}

function openPreview(item) {
  if (!item?.previewUrl) return
  previewAttachment.value = item
  previewOpen.value = true
}

function closePreview() {
  previewOpen.value = false
  previewAttachment.value = null
}

function handlePaste(event) {
  const file = imageFromClipboard(event?.clipboardData?.items)
  if (!file) return
  event.preventDefault()
  setAttachment(file)
}

function handleKey(event) {
  if (event.key !== 'Enter' || event.shiftKey || composing.value || event.isComposing) return
  event.preventDefault()
  submit()
}

function handlePrimaryAction() {
  if (store.running) bridge().stopMessage?.()
  else submit()
}

function syncLoading(event) {
  store.setRunning(Boolean(event?.detail?.loading ?? bridge().getLoading?.()))
}

function handleGlobalKey(event) {
  if (event.key === 'Escape' && previewOpen.value) closePreview()
}

onMounted(() => {
  store.setMode(bridge().getChatMode?.())
  store.setRunning(Boolean(bridge().getLoading?.()))
  window.addEventListener('agi:loading-changed', syncLoading)
  window.addEventListener('agi:clear-draft', clearDraft)
  window.addEventListener('keydown', handleGlobalKey)
  window.AGIChatDraft = draft.value
  nextTick(resize)
})

onBeforeUnmount(() => {
  window.removeEventListener('agi:loading-changed', syncLoading)
  window.removeEventListener('agi:clear-draft', clearDraft)
  window.removeEventListener('keydown', handleGlobalKey)
  document.body.classList.remove('attachment-preview-open')
  clearAttachments()
})
</script>

<template>
  <div class="input-area vue-chat-input">
    <div v-if="hasAttachments" class="attachment-list" aria-label="待分析附件">
      <div v-for="(item, index) in attachments" :key="item.key" class="attachment-chip">
        <button v-if="item.previewUrl" class="attachment-mini-thumbnail" type="button" :aria-label="`查看图片 ${item.file.name}`" @click="openPreview(item)">
          <img :src="item.previewUrl" :alt="item.file.name">
        </button>
        <span :title="item.file.name">{{ index + 1 }}. {{ attachmentKind(item) }} · {{ item.file.name }}</span>
        <button type="button" :aria-label="`移除 ${item.file.name}`" title="移除附件" @click="clearAttachment(index)"><X :size="14" /></button>
      </div>
    </div>
    <label v-if="hasAttachments" class="attachment-scope">
      <span>使用范围</span>
      <select v-model="attachmentScope" aria-label="附件使用范围">
        <option value="current_turn">仅本轮</option>
        <option value="session">当前会话</option>
      </select>
      <small>加入个人知识库请使用左侧“上传学习资料”</small>
    </label>
    <div v-if="attachmentError" class="attachment-error" role="alert" aria-live="polite">{{ attachmentError }}</div>
    <div class="input-row vue-input-row">
      <input
        ref="fileInput"
        class="attachment-file-input"
        type="file"
        :accept="attachmentAccept"
        multiple
        @change="selectAttachment"
      />
      <button
        class="attachment-button"
        type="button"
        :disabled="store.running"
        aria-label="添加图片、音频、视频或文档"
        title="添加图片、音频、短视频、文本、代码、PDF 或 Office 文档，也可直接粘贴图片"
        @click="fileInput?.click()"
      ><Paperclip :size="20" :stroke-width="2" aria-hidden="true" /></button>
      <textarea
        ref="input"
        v-model="draft"
        class="input-box"
        placeholder="输入消息…"
        rows="1"
        @keydown="handleKey"
        @paste="handlePaste"
        @compositionstart="composing = true"
        @compositionend="composing = false"
      ></textarea>
      <button
        class="send-btn vue-send-button"
        :class="{ stop: store.running }"
        type="button"
        :disabled="!store.running && !draft.trim() && !hasAttachments"
        :aria-label="store.running ? '停止生成' : '发送消息'"
        :title="store.running ? '停止生成' : '发送'"
        @click="handlePrimaryAction"
      >
        <Square v-if="store.running" :size="15" fill="currentColor" aria-hidden="true" />
        <ArrowUp v-else :size="22" :stroke-width="2.4" aria-hidden="true" />
      </button>
    </div>
    <div class="vue-input-footer">
      <div class="input-hint">
        <button v-for="prompt in prompts" :key="prompt.label" class="hint-chip" type="button" :disabled="store.running" @click="submitQuickPrompt(prompt)">{{ prompt.label }}</button>
      </div>
      <span class="vue-input-mode" :class="{ active: activeShortcutLabel || store.useRag || store.useWeb || store.selectedTools.length }">{{ modeLabel }}</span>
    </div>
  </div>

  <Teleport to="body">
    <div v-if="previewOpen && previewAttachment" class="attachment-lightbox" @click.self="closePreview">
      <section class="attachment-lightbox-dialog" role="dialog" aria-modal="true" aria-labelledby="attachment-preview-title">
        <header class="attachment-lightbox-header">
          <div>
            <div id="attachment-preview-title" class="attachment-lightbox-title">图片预览</div>
            <div class="attachment-lightbox-name" :title="previewAttachment.file.name">{{ previewAttachment.file.name }}</div>
          </div>
          <button type="button" aria-label="关闭图片预览" title="关闭" @click="closePreview">
            <X :size="20" aria-hidden="true" />
          </button>
        </header>
        <div class="attachment-lightbox-stage">
          <img :src="previewAttachment.previewUrl" :alt="previewAttachment.file.name">
        </div>
      </section>
    </div>
  </Teleport>
</template>
