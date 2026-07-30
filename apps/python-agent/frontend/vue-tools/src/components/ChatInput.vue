<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { ArrowUp, Paperclip, Square, X } from '@lucide/vue'
import { attachmentError as validateAttachment, DOCUMENT_ACCEPT, imageFromClipboard } from '../attachments'
import { bridge } from '../api'
import { useChatStore } from '../stores/chat'

const DRAFT_KEY = 'agi_chat_draft'
const store = useChatStore()
const input = ref(null)
const fileInput = ref(null)
const draft = ref(localStorage.getItem(DRAFT_KEY) || '')
const composing = ref(false)
const attachment = ref(null)
const attachmentError = ref('')
const attachmentScope = ref('session')
const attachmentPreviewUrl = ref('')
const previewOpen = ref(false)

const attachmentIsImage = computed(() => String(attachment.value?.type || '').startsWith('image/'))
const attachmentKind = computed(() => {
  if (String(attachment.value?.type || '').startsWith('audio/')) return '音频'
  if (attachmentIsImage.value) return '图片'
  return '文档'
})
const attachmentAccept = `image/jpeg,image/png,image/gif,image/webp,image/bmp,audio/mpeg,audio/wav,${DOCUMENT_ACCEPT}`

const prompts = [
  ['你是谁', '你是谁？'],
  ['现在几点', '现在几点？'],
  ['杭州天气', '杭州天气怎么样？'],
  ['记住偏好', '我喜欢周杰伦的音乐'],
  ['音乐推荐', '给我推荐一首歌'],
]

const modeLabel = computed(() => {
  if (store.selectedTools.length) return `工具 · ${store.selectedTools.length}`
  if (store.useRag && store.useWeb) return '知识库 + 联网'
  if (store.useRag) return '知识库'
  if (store.useWeb) return '联网增强'
  return '直接对话'
})

watch(draft, value => {
  if (value) localStorage.setItem(DRAFT_KEY, value)
  else localStorage.removeItem(DRAFT_KEY)
  nextTick(resize)
})

watch(previewOpen, value => document.body.classList.toggle('attachment-preview-open', value))

function resize() {
  if (!input.value) return
  input.value.style.height = 'auto'
  input.value.style.height = `${Math.min(input.value.scrollHeight, 140)}px`
}

async function submit(value = draft.value) {
  const message = String(value || '').trim()
  if ((!message && !attachment.value) || store.running) return
  const selected = attachment.value
  draft.value = ''
  clearAttachment()
  attachmentError.value = ''
  if (selected) {
    await bridge().submitAttachment?.(selected, message, attachmentScope.value)
    return
  }
  await bridge().submitMessage?.(message)
}

function selectAttachment(event) {
  const file = event?.target?.files?.[0]
  if (event?.target) event.target.value = ''
  setAttachment(file)
}

function setAttachment(file) {
  if (!file) return false
  const error = validateAttachment(file)
  if (error) {
    attachmentError.value = error
    return false
  }
  revokeAttachmentPreview()
  attachment.value = file
  if (String(file.type || '').startsWith('image/')) {
    attachmentPreviewUrl.value = URL.createObjectURL(file)
  }
  attachmentError.value = ''
  return true
}

function revokeAttachmentPreview() {
  previewOpen.value = false
  if (attachmentPreviewUrl.value) URL.revokeObjectURL(attachmentPreviewUrl.value)
  attachmentPreviewUrl.value = ''
}

function clearAttachment() {
  attachment.value = null
  revokeAttachmentPreview()
}

function openPreview() {
  if (attachmentIsImage.value && attachmentPreviewUrl.value) previewOpen.value = true
}

function closePreview() {
  previewOpen.value = false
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
  window.addEventListener('keydown', handleGlobalKey)
  nextTick(resize)
})

onBeforeUnmount(() => {
  window.removeEventListener('agi:loading-changed', syncLoading)
  window.removeEventListener('keydown', handleGlobalKey)
  document.body.classList.remove('attachment-preview-open')
  revokeAttachmentPreview()
})
</script>

<template>
  <div class="input-area vue-chat-input">
    <div v-if="attachmentIsImage" class="attachment-preview-row">
      <div class="attachment-image-card">
        <button class="attachment-thumbnail" type="button" :aria-label="`查看图片 ${attachment.name}`" :title="`查看 ${attachment.name}`" @click="openPreview">
          <img :src="attachmentPreviewUrl" :alt="attachment.name">
        </button>
        <button class="attachment-image-remove" type="button" aria-label="移除图片" title="移除图片" @click="clearAttachment">
          <X :size="15" :stroke-width="2.2" aria-hidden="true" />
        </button>
      </div>
      <span class="attachment-preview-name" :title="attachment.name">{{ attachment.name }}</span>
    </div>
    <div v-else-if="attachment" class="attachment-chip">
      <span>{{ attachmentKind }} · {{ attachment.name }}</span>
      <button type="button" aria-label="移除附件" title="移除附件" @click="clearAttachment"><X :size="14" /></button>
    </div>
    <label v-if="attachment" class="attachment-scope">
      <span>使用范围</span>
      <select v-model="attachmentScope" aria-label="附件使用范围">
        <option value="current_turn">仅本轮</option>
        <option value="session">当前会话</option>
      </select>
      <small>加入个人知识库请使用左侧“上传学习资料”</small>
    </label>
    <div v-if="attachmentError" class="attachment-error">{{ attachmentError }}</div>
    <div class="input-row vue-input-row">
      <input
        ref="fileInput"
        class="attachment-file-input"
        type="file"
        :accept="attachmentAccept"
        @change="selectAttachment"
      />
      <button
        class="attachment-button"
        type="button"
        :disabled="store.running"
        aria-label="添加图片、音频或文档"
        title="添加图片、音频、文本、代码、PDF 或 Office 文档，也可直接粘贴图片"
        @click="fileInput?.click()"
      ><Paperclip :size="20" :stroke-width="2" aria-hidden="true" /></button>
      <textarea
        ref="input"
        v-model="draft"
        class="input-box"
        placeholder="输入消息，Enter 发送，Shift+Enter 换行…"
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
        :disabled="!store.running && !draft.trim() && !attachment"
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
        <button v-for="prompt in prompts" :key="prompt[0]" class="hint-chip" type="button" :disabled="store.running" @click="submit(prompt[1])">{{ prompt[0] }}</button>
      </div>
      <span class="vue-input-mode" :class="{ active: store.useRag || store.useWeb || store.selectedTools.length }">{{ modeLabel }}</span>
    </div>
  </div>

  <Teleport to="body">
    <div v-if="previewOpen && attachmentIsImage" class="attachment-lightbox" @click.self="closePreview">
      <section class="attachment-lightbox-dialog" role="dialog" aria-modal="true" aria-labelledby="attachment-preview-title">
        <header class="attachment-lightbox-header">
          <div>
            <div id="attachment-preview-title" class="attachment-lightbox-title">图片预览</div>
            <div class="attachment-lightbox-name" :title="attachment.name">{{ attachment.name }}</div>
          </div>
          <button type="button" aria-label="关闭图片预览" title="关闭" @click="closePreview">
            <X :size="20" aria-hidden="true" />
          </button>
        </header>
        <div class="attachment-lightbox-stage">
          <img :src="attachmentPreviewUrl" :alt="attachment.name">
        </div>
      </section>
    </div>
  </Teleport>
</template>
