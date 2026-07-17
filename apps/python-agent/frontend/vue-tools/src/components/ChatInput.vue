<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { ArrowUp, Square } from '@lucide/vue'
import { bridge } from '../api'
import { useChatStore } from '../stores/chat'

const DRAFT_KEY = 'agi_chat_draft'
const store = useChatStore()
const input = ref(null)
const draft = ref(localStorage.getItem(DRAFT_KEY) || '')
const composing = ref(false)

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

function resize() {
  if (!input.value) return
  input.value.style.height = 'auto'
  input.value.style.height = `${Math.min(input.value.scrollHeight, 140)}px`
}

async function submit(value = draft.value) {
  const message = String(value || '').trim()
  if (!message || store.running) return
  draft.value = ''
  await bridge().submitMessage?.(message)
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

onMounted(() => {
  store.setMode(bridge().getChatMode?.())
  store.setRunning(Boolean(bridge().getLoading?.()))
  window.addEventListener('agi:loading-changed', syncLoading)
  nextTick(resize)
})

onBeforeUnmount(() => window.removeEventListener('agi:loading-changed', syncLoading))
</script>

<template>
  <div class="input-area vue-chat-input">
    <div class="input-row vue-input-row">
      <textarea
        ref="input"
        v-model="draft"
        class="input-box"
        placeholder="输入消息，Enter 发送，Shift+Enter 换行…"
        rows="1"
        @keydown="handleKey"
        @compositionstart="composing = true"
        @compositionend="composing = false"
      ></textarea>
      <button
        class="send-btn vue-send-button"
        :class="{ stop: store.running }"
        type="button"
        :disabled="!store.running && !draft.trim()"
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
</template>
