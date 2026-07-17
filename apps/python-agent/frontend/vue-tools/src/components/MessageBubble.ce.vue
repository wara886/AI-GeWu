<script setup>
import { computed, ref } from 'vue'
import { Check, Copy } from '@lucide/vue'

const props = defineProps({
  roleKind: { type: String, default: 'ai' },
  payload: { type: String, default: '' },
  transient: { type: Boolean, default: false },
})

const content = ref(null)
const copied = ref(false)
const role = computed(() => props.roleKind === 'user' ? 'user' : 'ai')
const name = computed(() => role.value === 'user' ? '你' : 'AI')
const initial = computed(() => role.value === 'user' ? 'U' : '✦')
const html = computed(() => {
  try {
    return decodeURIComponent(props.payload || '')
  } catch {
    return ''
  }
})

async function copyMessage() {
  const text = content.value?.innerText?.trim() || ''
  if (!text) return
  let success = false
  try {
    await navigator.clipboard.writeText(text)
    success = true
  } catch {
    const textarea = document.createElement('textarea')
    textarea.value = text
    textarea.setAttribute('readonly', '')
    textarea.style.position = 'fixed'
    textarea.style.opacity = '0'
    document.body.appendChild(textarea)
    textarea.select()
    success = document.execCommand('copy')
    textarea.remove()
  }
  copied.value = success
  if (success) window.setTimeout(() => { copied.value = false }, 1200)
}
</script>

<template>
  <div class="msg-row vue-message-row" :class="role">
    <div class="avatar" :class="role">{{ initial }}</div>
    <div class="msg-body">
      <div class="vue-message-meta">
        <div class="msg-name">{{ name }}</div>
        <button v-if="!transient" class="vue-message-copy" type="button" :aria-label="copied ? '已复制消息' : '复制消息'" :title="copied ? '已复制' : '复制消息'" @click="copyMessage">
          <Check v-if="copied" :size="13" aria-hidden="true" />
          <Copy v-else :size="13" aria-hidden="true" />
        </button>
      </div>
      <div ref="content" class="bubble" :class="role" v-html="html"></div>
    </div>
  </div>
</template>
