<script setup>
import { computed, ref } from 'vue'
import { Check, Copy, Sparkles, ThumbsDown, ThumbsUp } from '@lucide/vue'
import { postJson } from '../api'
import { decorateLocatorCitations } from '../citationLocators'

const props = defineProps({
  roleKind: { type: String, default: 'ai' },
  payload: { type: String, default: '' },
  transient: { type: Boolean, default: false },
  messageId: { type: String, default: '' },
  sessionId: { type: String, default: 'default' },
  taskId: { type: String, default: '' },
  traceId: { type: String, default: '' },
  artifactId: { type: String, default: '' },
  documentId: { type: String, default: '' },
  modelName: { type: String, default: '' },
  providerName: { type: String, default: '' },
  parserVersion: { type: String, default: '' },
  ragVersion: { type: String, default: '' },
  skillVersion: { type: String, default: '' },
  feedbackSignals: { type: String, default: '{}' },
})

const content = ref(null)
const copied = ref(false)
const feedbackState = ref('')
const feedbackError = ref('')
const feedbackOpen = ref(false)
const reason = ref('answer_incorrect')
const comment = ref('')
const submitting = ref(false)
const role = computed(() => props.roleKind === 'user' ? 'user' : 'ai')
const name = computed(() => role.value === 'user' ? '你' : 'AI')
const html = computed(() => {
  try {
    const decoded = decodeURIComponent(props.payload || '')
    if (role.value !== 'ai' || typeof document === 'undefined') return decoded
    const template = document.createElement('template')
    template.innerHTML = decoded
    decorateLocatorCitations(template.content, document)
    return template.innerHTML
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

const reasons = [
  ['answer_incorrect', '答案错误'], ['attachment_unread', '附件未读取'],
  ['attachment_parse_error', '附件解析错误'], ['missing_citation', '缺少引用'],
  ['retrieval_irrelevant', '检索资料不相关'], ['content_outdated', '内容过时'],
  ['tool_skill_failure', '工具或 Skill 失败'], ['format_issue', '格式或排版问题'],
  ['other', '其他'],
]

async function submitFeedback(rating) {
  if (submitting.value || feedbackState.value) return
  if (rating === 'down' && !feedbackOpen.value) {
    feedbackOpen.value = true
    return
  }
  submitting.value = true
  feedbackError.value = ''
  try {
    let signals = {}
    try {
      const parsed = JSON.parse(props.feedbackSignals || '{}')
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) signals = parsed
    } catch {
      signals = {}
    }
    await postJson('/api/feedback', {
      rating,
      reason: rating === 'down' ? reason.value : '',
      comment: rating === 'down' ? comment.value : '',
      session_id: props.sessionId || 'default',
      message_id: props.messageId || `client_${Date.now()}`,
      task_id: props.taskId,
      trace_id: props.traceId,
      artifact_id: props.artifactId,
      document_id: props.documentId,
      model: props.modelName,
      provider: props.providerName,
      parser_version: props.parserVersion,
      rag_version: props.ragVersion,
      skill_version: props.skillVersion,
      signals,
    })
    feedbackState.value = rating
    feedbackOpen.value = false
  } catch (error) {
    feedbackError.value = error?.message || '反馈提交失败，请重试'
  } finally {
    submitting.value = false
  }
}
</script>

<template>
  <div class="msg-row vue-message-row" :class="role">
    <div class="avatar" :class="role">
      <span v-if="role === 'user'">U</span>
      <Sparkles v-else :size="14" :stroke-width="1.9" aria-hidden="true" />
    </div>
    <div class="msg-body">
      <div class="vue-message-meta">
        <div class="msg-name">{{ name }}</div>
        <button v-if="!transient" class="vue-message-copy" type="button" :aria-label="copied ? '已复制消息' : '复制消息'" :title="copied ? '已复制' : '复制消息'" @click="copyMessage">
          <Check v-if="copied" :size="13" aria-hidden="true" />
          <Copy v-else :size="13" aria-hidden="true" />
        </button>
      </div>
      <div ref="content" class="bubble" :class="role" v-html="html"></div>
      <div v-if="role === 'ai' && !transient" class="message-feedback" aria-label="回答反馈">
        <button type="button" :class="{ active: feedbackState === 'up' }" :disabled="submitting || Boolean(feedbackState)" aria-label="有帮助" title="有帮助" @click="submitFeedback('up')">
          <ThumbsUp :size="14" aria-hidden="true" />
        </button>
        <button type="button" :class="{ active: feedbackState === 'down' }" :disabled="submitting || Boolean(feedbackState)" aria-label="有问题" title="有问题" @click="submitFeedback('down')">
          <ThumbsDown :size="14" aria-hidden="true" />
        </button>
        <span v-if="feedbackState" class="feedback-success">反馈已提交</span>
        <span v-else-if="feedbackError" class="feedback-error" role="alert">{{ feedbackError }}</span>
      </div>
      <div v-if="feedbackOpen && !feedbackState" class="feedback-panel">
        <label>问题类型
          <select v-model="reason">
            <option v-for="item in reasons" :key="item[0]" :value="item[0]">{{ item[1] }}</option>
          </select>
        </label>
        <input v-model="comment" maxlength="1000" placeholder="可选：补充具体问题" aria-label="补充反馈" />
        <div class="feedback-panel-actions">
          <button type="button" @click="feedbackOpen = false">取消</button>
          <button type="button" class="primary" :disabled="submitting" @click="submitFeedback('down')">{{ submitting ? '提交中' : '提交' }}</button>
        </div>
      </div>
    </div>
  </div>
</template>
