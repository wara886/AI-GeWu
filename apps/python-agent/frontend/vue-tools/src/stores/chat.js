import { defineStore } from 'pinia'
import { fetchJson, postJson, streamSSE } from '../api'

export const useChatStore = defineStore('chat', {
  state: () => ({
    useRag: false,
    useWeb: false,
    selectedTools: [],
    running: false,
    events: [],
    answer: '',
    final: null,
    error: '',
    controller: null,
  }),
  actions: {
    setRunning(value) {
      this.running = Boolean(value)
    },
    setMode({ useRag = this.useRag, useWeb = this.useWeb, selectedTools = this.selectedTools } = {}) {
      this.useRag = Boolean(useRag)
      this.useWeb = Boolean(useWeb)
      this.selectedTools = Array.from(new Set(selectedTools || []))
    },
    requestBody(query, extra = {}) {
      return {
        query,
        use_rag: this.useRag,
        use_web: this.useWeb,
        selected_tools: this.selectedTools,
        ...extra,
      }
    },
    handleEvent(event, payload) {
      this.events.push({ event, payload, at: Date.now() })
      if (event === 'delta') this.answer += String(payload?.text || '')
      if (event === 'final') {
        this.final = payload
        if (payload?.background_task?.task_id) {
          window.dispatchEvent(new CustomEvent('agi:background-tasks-changed', { detail: payload.background_task }))
        }
      }
      if (event === 'error') throw new Error(payload?.message || '流式生成失败')
    },
    async send(query, extra = {}) {
      this.cancel(false)
      this.running = true
      this.events = []
      this.answer = ''
      this.final = null
      this.error = ''
      this.controller = new AbortController()
      try {
        await streamSSE('/api/chat/stream', this.requestBody(query, extra), {
          signal: this.controller.signal,
          onEvent: (event, payload) => this.handleEvent(event, payload),
        })
        if (!this.final) throw new Error('流式响应缺少最终结果')
        return this.final
      } catch (error) {
        if (error.name !== 'AbortError') this.error = error.message || '生成失败'
        throw error
      } finally {
        this.running = false
        this.controller = null
      }
    },
    async cancel(notifyServer = true) {
      this.controller?.abort()
      this.controller = null
      this.running = false
      if (notifyServer) await postJson('/api/chat/cancel', {}).catch(() => null)
    },
    async sendOnce(query, extra = {}) {
      return postJson('/api/chat', this.requestBody(query, extra))
    },
  },
})
