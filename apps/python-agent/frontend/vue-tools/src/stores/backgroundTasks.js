import { defineStore } from 'pinia'
import { fetchJson, hasAuthToken, postJson } from '../api'

const ACTIVE = new Set(['queued', 'running', 'cancel_requested'])

export const useBackgroundTaskStore = defineStore('backgroundTasks', {
  state: () => ({
    tasks: [], loading: false, error: '', timer: null, eventsByTask: {},
  }),
  getters: {
    activeCount: state => state.tasks.filter(task => ACTIVE.has(String(task.status || ''))).length,
  },
  actions: {
    async load() {
      if (this.loading) return
      if (!hasAuthToken()) {
        this.tasks = []
        this.eventsByTask = {}
        this.error = ''
        return
      }
      this.loading = true
      this.error = ''
      try {
        const data = await fetchJson('/api/background/tasks?limit=100')
        this.tasks = Array.isArray(data.tasks) ? data.tasks : []
        await Promise.all(this.tasks.filter(task => ACTIVE.has(task.status)).map(task => this.loadEvents(task.task_id)))
      } catch (error) {
        this.error = error.message || '后台任务加载失败'
      } finally {
        this.loading = false
      }
    },
    async loadEvents(taskId) {
      const current = this.eventsByTask[taskId] || { lastSeq: 0, items: [] }
      const data = await fetchJson(`/api/background/tasks/${encodeURIComponent(taskId)}/events?after_seq=${current.lastSeq}`)
      const incoming = Array.isArray(data.events) ? data.events : []
      this.eventsByTask[taskId] = {
        lastSeq: Number(data.last_seq || current.lastSeq),
        items: [...current.items, ...incoming].slice(-100),
      }
    },
    latestEvent(taskId) {
      const items = this.eventsByTask[taskId]?.items || []
      return items[items.length - 1]?.payload || {}
    },
    async cancel(taskId) {
      await postJson(`/api/background/tasks/${encodeURIComponent(taskId)}/cancel`, {})
      await this.load()
    },
    async retry(taskId) {
      await postJson(`/api/background/tasks/${encodeURIComponent(taskId)}/retry`, {})
      await this.load()
    },
    startPolling() {
      if (this.timer) return
      this.load()
      if (hasAuthToken()) this.timer = window.setInterval(() => this.load(), 1200)
    },
    stopPolling() {
      if (this.timer) window.clearInterval(this.timer)
      this.timer = null
    },
  },
})
