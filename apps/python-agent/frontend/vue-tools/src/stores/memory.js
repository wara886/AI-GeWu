import { defineStore } from 'pinia'
import { fetchJson, postJson } from '../api'

export const useMemoryStore = defineStore('memory', {
  state: () => ({
    active: [],
    removed: [],
    preferences: {},
    loading: false,
    error: '',
  }),
  actions: {
    async load() {
      if (this.loading) return
      this.loading = true
      this.error = ''
      try {
        const [active, removed] = await Promise.all([
          fetchJson('/api/memory?limit=100'),
          fetchJson('/api/memory/quarantined?limit=100'),
        ])
        this.active = Array.isArray(active.items) ? active.items : []
        this.removed = Array.isArray(removed.items) ? removed.items : []
        this.preferences = active.preferences || {}
      } catch (error) {
        this.error = error.message || '记忆加载失败'
      } finally {
        this.loading = false
      }
    },
    async remove(id) {
      await postJson('/api/memory/quarantine', { id, reason: 'user_removed' })
      await this.load()
    },
    async restore(id) {
      await postJson('/api/memory/unquarantine', { id })
      await this.load()
    },
  },
})
