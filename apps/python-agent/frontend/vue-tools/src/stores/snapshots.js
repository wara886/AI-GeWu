import { defineStore } from 'pinia'
import { fetchJson, hasAuthToken } from '../api'

export const useSnapshotStore = defineStore('snapshots', {
  state: () => ({ items: [], loading: false, error: '' }),
  actions: {
    async load() {
      if (this.loading) return
      if (!hasAuthToken()) {
        this.items = []
        this.error = ''
        return
      }
      this.loading = true
      this.error = ''
      try {
        const data = await fetchJson('/api/snapshots?limit=5')
        const items = Array.isArray(data) ? data : (data.snapshots || [])
        this.items = items.filter(item => {
          const state = item.state || {}
          return String(state.user_id || state.user || '') !== 'client_smoke'
            && !String(state.query || '').includes('client-smoke-ok')
        })
      } catch (error) {
        this.items = []
        this.error = error.message || '最近任务不可用'
      } finally {
        this.loading = false
      }
    },
  },
})
