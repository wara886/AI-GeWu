import { defineStore } from 'pinia'
import { bridge, downloadFile, fetchJson, hasAuthToken, request } from '../api'

export const useArtifactStore = defineStore('artifacts', {
  state: () => ({
    items: [],
    counts: {},
    total: 0,
    loading: false,
    error: '',
    loadedAt: 0,
  }),
  actions: {
    async load() {
      if (this.loading) return
      if (!hasAuthToken()) {
        this.items = []
        this.counts = {}
        this.total = 0
        this.error = ''
        return
      }
      this.loading = true
      this.error = ''
      try {
        const data = await fetchJson('/api/artifacts?limit=160')
        this.items = Array.isArray(data.items) ? data.items : []
        this.counts = data.counts || {}
        this.total = Number(data.total || this.items.length)
        this.loadedAt = Date.now()
      } catch (error) {
        this.error = error.message || '产物加载失败'
      } finally {
        this.loading = false
      }
    },
    async openItem(item) {
      if (item.action === 'open_document' && item.document_id) {
        bridge().openDocument?.(item.document_id)
        return 'opened'
      }
      if (item.action === 'replay_task' && item.task_id) {
        bridge().replayTask?.(item.task_id)
        return 'opened'
      }
      if (item.action === 'download' && item.download_path) {
        await downloadFile(item.download_path, item.title || 'artifact')
        return 'downloaded'
      }
      return 'none'
    },
    async deleteWorkspaceItem(item) {
      if (!item.workspace_file_id) return false
      await request(`/api/workspace/files/${encodeURIComponent(item.workspace_file_id)}`, { method: 'DELETE' })
      await this.load()
      return true
    },
  },
})
