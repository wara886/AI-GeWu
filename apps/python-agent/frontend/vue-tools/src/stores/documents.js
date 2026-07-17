import { defineStore } from 'pinia'
import { fetchJson, request } from '../api'

export const useDocumentStore = defineStore('documents', {
  state: () => ({ uploaded: [], library: [], loading: false, error: '' }),
  actions: {
    async load() {
      if (this.loading) return
      this.loading = true
      this.error = ''
      try {
        const [uploaded, library] = await Promise.all([
          fetchJson('/api/uploaded-documents'),
          fetchJson('/api/documents?limit=100'),
        ])
        this.uploaded = Array.isArray(uploaded) ? uploaded : (uploaded.documents || [])
        const documents = Array.isArray(library) ? library : (library.documents || [])
        this.library = documents.filter(item => !/^(REST Smoke|UX Smoke Report)$/i.test(String(item.title || '').trim()))
      } catch (error) {
        this.error = error.message || '文档加载失败'
      } finally {
        this.loading = false
      }
    },
    async upload(file) {
      const form = new FormData()
      form.append('file', file)
      await request('/api/upload', { method: 'POST', body: form })
      await this.load()
      window.dispatchEvent(new CustomEvent('agi:artifacts-changed'))
    },
    async remove(documentId) {
      await request(`/api/documents/${encodeURIComponent(documentId)}`, { method: 'DELETE' })
      await this.load()
      window.dispatchEvent(new CustomEvent('agi:artifacts-changed'))
    },
    async ingest(documentId, versionId = '') {
      const data = await fetchJson(`/api/documents/${encodeURIComponent(documentId)}/ingest`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ version_id: versionId }),
      })
      await this.load()
      return data
    },
  },
})
