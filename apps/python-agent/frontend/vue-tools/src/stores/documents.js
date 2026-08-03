import { defineStore } from 'pinia'
import { bridge, currentUserId, fetchJson, hasAuthToken, request } from '../api'

function selectionKey() {
  return `agi_selected_rag_documents:${currentUserId()}`
}

function readSelection() {
  try {
    const value = JSON.parse(localStorage.getItem(selectionKey()) || '[]')
    return Array.isArray(value) ? value.map(String).filter(Boolean) : []
  } catch {
    return []
  }
}

export const useDocumentStore = defineStore('documents', {
  state: () => ({
    uploaded: [], library: [], loading: false, uploading: false,
    removingIds: [], ingestingIds: [], error: '', notice: '',
    selectedIds: readSelection(),
  }),
  actions: {
    async load() {
      if (this.loading) return
      this.loading = true
      this.error = ''
      try {
        let uploaded = { documents: [] }
        if (hasAuthToken()) {
          try {
            uploaded = await fetchJson('/api/uploaded-documents')
          } catch (error) {
            // Auth verification and sidebar stores initialize concurrently.
            // A stale token must not leave a permanent 401 alert after the
            // auth store has already returned the user to anonymous mode.
            if (![401, 403].includes(Number(error?.status || 0))) throw error
          }
        }
        const library = hasAuthToken()
          ? await fetchJson('/api/documents?limit=100')
          : { documents: [] }
        this.uploaded = Array.isArray(uploaded) ? uploaded : (uploaded.documents || [])
        const documents = Array.isArray(library) ? library : (library.documents || [])
        this.library = documents.filter(item => !/^(REST Smoke|UX Smoke Report)$/i.test(String(item.title || '').trim()))
        const available = new Set(
          [...this.uploaded, ...this.library]
            .map(item => String(item.id || item.doc_id || item.doc_hash || ''))
            .filter(Boolean)
        )
        this.selectedIds = readSelection().filter(id => available.has(id))
        this.syncSelection()
      } catch (error) {
        this.error = error.message || '文档加载失败'
      } finally {
        this.loading = false
      }
    },
    syncSelection() {
      localStorage.setItem(selectionKey(), JSON.stringify(this.selectedIds))
      bridge().setSelectedDocumentIds?.(this.selectedIds)
    },
    toggleSelection(documentId) {
      const id = String(documentId || '')
      if (!id) return
      this.selectedIds = this.selectedIds.includes(id)
        ? this.selectedIds.filter(item => item !== id)
        : [...this.selectedIds, id]
      this.syncSelection()
    },
    async upload(file) {
      this.uploading = true
      this.error = ''
      this.notice = `正在上传 ${file.name}`
      const form = new FormData()
      form.append('file', file)
      try {
        const data = await fetchJson('/api/upload', { method: 'POST', body: form })
        if (data.success === false) throw new Error(data.message || '上传失败')
        if (data.accepted && data.task_id) {
          this.notice = `${file.name} 正在后台入库，可在产物工作区查看进度`
          window.dispatchEvent(new CustomEvent('agi:background-tasks-changed', { detail: data }))
          return data
        }
        await this.load()
        this.notice = `${file.name} 已加入知识库`
        window.dispatchEvent(new CustomEvent('agi:artifacts-changed'))
        return data
      } finally {
        this.uploading = false
      }
    },
    async remove(documentId) {
      if (this.removingIds.includes(documentId)) return
      const previous = this.uploaded.slice()
      this.removingIds.push(documentId)
      this.uploaded = this.uploaded.filter(item => String(item.doc_id || item.doc_hash || '') !== String(documentId))
      this.selectedIds = this.selectedIds.filter(id => id !== String(documentId))
      this.syncSelection()
      this.error = ''
      try {
        const response = await request(`/api/documents/${encodeURIComponent(documentId)}`, { method: 'DELETE' })
        const data = await response.json().catch(() => ({}))
        if (data.status === 'pending_retry' || data.success === false) {
          throw new Error(data.error || data.message || '文档删除尚未完成')
        }
        this.notice = '文档已删除'
        window.dispatchEvent(new CustomEvent('agi:artifacts-changed'))
      } catch (error) {
        this.uploaded = previous
        this.error = error.message || '文档删除失败'
        throw error
      } finally {
        this.removingIds = this.removingIds.filter(id => id !== documentId)
      }
    },
    async ingest(documentId, versionId = '') {
      if (this.ingestingIds.includes(documentId)) return null
      this.ingestingIds.push(documentId)
      this.error = ''
      try {
        const data = await fetchJson(`/api/documents/${encodeURIComponent(documentId)}/ingest`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ version_id: versionId }),
        })
        await this.load()
        this.notice = `检索索引已更新，共 ${Number(data.chunk_count || 0)} 个切片`
        window.dispatchEvent(new CustomEvent('agi:artifacts-changed'))
        return data
      } catch (error) {
        this.error = error.message || '检索索引更新失败'
        throw error
      } finally {
        this.ingestingIds = this.ingestingIds.filter(id => id !== documentId)
      }
    },
  },
})
