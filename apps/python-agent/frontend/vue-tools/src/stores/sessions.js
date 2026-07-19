import { defineStore } from 'pinia'
import { bridge, currentUserId } from '../api'

const STORAGE_PREFIX = 'ai_sessions:'
const MAX_SESSIONS = 5

function storageKey() {
  return `${STORAGE_PREFIX}${currentUserId()}`
}

function readSessions() {
  try {
    const value = JSON.parse(localStorage.getItem(storageKey()) || '[]')
    return Array.isArray(value) ? value : []
  } catch {
    return []
  }
}

export const useSessionStore = defineStore('sessions', {
  state: () => ({ sessions: readSessions(), currentId: null }),
  getters: {
    current: state => state.sessions.find(item => item.id === state.currentId) || null,
  },
  actions: {
    persist() {
      localStorage.setItem(storageKey(), JSON.stringify(this.sessions))
      window.dispatchEvent(new CustomEvent('agi:sessions-changed'))
    },
    create() {
      const id = `${Date.now()}`
      this.sessions.unshift({ id, title: '新对话', messages: [], ts: Date.now() })
      this.sessions = this.sessions.slice(0, MAX_SESSIONS)
      this.currentId = id
      this.persist()
      return id
    },
    select(id) {
      if (this.sessions.some(item => item.id === id)) this.currentId = id
    },
    append(role, html) {
      const session = this.current
      if (!session) return
      session.messages.push({ role, html })
      if (!session.customTitle && session.messages.length === 1 && role === 'user') {
        session.title = String(html || '').replace(/<[^>]+>/g, '').slice(0, 20) || '新对话'
      }
      session.ts = Date.now()
      this.persist()
    },
    rename(id, title) {
      const session = this.sessions.find(item => item.id === id)
      const value = String(title || '').trim().slice(0, 36)
      if (!session || !value) return false
      session.title = value
      session.customTitle = true
      session.ts = Date.now()
      this.persist()
      return true
    },
    remove(id) {
      this.sessions = this.sessions.filter(item => item.id !== id)
      if (this.currentId === id) this.currentId = this.sessions[0]?.id || null
      this.persist()
    },
    syncFromLegacy() {
      const legacy = bridge().getSessions?.()
      this.sessions = Array.isArray(legacy?.sessions) ? legacy.sessions : readSessions()
      this.currentId = legacy?.currentId || null
    },
  },
})
