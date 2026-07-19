import { defineStore } from 'pinia'
import { currentUserId, fetchJson, postJson } from '../api'

const TOKEN_KEY = 'agi_auth_token'
const USER_KEY = 'agi_user_id'
const USERNAME_KEY = 'agi_auth_username'

export const useAuthStore = defineStore('auth', {
  state: () => ({
    userId: currentUserId(),
    token: localStorage.getItem(TOKEN_KEY) || '',
    username: localStorage.getItem(USERNAME_KEY) || '',
    loading: false,
    error: '',
  }),
  getters: {
    authenticated: state => Boolean(state.token),
  },
  actions: {
    syncFromLegacy(event) {
      this.userId = String(event?.detail?.userId || currentUserId())
      this.token = localStorage.getItem(TOKEN_KEY) || ''
      this.username = localStorage.getItem(USERNAME_KEY) || ''
    },
    persist(data) {
      this.token = String(data.token || '')
      this.username = String(data.username || '')
      this.userId = String(data.user_id || this.username || 'default_user')
      localStorage.setItem(TOKEN_KEY, this.token)
      localStorage.setItem(USERNAME_KEY, this.username)
      localStorage.setItem(USER_KEY, this.userId)
      window.dispatchEvent(new CustomEvent('agi:user-changed', { detail: { userId: this.userId } }))
    },
    async authenticate(mode, username, password) {
      this.loading = true
      this.error = ''
      try {
        const data = await postJson(`/api/auth/${mode}`, { username, password }, { user: false })
        this.persist(data)
        return data
      } catch (error) {
        this.error = error.message || '认证失败'
        throw error
      } finally {
        this.loading = false
      }
    },
    async verify() {
      if (!this.token) return false
      try {
        const data = await fetchJson('/api/auth/me', { user: false })
        this.persist({ ...data, token: this.token })
        return true
      } catch {
        this.logout()
        return false
      }
    },
    logout() {
      this.token = ''
      this.username = ''
      this.userId = 'default_user'
      localStorage.removeItem(TOKEN_KEY)
      localStorage.removeItem(USERNAME_KEY)
      localStorage.setItem(USER_KEY, this.userId)
      window.dispatchEvent(new CustomEvent('agi:user-changed', { detail: { userId: this.userId } }))
    },
  },
})
