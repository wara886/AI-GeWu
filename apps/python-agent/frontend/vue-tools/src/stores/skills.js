import { defineStore } from 'pinia'
import { fetchJson, hasAuthToken, postJson } from '../api'

export const useSkillStore = defineStore('skills', {
  state: () => ({ installed: [], marketplace: null, loading: false, error: '' }),
  actions: {
    async load() {
      if (this.loading) return
      this.loading = true
      this.error = ''
      try {
        const [installed, marketplace] = await Promise.all([
          hasAuthToken() ? fetchJson('/api/skills/installed') : Promise.resolve({ skills: [] }),
          fetchJson('/api/skills/marketplace'),
        ])
        this.installed = Array.isArray(installed.skills) ? installed.skills : []
        this.marketplace = marketplace || null
      } catch (error) {
        this.error = error.message || 'Skill 加载失败'
      } finally {
        this.loading = false
      }
    },
    async mutate(action, payload) {
      const result = await postJson(`/api/skills/${action}`, payload)
      await this.load()
      return result
    },
    install(skillId) {
      return this.mutate('install', { skill_id: skillId })
    },
    uninstall(skillId) {
      return this.mutate('uninstall', { skill_id: skillId })
    },
    toggle(skillId, enabled) {
      return this.mutate('toggle', { skill_id: skillId, enabled: Boolean(enabled) })
    },
  },
})
