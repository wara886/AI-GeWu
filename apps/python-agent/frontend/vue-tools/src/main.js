import { createApp } from 'vue'
import { createPinia } from 'pinia'
import ArtifactWorkspace from './components/ArtifactWorkspace.vue'
import SidebarSessions from './components/SidebarSessions.vue'
import { bridge } from './api'
import { useAuthStore } from './stores/auth'
import { useChatStore } from './stores/chat'
import { useDocumentStore } from './stores/documents'
import { useSessionStore } from './stores/sessions'
import { useSkillStore } from './stores/skills'
import './styles.css'

const mountPoint = document.getElementById('artifact-workspace-root')
if (mountPoint) {
  const pinia = createPinia()
  const app = createApp(ArtifactWorkspace)
  app.use(pinia)

  const authStore = useAuthStore(pinia)
  const chatStore = useChatStore(pinia)
  const sessionStore = useSessionStore(pinia)
  useDocumentStore(pinia)
  useSkillStore(pinia)

  window.addEventListener('agi:user-changed', event => authStore.syncFromLegacy(event))
  window.addEventListener('agi:sessions-changed', () => sessionStore.syncFromLegacy())
  window.addEventListener('agi:chat-mode-changed', event => chatStore.setMode(event.detail || bridge().getChatMode?.()))
  chatStore.setMode(bridge().getChatMode?.())

  app.mount(mountPoint)
  const sidebarMountPoint = document.getElementById('sidebar-sessions-root')
  if (sidebarMountPoint) {
    createApp(SidebarSessions).use(pinia).mount(sidebarMountPoint)
    document.body.classList.add('vue-sidebar-sessions-ready')
  }
  window.dispatchEvent(new CustomEvent('agi:vue-ready'))
}
