import { createApp, defineCustomElement } from 'vue'
import { Contrast, Sparkles } from '@lucide/vue'
import { createPinia } from 'pinia'
import ArtifactWorkspace from './components/ArtifactWorkspace.vue'
import ChatInput from './components/ChatInput.vue'
import MessageBubbleElement from './components/MessageBubble.ce.vue'
import MemoryCenter from './components/MemoryCenter.vue'
import SidebarDocuments from './components/SidebarDocuments.vue'
import SidebarSessions from './components/SidebarSessions.vue'
import SidebarSnapshots from './components/SidebarSnapshots.vue'
import SkillHub from './components/SkillHub.vue'
import SourcePanelElement from './components/SourcePanel.ce.vue'
import ThinkPanelElement from './components/ThinkPanel.ce.vue'
import ToolCenter from './components/ToolCenter.vue'
import ToolIconElement from './components/ToolIcon.ce.vue'
import { bridge } from './api'
import { useAuthStore } from './stores/auth'
import { useChatStore } from './stores/chat'
import { useDocumentStore } from './stores/documents'
import { useSessionStore } from './stores/sessions'
import { useSnapshotStore } from './stores/snapshots'
import { useSkillStore } from './stores/skills'
import './styles.css'

function mountIcon(id, component, props) {
  const target = document.getElementById(id)
  if (target && !target.dataset.vueIconMounted) {
    target.dataset.vueIconMounted = 'true'
    createApp(component, { ...props, 'aria-hidden': 'true' }).mount(target)
  }
}

if (!customElements.get('agi-think-panel')) {
  customElements.define('agi-think-panel', defineCustomElement(ThinkPanelElement, { shadowRoot: false }))
}
if (!customElements.get('agi-source-panel')) {
  customElements.define('agi-source-panel', defineCustomElement(SourcePanelElement, { shadowRoot: false }))
}
if (!customElements.get('agi-message-bubble')) {
  customElements.define('agi-message-bubble', defineCustomElement(MessageBubbleElement, { shadowRoot: false }))
}
if (!customElements.get('agi-tool-icon')) {
  customElements.define('agi-tool-icon', defineCustomElement(ToolIconElement, { shadowRoot: false }))
}

const mountPoint = document.getElementById('artifact-workspace-root')
if (mountPoint) {
  const pinia = createPinia()
  const app = createApp(ArtifactWorkspace)
  app.use(pinia)

  const authStore = useAuthStore(pinia)
  const chatStore = useChatStore(pinia)
  const sessionStore = useSessionStore(pinia)
  const snapshotStore = useSnapshotStore(pinia)
  const documentStore = useDocumentStore(pinia)
  const skillStore = useSkillStore(pinia)

  window.addEventListener('agi:user-changed', event => {
    authStore.syncFromLegacy(event)
    sessionStore.syncFromLegacy()
  })
  window.addEventListener('agi:sessions-changed', () => sessionStore.syncFromLegacy())
  window.addEventListener('agi:artifacts-changed', () => snapshotStore.load())
  window.addEventListener('agi:user-changed', () => snapshotStore.load())
  window.addEventListener('agi:user-changed', () => documentStore.load())
  window.addEventListener('agi:user-changed', () => skillStore.load())
  window.addEventListener('agi:chat-mode-changed', event => chatStore.setMode(event.detail || bridge().getChatMode?.()))
  chatStore.setMode(bridge().getChatMode?.())

  app.mount(mountPoint)
  const documentMountPoint = document.getElementById('sidebar-documents-root')
  if (documentMountPoint) {
    createApp(SidebarDocuments).use(pinia).mount(documentMountPoint)
    document.body.classList.add('vue-sidebar-documents-ready')
  }
  const memoryMountPoint = document.getElementById('memory-center-root')
  if (memoryMountPoint) {
    createApp(MemoryCenter).use(pinia).mount(memoryMountPoint)
  }
  const sidebarMountPoint = document.getElementById('sidebar-sessions-root')
  if (sidebarMountPoint) {
    createApp(SidebarSessions).use(pinia).mount(sidebarMountPoint)
    document.body.classList.add('vue-sidebar-sessions-ready')
  }
  const snapshotMountPoint = document.getElementById('sidebar-snapshots-root')
  if (snapshotMountPoint) {
    createApp(SidebarSnapshots).use(pinia).mount(snapshotMountPoint)
    document.body.classList.add('vue-sidebar-snapshots-ready')
  }
  const chatInputMountPoint = document.getElementById('chat-input-root')
  if (chatInputMountPoint) {
    createApp(ChatInput).use(pinia).mount(chatInputMountPoint)
    document.body.classList.add('vue-chat-input-ready')
  }
  const skillHubMountPoint = document.getElementById('skill-hub-root')
  if (skillHubMountPoint) {
    createApp(SkillHub).use(pinia).mount(skillHubMountPoint)
    document.body.classList.add('vue-skill-hub-ready')
  }
  const toolCenterMountPoint = document.getElementById('tool-center-root')
  if (toolCenterMountPoint) {
    createApp(ToolCenter).use(pinia).mount(toolCenterMountPoint)
    document.body.classList.add('vue-tool-center-ready')
  }
  mountIcon('logoIconRoot', Sparkles, { size: 18, strokeWidth: 1.9 })
  mountIcon('welcomeIconRoot', Sparkles, { size: 30, strokeWidth: 1.7 })
  mountIcon('themeIconRoot', Contrast, { size: 14, strokeWidth: 1.9 })
  window.addEventListener('agi:welcome-reset', () => {
    mountIcon('welcomeIconRoot', Sparkles, { size: 30, strokeWidth: 1.7 })
  })
  window.dispatchEvent(new CustomEvent('agi:vue-ready'))
}
