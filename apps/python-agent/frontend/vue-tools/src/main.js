import { createApp } from 'vue'
import { createPinia } from 'pinia'
import ArtifactWorkspace from './components/ArtifactWorkspace.vue'
import './styles.css'

const mountPoint = document.getElementById('artifact-workspace-root')
if (mountPoint) {
  createApp(ArtifactWorkspace).use(createPinia()).mount(mountPoint)
}
