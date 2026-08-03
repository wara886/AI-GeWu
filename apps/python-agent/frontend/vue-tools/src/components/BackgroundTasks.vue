<script setup>
import { computed, onBeforeUnmount, onMounted } from 'vue'
import { Ban, FileDown, LoaderCircle, RotateCw, SearchCheck, TerminalSquare } from '@lucide/vue'
import { downloadFile } from '../api'
import { useBackgroundTaskStore } from '../stores/backgroundTasks'

const store = useBackgroundTaskStore()
const active = computed(() => store.tasks.filter(task => ['queued', 'running', 'cancel_requested'].includes(task.status)))
const recent = computed(() => store.tasks.filter(task => !active.value.includes(task)).slice(0, 12))

const label = kind => ({
  document_ingest: '文档入库', research_report: '研究报告', paper_reproduction: '论文复现评估',
  sandbox_exec: '沙箱执行', paper_daily: '论文日报',
}[kind] || kind || '后台任务')

const icon = kind => kind === 'sandbox_exec' ? TerminalSquare : SearchCheck
const message = task => store.latestEvent(task.task_id).message || task.error || ({
  queued: '等待 Worker', running: '正在执行', completed: '已完成', failed: '执行失败',
  cancelled: '已取消', interrupted: '等待恢复',
}[task.status] || task.status)
const statusLabel = status => ({
  queued: '排队中', running: '执行中', cancel_requested: '取消中', completed: '已完成',
  failed: '失败', cancelled: '已取消', interrupted: '待恢复',
}[status] || status || '未知')
const progress = task => Number(store.latestEvent(task.task_id).progress ?? (task.status === 'completed' ? 100 : 0))

async function download(task) {
  const fileId = task.result?.artifact_id
  if (fileId) await downloadFile(`/api/workspace/files/${encodeURIComponent(fileId)}/download`, task.result?.artifact_name || 'artifact')
}

onMounted(() => store.startPolling())
onBeforeUnmount(() => store.stopPolling())
</script>

<template>
  <section class="background-task-panel" aria-label="后台任务">
    <div v-if="store.loading && !store.tasks.length" class="artifact-state compact">
      <LoaderCircle :size="18" class="spinning" aria-hidden="true" />正在恢复任务状态
    </div>
    <div v-else-if="store.error" class="artifact-state compact error">
      <span>{{ store.error }}</span><button type="button" @click="store.load()"><RotateCw :size="14" />重试</button>
    </div>
    <div v-else-if="!store.tasks.length" class="artifact-state compact">
      <SearchCheck :size="22" aria-hidden="true" /><strong>暂无后台任务</strong>
      <span>大文档、研究报告、论文复现评估和长耗时沙箱任务会显示在这里。</span>
    </div>
    <div v-else class="background-task-list">
      <article v-for="task in [...active, ...recent]" :key="task.task_id" class="background-task-row">
        <span class="artifact-kind-icon" :class="task.kind === 'sandbox_exec' ? 'run' : 'task'">
          <component :is="icon(task.kind)" :size="18" aria-hidden="true" />
        </span>
        <div class="background-task-body">
          <div class="background-task-title"><strong>{{ label(task.kind) }}</strong><span>{{ statusLabel(task.status) }}</span></div>
          <div class="background-task-message">{{ message(task) }}</div>
          <div v-if="active.includes(task)" class="background-task-progress"><i :style="{ width: `${progress(task)}%` }" /></div>
        </div>
        <button v-if="active.includes(task)" class="vue-doc-icon-button danger" type="button" title="取消任务" aria-label="取消任务" @click="store.cancel(task.task_id)"><Ban :size="15" /></button>
        <button v-else-if="task.result?.artifact_id" class="vue-doc-icon-button" type="button" title="下载产物" aria-label="下载产物" @click="download(task)"><FileDown :size="15" /></button>
        <button v-else-if="['failed', 'cancelled', 'interrupted'].includes(task.status)" class="vue-doc-icon-button" type="button" title="重试任务" aria-label="重试任务" @click="store.retry(task.task_id)"><RotateCw :size="15" /></button>
      </article>
    </div>
  </section>
</template>
