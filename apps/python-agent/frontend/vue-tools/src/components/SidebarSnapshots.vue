<script setup>
import { onMounted, ref } from 'vue'
import { ChevronDown, LoaderCircle, RotateCcw } from '@lucide/vue'
import { bridge } from '../api'
import { useSnapshotStore } from '../stores/snapshots'

const store = useSnapshotStore()
const open = ref(false)

function title(item) {
  const query = String(item?.state?.query || '').trim()
  const original = query.match(/原始请求:\s*([^\n]+)/)
  if (original?.[1]) return original[1].trim()
  if (!query || /继续执行历史任务|原任务ID|task_[a-f0-9]/i.test(query)) return '历史任务'
  return query
}

function status(item) {
  const value = String(item?.state?.status || 'saved').toLowerCase()
  if (value.includes('waiting_for_user') || value.includes('waiting')) return '等待输入'
  if (value.includes('complete') || value === 'done') return '已完成'
  if (value.includes('run') || value.includes('progress')) return '执行中'
  if (value.includes('fail') || value.includes('error')) return '失败'
  if (value.includes('cancel')) return '已停止'
  return '可继续'
}

function phase(item) {
  const value = String(item?.state?.phase || item?.state?.mode || '').toLowerCase()
  if (value.includes('web')) return '联网任务'
  if (value.includes('rag')) return '知识库任务'
  if (value.includes('tool')) return '工具任务'
  if (value.includes('subagent')) return '多智能体任务'
  if (value.includes('chat')) return '对话任务'
  return ''
}

function replay(item) {
  const taskId = item.task_id || item?.state?.task_id
  if (taskId) bridge().replayTask?.(taskId)
}

onMounted(() => store.load())
</script>

<template>
  <section class="vue-snapshot-section" aria-label="最近任务">
    <button
      class="sec-label snapshot-label foldable vue-section-toggle"
      :class="{ open }"
      type="button"
      :aria-expanded="open"
      :aria-label="open ? '收起最近任务' : '展开最近任务'"
      aria-controls="vue-snapshot-list"
      @click="open = !open"
    >
      <span>最近任务</span>
      <ChevronDown :size="17" class="vue-section-chevron" aria-hidden="true" />
    </button>
    <div v-show="open" id="vue-snapshot-list" class="snapshot-list vue-snapshot-list">
      <div v-if="store.loading" class="snapshot-empty vue-inline-state">
        <LoaderCircle :size="14" class="spinning" aria-hidden="true" />
        <span>正在读取任务</span>
      </div>
      <div v-else-if="store.error" class="snapshot-empty">{{ store.error }}</div>
      <div v-else-if="!store.items.length" class="snapshot-empty">暂无可继续任务</div>
      <template v-else>
        <button v-for="item in store.items" :key="item.task_id" class="snapshot-item vue-snapshot-item" type="button" @click="replay(item)">
          <span class="snapshot-title">{{ title(item) }}</span>
          <span class="snapshot-meta">
            <span class="snapshot-status">{{ status(item) }}</span>
            <span v-if="phase(item)">{{ phase(item) }}</span>
            <RotateCcw :size="12" aria-hidden="true" />
          </span>
        </button>
      </template>
    </div>
  </section>
</template>
