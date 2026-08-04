import test from 'node:test'
import assert from 'node:assert/strict'

import { QUICK_PROMPTS } from '../src/shortcutActions.js'

test('quick prompts use explicit routes instead of inheriting chat toggles', () => {
  assert.deepEqual(QUICK_PROMPTS.map(item => item.label), [
    '你是谁', '现在几点', '杭州天气', '记住偏好', '音乐推荐',
  ])
  assert.deepEqual(QUICK_PROMPTS[1].options.selected_tools, ['get_time'])
  assert.deepEqual(QUICK_PROMPTS[2].options.selected_tools, ['get_weather'])
  assert.deepEqual(QUICK_PROMPTS[4].options.selected_tools, [])
  assert.deepEqual(QUICK_PROMPTS.map(item => item.routeLabel), [
    '直接对话', '时间工具', '天气工具', '记忆写入', '记忆推荐',
  ])
  for (const item of QUICK_PROMPTS) {
    assert.equal(item.options.use_rag, false)
    assert.equal(item.options.use_web, false)
  }
})
