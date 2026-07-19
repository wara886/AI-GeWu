import test from 'node:test'
import assert from 'node:assert/strict'

import { createSSEParser, currentUserId, parseSSEBlock, withUser } from '../src/api.js'
import { attachmentError, imageFromClipboard, MAX_ATTACHMENT_BYTES } from '../src/attachments.js'

test('parseSSEBlock parses JSON and multiline payloads', () => {
  assert.deepEqual(parseSSEBlock('event: delta\ndata: {"text":"hello"}'), {
    event: 'delta', data: { text: 'hello' }, raw: '{"text":"hello"}',
  })
  assert.equal(parseSSEBlock(': keepalive'), null)
})

test('SSE parser handles split CRLF chunks and flushes trailing event', () => {
  const events = []
  const parser = createSSEParser((event, data) => events.push([event, data]))
  parser.push('event: stage\r\ndata: {"message":"检')
  parser.push('索"}\r\n\r\nevent: final\ndata: {"ok":true}')
  parser.flush()
  assert.deepEqual(events, [
    ['stage', { message: '检索' }],
    ['final', { ok: true }],
  ])
})

test('withUser does not append duplicate user id', () => {
  assert.equal(withUser('/api/items?limit=2', 'alice'), '/api/items?limit=2&user_id=alice')
  assert.equal(withUser('/api/items?user_id=bob', 'alice'), '/api/items?user_id=bob')
})

test('anonymous browser cannot reuse a stored authenticated user id', () => {
  globalThis.localStorage = {
    getItem(key) {
      if (key === 'agi_auth_token') return ''
      if (key === 'agi_user_id') return 'war-account-id'
      return ''
    },
  }
  assert.equal(currentUserId(), 'default_user')
  delete globalThis.localStorage
})

test('clipboard image uses the same attachment validation path as file selection', () => {
  const image = { name: 'clipboard.png', type: 'image/png', size: 1024 }
  const textItem = { kind: 'string', type: 'text/plain', getAsFile: () => null }
  const imageItem = { kind: 'file', type: 'image/png', getAsFile: () => image }

  assert.equal(imageFromClipboard([textItem, imageItem]), image)
  assert.equal(attachmentError(image), '')
  assert.equal(attachmentError({ type: 'application/pdf', size: 1024 }), '仅支持 JPEG/PNG/GIF/WebP/BMP 图片和 MP3/WAV 音频')
  assert.equal(attachmentError({ type: 'image/png', size: MAX_ATTACHMENT_BYTES + 1 }), '附件不能超过 20 MB')
})
