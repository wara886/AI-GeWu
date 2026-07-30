import test from 'node:test'
import assert from 'node:assert/strict'

import { ApiError, authHeaders, createSSEParser, currentUserId, parseSSEBlock, request, withUser } from '../src/api.js'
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
  const session = new Map([['agi_anonymous_session', 'anonymous-session-1234567890']])
  globalThis.localStorage = {
    getItem(key) {
      if (key === 'agi_auth_token') return ''
      if (key === 'agi_user_id') return 'war-account-id'
      return ''
    },
  }
  globalThis.sessionStorage = {
    getItem: key => session.get(key) || '',
    setItem: (key, value) => session.set(key, value),
  }
  assert.equal(currentUserId(), 'anon_anonymous-session-1234567890')
  const headers = authHeaders()
  assert.equal(headers.get('X-Anonymous-Session'), 'anonymous-session-1234567890')
  assert.equal(headers.has('Authorization'), false)
  delete globalThis.localStorage
  delete globalThis.sessionStorage
})

test('clipboard image uses the same attachment validation path as file selection', () => {
  const image = { name: 'clipboard.png', type: 'image/png', size: 1024 }
  const textItem = { kind: 'string', type: 'text/plain', getAsFile: () => null }
  const imageItem = { kind: 'file', type: 'image/png', getAsFile: () => image }

  assert.equal(imageFromClipboard([textItem, imageItem]), image)
  assert.equal(attachmentError(image), '')
  assert.equal(attachmentError({ name: 'paper.pdf', type: 'application/pdf', size: 1024 }), '')
  assert.equal(attachmentError({ name: 'main.py', type: 'text/x-python', size: 1024 }), '')
  assert.equal(attachmentError({ name: 'clip.mp4', type: 'video/mp4', size: 1024 }), '支持图片、MP3/WAV、文本/代码、PDF、DOCX、PPTX 和 XLSX')
  assert.equal(attachmentError({ type: 'image/png', size: MAX_ATTACHMENT_BYTES + 1 }), '附件不能超过 20 MB')
})

test('network disconnect is not reported as a task failure', async () => {
  globalThis.localStorage = { getItem: () => '' }
  globalThis.sessionStorage = {
    getItem: () => 'anonymous-session-1234567890',
    setItem: () => {},
  }
  globalThis.window = { location: { protocol: 'http:' } }
  globalThis.fetch = async () => { throw new TypeError('Failed to fetch') }

  await assert.rejects(
    request('/api/background/tasks'),
    error => error instanceof ApiError
      && error.payload?.error_code === 'service_disconnected'
      && error.message.includes('任务状态未知'),
  )

  delete globalThis.fetch
  delete globalThis.window
  delete globalThis.localStorage
  delete globalThis.sessionStorage
})
