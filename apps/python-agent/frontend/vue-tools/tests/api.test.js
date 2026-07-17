import test from 'node:test'
import assert from 'node:assert/strict'

import { createSSEParser, parseSSEBlock, withUser } from '../src/api.js'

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
