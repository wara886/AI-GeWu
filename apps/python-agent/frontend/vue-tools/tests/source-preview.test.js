import test from 'node:test'
import assert from 'node:assert/strict'
import { boundedSourcePreview } from '../src/sourcePreview.js'

test('source preview does not truncate a Latin word in the middle', () => {
  const value = `${'evidence '.repeat(25)}retrievalstability continues`
  const preview = boundedSourcePreview(value, 220)

  assert.equal(preview.truncated, true)
  assert.equal(preview.text.endsWith('retrievalstabilit'), false)
  assert.equal(/\s$/.test(preview.text), false)
})

test('source preview bounds CJK text and strips metadata lines', () => {
  const value = `Title: hidden\n${'知识库检索证据'.repeat(50)}`
  const preview = boundedSourcePreview(value, 80)

  assert.equal(preview.truncated, true)
  assert.ok(preview.text.length <= 80)
  assert.equal(preview.text.includes('Title:'), false)
})
