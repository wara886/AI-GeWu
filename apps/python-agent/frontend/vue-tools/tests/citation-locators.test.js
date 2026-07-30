import assert from 'node:assert/strict'
import test from 'node:test'

import { tokenizeLocatorCitations } from '../src/citationLocators.js'

test('groups adjacent PPT slide locators into one readable citation', () => {
  assert.deepEqual(tokenizeLocatorCitations('核心内容。[slide=4][slide=5][slide=15]'), [
    { type: 'text', value: '核心内容。' },
    {
      type: 'citation',
      value: 'PPT · 第4、5、15页',
      raw: '[slide=4][slide=5][slide=15]',
      title: '来源定位：PPT · 第4、5、15页',
    },
  ])
})

test('formats PDF, code, Word and Excel locators', () => {
  const cases = [
    ['[page=3]', 'PDF · 第3页'],
    ['[line=18]', '代码 · 第18行'],
    ['[paragraph=4]', 'Word · 第4段'],
    ['[sheet=Results, cell_range=A2:B2]', 'Excel · Results!A2:B2'],
  ]
  for (const [raw, label] of cases) {
    const citation = tokenizeLocatorCitations(raw)[0]
    assert.equal(citation.type, 'citation')
    assert.equal(citation.value, label)
  }
})

test('deduplicates repeated slide locators and preserves surrounding text', () => {
  const tokens = tokenizeLocatorCitations('前文 [slide=12] [slide=12][slide=16] 后文')
  assert.equal(tokens[1].value, 'PPT · 第12、16页')
  assert.equal(tokens[0].value, '前文 ')
  assert.equal(tokens[2].value, ' 后文')
})
