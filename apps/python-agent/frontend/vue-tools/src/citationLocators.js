const SIMPLE_LOCATOR_SEQUENCE = /(?:\[(?:slide|page|line|paragraph)=\d+\])(?:\s*\[(?:slide|page|line|paragraph)=\d+\])*/g
const SIMPLE_LOCATOR = /\[(slide|page|line|paragraph)=(\d+)\]/g
const SHEET_LOCATOR = /\[sheet=([^,\]]+),\s*(?:cell|cell_range)=([^\]]+)\]/g

const LABELS = {
  slide: { prefix: 'PPT', unit: '页' },
  page: { prefix: 'PDF', unit: '页' },
  line: { prefix: '代码', unit: '行' },
  paragraph: { prefix: 'Word', unit: '段' },
}

function unique(values) {
  return [...new Set(values)]
}

function simpleLocatorLabel(raw) {
  const grouped = new Map()
  for (const match of raw.matchAll(SIMPLE_LOCATOR)) {
    const kind = match[1]
    if (!grouped.has(kind)) grouped.set(kind, [])
    grouped.get(kind).push(match[2])
  }
  return [...grouped.entries()].map(([kind, values]) => {
    const meta = LABELS[kind]
    return `${meta.prefix} · 第${unique(values).join('、')}${meta.unit}`
  }).join('；')
}

function sheetLocatorLabel(raw) {
  const match = [...raw.matchAll(SHEET_LOCATOR)][0]
  return match ? `Excel · ${match[1].trim()}!${match[2].trim()}` : raw
}

/** Split visible text into plain text and human-readable source-locator badges. */
export function tokenizeLocatorCitations(value) {
  const text = String(value || '')
  const matches = []
  for (const match of text.matchAll(SIMPLE_LOCATOR_SEQUENCE)) {
    matches.push({ index: match.index, raw: match[0], label: simpleLocatorLabel(match[0]) })
  }
  for (const match of text.matchAll(SHEET_LOCATOR)) {
    matches.push({ index: match.index, raw: match[0], label: sheetLocatorLabel(match[0]) })
  }
  matches.sort((a, b) => a.index - b.index)
  if (!matches.length) return [{ type: 'text', value: text }]

  const tokens = []
  let cursor = 0
  for (const match of matches) {
    if (match.index < cursor) continue
    if (match.index > cursor) tokens.push({ type: 'text', value: text.slice(cursor, match.index) })
    tokens.push({
      type: 'citation',
      value: match.label,
      raw: match.raw,
      title: `来源定位：${match.label}`,
    })
    cursor = match.index + match.raw.length
  }
  if (cursor < text.length) tokens.push({ type: 'text', value: text.slice(cursor) })
  return tokens
}

const SKIP_TAGS = new Set(['A', 'CODE', 'PRE', 'SCRIPT', 'STYLE'])

/** Decorate visible text nodes while preserving code samples and attributes. */
export function decorateLocatorCitations(root, documentRef = globalThis.document) {
  if (!root || !documentRef) return root
  const visit = (node) => {
    for (const child of [...node.childNodes]) {
      if (child.nodeType === 3) {
        const tokens = tokenizeLocatorCitations(child.nodeValue)
        if (!tokens.some((token) => token.type === 'citation')) continue
        const fragment = documentRef.createDocumentFragment()
        for (const token of tokens) {
          if (token.type === 'text') {
            fragment.append(documentRef.createTextNode(token.value))
            continue
          }
          const badge = documentRef.createElement('span')
          badge.className = 'source-locator-citation'
          badge.textContent = token.value
          badge.title = token.title
          badge.setAttribute('aria-label', token.title)
          badge.dataset.locator = token.raw
          fragment.append(badge)
        }
        child.replaceWith(fragment)
        continue
      }
      if (child.nodeType === 1 && !SKIP_TAGS.has(child.tagName)) visit(child)
    }
  }
  visit(root)
  return root
}

