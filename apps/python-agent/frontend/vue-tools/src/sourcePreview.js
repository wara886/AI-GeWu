export function boundedSourcePreview(value, limit = 220) {
  const cleaned = String(value || '')
    .replace(/^\s*(Title|Source|URL):.*$/gmi, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
  const bounded = Math.max(20, Number(limit || 220))
  if (cleaned.length <= bounded) return { text: cleaned, truncated: false }

  let cut = cleaned.slice(0, bounded).trimEnd()
  const tail = cleaned.slice(Math.max(0, bounded - 24), bounded + 1)
  if (/[A-Za-z0-9][A-Za-z0-9_-]*$/.test(cut) && /^[A-Za-z0-9_-]/.test(cleaned.slice(bounded))) {
    const boundary = Math.max(cut.lastIndexOf(' '), cut.lastIndexOf('\n'), cut.lastIndexOf('\t'))
    if (boundary >= bounded - Math.min(40, Math.floor(bounded / 3))) cut = cut.slice(0, boundary).trimEnd()
  } else if (/^[\x00-\x7f]+$/.test(tail)) {
    cut = cut.replace(/\s+\S*$/, '').trimEnd() || cut
  }
  return { text: cut, truncated: true }
}
