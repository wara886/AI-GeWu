export const MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024

export const ALLOWED_ATTACHMENT_TYPES = new Set([
  'image/jpeg',
  'image/png',
  'image/gif',
  'image/webp',
  'image/bmp',
  'audio/mpeg',
  'audio/mp3',
  'audio/wav',
  'audio/x-wav',
  'video/mp4',
  'video/quicktime',
  'video/webm',
  'video/x-m4v',
])

export const DOCUMENT_ATTACHMENT_SUFFIXES = new Set([
  'txt', 'md', 'markdown', 'rst', 'adoc',
  'py', 'c', 'h', 'cpp', 'cc', 'hpp', 'm', 'mm', 'java', 'go', 'rs',
  'js', 'jsx', 'ts', 'tsx', 'vue', 'sql', 'sh', 'json', 'yaml', 'yml',
  'toml', 'ini', 'cfg', 'pdf', 'docx', 'pptx', 'xlsx',
])

export const DOCUMENT_ACCEPT = Array.from(DOCUMENT_ATTACHMENT_SUFFIXES).map(item => `.${item}`).join(',')

export function attachmentError(file) {
  if (!file) return '附件内容为空'
  const suffix = String(file.name || '').toLowerCase().split('.').pop()
  if (!ALLOWED_ATTACHMENT_TYPES.has(String(file.type || '').toLowerCase()) && !DOCUMENT_ATTACHMENT_SUFFIXES.has(suffix)) {
    return '支持图片、MP3/WAV、MP4/MOV/WebM、文本/代码、PDF、DOCX、PPTX 和 XLSX'
  }
  if (Number(file.size || 0) > MAX_ATTACHMENT_BYTES) return '附件不能超过 20 MB'
  return ''
}

export function imageFromClipboard(items) {
  for (const item of Array.from(items || [])) {
    if (item?.kind !== 'file' || !String(item.type || '').toLowerCase().startsWith('image/')) continue
    const file = item.getAsFile?.()
    if (file) return file
  }
  return null
}
