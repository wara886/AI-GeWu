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
])

export function attachmentError(file) {
  if (!file) return '附件内容为空'
  if (!ALLOWED_ATTACHMENT_TYPES.has(String(file.type || '').toLowerCase())) {
    return '仅支持 JPEG/PNG/GIF/WebP/BMP 图片和 MP3/WAV 音频'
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
