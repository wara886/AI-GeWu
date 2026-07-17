const TOKEN_KEY = 'agi_auth_token'

export function bridge() {
  return window.AGISaberBridge || {}
}

export function currentUserId() {
  const value = bridge().getCurrentUserId?.() || localStorage.getItem('agi_user_id') || 'default_user'
  return String(value || 'default_user')
}

export function authHeaders(extra = {}) {
  const headers = new Headers(extra)
  const token = localStorage.getItem(TOKEN_KEY) || ''
  if (token) headers.set('Authorization', `Bearer ${token}`)
  return headers
}

export function withUser(path) {
  const separator = path.includes('?') ? '&' : '?'
  return `${path}${separator}user_id=${encodeURIComponent(currentUserId())}`
}

export async function fetchJson(path, options = {}) {
  const response = await fetch(withUser(path), {
    ...options,
    headers: authHeaders(options.headers || {}),
  })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(data.detail || data.error || `HTTP ${response.status}`)
  return data
}

export async function downloadFile(path, fallbackName = 'artifact') {
  const response = await fetch(withUser(path), { headers: authHeaders() })
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(data.detail || data.error || `HTTP ${response.status}`)
  }
  const blob = await response.blob()
  const disposition = response.headers.get('content-disposition') || ''
  const match = disposition.match(/filename\*?=(?:UTF-8''|")?([^";]+)/i)
  const filename = match ? decodeURIComponent(match[1].replace(/"/g, '')) : fallbackName
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
