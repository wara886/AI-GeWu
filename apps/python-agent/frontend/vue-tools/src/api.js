const TOKEN_KEY = 'agi_auth_token'
const USER_KEY = 'agi_user_id'
const ANONYMOUS_SESSION_KEY = 'agi_anonymous_session'
const LOCAL_API_ORIGIN = 'http://127.0.0.1:8080'

export class ApiError extends Error {
  constructor(message, { status = 0, payload = null } = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.payload = payload
  }
}

export function bridge() {
  return window.AGISaberBridge || {}
}

export function anonymousSessionId() {
  let value = globalThis.sessionStorage?.getItem(ANONYMOUS_SESSION_KEY) || ''
  if (!/^[A-Za-z0-9_-]{16,128}$/.test(value)) {
    value = globalThis.crypto?.randomUUID?.().replace(/-/g, '')
      || `${Date.now().toString(36)}${Math.random().toString(36).slice(2)}${Math.random().toString(36).slice(2)}`
    globalThis.sessionStorage?.setItem(ANONYMOUS_SESSION_KEY, value)
  }
  return value
}

export function currentUserId() {
  const token = localStorage.getItem(TOKEN_KEY) || ''
  if (!token) return `anon_${anonymousSessionId()}`.slice(0, 64)
  const value = bridge().getCurrentUserId?.() || localStorage.getItem(USER_KEY) || 'default_user'
  return String(value || 'default_user')
}

export function hasAuthToken() {
  return Boolean(localStorage.getItem(TOKEN_KEY) || '')
}

export function apiPath(path) {
  if (window.location.protocol !== 'file:') return path
  return `${LOCAL_API_ORIGIN}${path}`
}

export function authHeaders(extra = {}) {
  const headers = new Headers(extra)
  const token = localStorage.getItem(TOKEN_KEY) || ''
  if (token) headers.set('Authorization', `Bearer ${token}`)
  else headers.set('X-Anonymous-Session', anonymousSessionId())
  return headers
}

export function withUser(path, userId = currentUserId()) {
  if (/[?&]user_id=/.test(path)) return path
  const separator = path.includes('?') ? '&' : '?'
  return `${path}${separator}user_id=${encodeURIComponent(userId)}`
}

async function responsePayload(response) {
  const contentType = response.headers.get('content-type') || ''
  if (contentType.includes('application/json')) return response.json().catch(() => ({}))
  return response.text().catch(() => '')
}

function errorMessage(payload, status) {
  if (typeof payload === 'string' && payload.trim()) return payload.trim()
  const detail = payload?.detail
  if (typeof detail === 'string') return detail
  return detail?.error || payload?.error || payload?.message || `HTTP ${status}`
}

export async function request(path, options = {}) {
  const { user = true, headers, ...fetchOptions } = options
  const target = user ? withUser(path) : path
  let response
  try {
    response = await fetch(apiPath(target), {
      ...fetchOptions,
      headers: authHeaders(headers || {}),
    })
  } catch (error) {
    if (error?.name === 'AbortError') throw error
    throw new ApiError('服务连接已断开，任务状态未知；客户端正在等待后端恢复。', {
      payload: { error_code: 'service_disconnected', cause: String(error?.message || error || '') },
    })
  }
  if (!response.ok) {
    const payload = await responsePayload(response)
    throw new ApiError(errorMessage(payload, response.status), {
      status: response.status,
      payload,
    })
  }
  return response
}

export async function fetchJson(path, options = {}) {
  const response = await request(path, options)
  return response.json().catch(() => ({}))
}

export function postJson(path, body, options = {}) {
  return fetchJson(path, {
    ...options,
    method: options.method || 'POST',
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    body: JSON.stringify(body),
  })
}

export function parseSSEBlock(block) {
  let event = 'message'
  const data = []
  for (const line of String(block || '').split('\n')) {
    if (!line || line.startsWith(':')) continue
    if (line.startsWith('event:')) event = line.slice(6).trim() || 'message'
    if (line.startsWith('data:')) data.push(line.slice(5).trimStart())
  }
  if (!data.length) return null
  const raw = data.join('\n')
  try {
    return { event, data: JSON.parse(raw), raw }
  } catch {
    return { event, data: raw, raw }
  }
}

export function createSSEParser(onEvent) {
  let buffer = ''
  const emit = block => {
    const parsed = parseSSEBlock(block)
    if (parsed) onEvent(parsed.event, parsed.data)
  }
  return {
    push(chunk) {
      buffer += String(chunk || '').replace(/\r\n/g, '\n')
      const blocks = buffer.split('\n\n')
      buffer = blocks.pop() || ''
      blocks.forEach(emit)
    },
    flush() {
      if (buffer.trim()) emit(buffer)
      buffer = ''
    },
  }
}

export async function streamSSE(path, body, { signal, onEvent, user = true } = {}) {
  const response = await request(path, {
    user,
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(body),
    signal,
  })
  if (!response.body) throw new ApiError('服务器没有返回流式响应', { status: response.status })

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  const parser = createSSEParser(onEvent || (() => {}))
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      parser.push(decoder.decode(value, { stream: true }))
    }
    parser.push(decoder.decode())
    parser.flush()
  } finally {
    reader.releaseLock()
  }
}

export async function downloadFile(path, fallbackName = 'artifact') {
  const response = await request(path)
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
