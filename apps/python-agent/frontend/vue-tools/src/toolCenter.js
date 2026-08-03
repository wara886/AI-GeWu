const SHORT_DESCRIPTIONS = {
  get_time: '获取当前时间',
  get_weather: '查询城市天气',
  search_web: '联网搜索信息',
  rag_search: '检索知识库内容',
  exec_command: '在沙箱里执行安全命令',
  write_document: '保存 Markdown 文档',
  list_documents: '查看文档库',
  read_document: '读取指定文档',
  ingest_document: '将文档加入知识库索引',
}

export function isDisabledToolFlag(value) {
  return value === false || value === 0
    || ['false', 'disabled', 'unavailable'].includes(String(value).toLowerCase())
}

export function isToolUsable(tool) {
  return !isDisabledToolFlag(tool?.available) && !isDisabledToolFlag(tool?.configured)
}

export function toolUnavailableReason(tool) {
  const reasonValue = tool?.unavailable_reason || tool?.reason || ''
  const raw = Array.isArray(reasonValue) ? reasonValue.join('、') : String(reasonValue).trim()
  const readable = raw
    .replace(/api[_ -]?key[:：]?missing/ig, '缺少 API Key')
    .replace(/not[_ -]?configured/ig, '尚未配置')
    .replace(/unavailable/ig, '当前不可用')
    .replace(/_/g, ' ')
  const prefix = isDisabledToolFlag(tool?.configured) ? '未配置' : '暂不可用'
  if (!readable || readable === prefix) return prefix
  return `${prefix}：${readable.slice(0, 72)}`
}

export function toolDisplayDescription(tool) {
  return SHORT_DESCRIPTIONS[tool?.name] || tool?.description || tool?.desc || '暂无说明'
}

export function filterTools(tools, { query = '', category = 'all' } = {}) {
  const keyword = String(query).trim().toLowerCase()
  return Array.from(tools || []).filter(tool => {
    if (category === 'builtin' && tool?.is_mcp) return false
    if (category === 'mcp' && !tool?.is_mcp) return false
    if (!keyword) return true
    return [tool?.name, toolDisplayDescription(tool)]
      .some(value => String(value || '').toLowerCase().includes(keyword))
  })
}

export function isPrivateMCPHostname(hostname) {
  const host = String(hostname || '').toLowerCase().replace(/^\[|\]$/g, '')
  if (!host || host === 'localhost' || host.endsWith('.localhost') || host.endsWith('.local')) return true
  if (host === '::' || host === '::1' || host.startsWith('fc') || host.startsWith('fd')
    || host.startsWith('fe8') || host.startsWith('fe9') || host.startsWith('fea') || host.startsWith('feb')) return true
  const match = host.match(/^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/)
  if (!match) return false
  const octets = match.slice(1).map(Number)
  if (octets.some(value => value > 255)) return true
  const [a, b] = octets
  return a === 0 || a === 10 || a === 127 || (a === 100 && b >= 64 && b <= 127)
    || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31)
    || (a === 192 && b === 168) || a >= 224
}

export function validateMCPEndpoint(value, allowPrivate = false) {
  let endpoint
  try {
    endpoint = new URL(String(value || '').trim())
  } catch {
    throw new Error('请输入有效的 HTTP(S) 端点')
  }
  if (!['http:', 'https:'].includes(endpoint.protocol)) {
    throw new Error('端点仅支持 HTTP(S)')
  }
  if (isPrivateMCPHostname(endpoint.hostname) && !allowPrivate) {
    throw new Error('本机、内网和保留地址默认禁用')
  }
  return endpoint.toString()
}

export function normalizeMCPParams(params) {
  return Array.from(params || [])
    .map(item => ({
      name: String(item?.name || '').trim(),
      description: String(item?.description || '').trim(),
      required: Boolean(item?.required),
    }))
    .filter(item => item.name)
}
