import assert from 'node:assert/strict'
import test from 'node:test'

import {
  filterTools,
  isPrivateMCPHostname,
  normalizeMCPParams,
  validateMCPEndpoint,
} from '../src/toolCenter.js'

const tools = [
  { name: 'get_weather', description: '天气', is_mcp: false },
  { name: 'github_search', description: 'Search repositories', is_mcp: true },
]

test('tool center filters by category and localized capability text', () => {
  assert.deepEqual(filterTools(tools, { category: 'mcp' }).map(item => item.name), ['github_search'])
  assert.deepEqual(filterTools(tools, { query: '城市天气' }).map(item => item.name), ['get_weather'])
})

test('MCP endpoint validation blocks private hosts unless explicitly allowed', () => {
  assert.equal(isPrivateMCPHostname('127.0.0.1'), true)
  assert.equal(isPrivateMCPHostname('tools.example.com'), false)
  assert.throws(() => validateMCPEndpoint('http://localhost:9000/tool'), /默认禁用/)
  assert.equal(validateMCPEndpoint('http://localhost:9000/tool', true), 'http://localhost:9000/tool')
  assert.equal(validateMCPEndpoint('https://tools.example.com/run'), 'https://tools.example.com/run')
})

test('MCP params discard empty rows and normalize required flags', () => {
  assert.deepEqual(normalizeMCPParams([
    { name: ' query ', description: ' keyword ', required: 1 },
    { name: '   ', description: 'ignored' },
  ]), [{ name: 'query', description: 'keyword', required: true }])
})
