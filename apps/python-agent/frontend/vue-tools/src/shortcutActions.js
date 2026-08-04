export const QUICK_PROMPTS = Object.freeze([
  Object.freeze({ label: '你是谁', routeLabel: '直接对话', message: '你是谁？', options: { use_rag: false, use_web: false, selected_tools: [], explicit: false } }),
  Object.freeze({ label: '现在几点', routeLabel: '时间工具', message: '现在几点？', options: { use_rag: false, use_web: false, selected_tools: ['get_time'], explicit: true } }),
  Object.freeze({ label: '杭州天气', routeLabel: '天气工具', message: '杭州天气怎么样？', options: { use_rag: false, use_web: false, selected_tools: ['get_weather'], explicit: true } }),
  Object.freeze({ label: '记住偏好', routeLabel: '记忆写入', message: '我喜欢周杰伦的音乐', options: { use_rag: false, use_web: false, selected_tools: [], explicit: false } }),
  Object.freeze({ label: '音乐推荐', routeLabel: '记忆推荐', message: '给我推荐一首歌', options: { use_rag: false, use_web: false, selected_tools: [], explicit: false } }),
])
