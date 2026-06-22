# LangChain vs 手写 RAG 对比

## LangChain 优势

200+ 集成、快速原型、社区活跃。链式调用组合灵活。回调系统便于日志和调试。

## 手写优势

无黑盒、完全可控、依赖少。生产 RAG 仅需 Embedding API + Vector DB + LLM，不需要框架。调试和性能优化更方便。

## 生产选择

原型用 LangChain。稳定后逐步替换为手写。指标监控（召回/准确/延迟）确保性能不降级。
