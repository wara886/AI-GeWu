# React 18 并发特性

## 自动批处理

多个 setState 自动合并为一次重渲染。React 18 在 Promise/setTimeout 中也批处理。

## Suspense 架构

Suspense 组件包裹异步子组件的加载态。配合 use 和 lazy，声明式处理 loading/error。

## useTransition

标记非紧急更新。低优先级更新可被中断，保持 UI 响应。适合搜索联想等频繁更新场景。
