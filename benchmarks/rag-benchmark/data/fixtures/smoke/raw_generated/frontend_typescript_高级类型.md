# TypeScript 高级类型

## 条件类型

T extends U ? X : Y 类型层面做条件判断。常用于实现类型安全 API 和推导。

## 模板字面量类型

`${Prefix}${Suffix}` 形式组合字符串字面量类型。实现类型安全的 URL 路径和事件名。

## infer 关键字

在条件类型中推导类型变量。ReturnType、Parameters 等内置类型基于 infer 实现。
