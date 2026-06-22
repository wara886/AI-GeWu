# Python match-case 模式匹配

## PEP 636 示例

match/case 替代复杂的 if-elif 链。支持字面量、捕获模式、通配符 _。保护条件（if guard）增强匹配精确度。

## 序列匹配

match [x, y, z]: case [1, *rest]: 星号捕获剩余。case [str(a), int(b)]: 同时检查类型和值。

## 与 dataclass 配合

case Point(x=0, y=y): 匹配 dataclass 字段。case Admin(name=name): 匹配类模式。语法简洁类型安全。
