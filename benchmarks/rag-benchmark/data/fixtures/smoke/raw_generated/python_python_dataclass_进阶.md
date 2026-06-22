# Python dataclass 进阶

## field 配置

default_factory 可变默认值。init=False 排除字段。repr=False 隐藏敏感字段。compare=False 参与比较排除。hash=False 不可哈希。

## 继承与排序

dataclass 支持继承，子类字段追加到父类之后。frozen=True 不可变实例可哈希。order=True 生成比较方法。

## slots 

@dataclass(slots=True) Python 3.10+ 减少内存 30-50%。无 __dict__ 属性访问更快。MRO 兼容性需要注意。
