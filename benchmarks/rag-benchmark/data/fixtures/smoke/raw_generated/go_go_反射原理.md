# Go 反射原理

## Type 和 Value

reflect.TypeOf 获取类型信息，reflect.ValueOf 获取值信息。通过 Value.Kind() 可判断底层类型。

## 读写字段

reflect.Value 可以通过 Field 方法访问结构体字段，Elem() 解引用指针。可设置性要求字段可导出且 Value 可寻址。

## 性能影响

反射操作比直接调用慢 10-100 倍。应仅在初始化、序列化、mock 等对性能不敏感的路径中使用。
