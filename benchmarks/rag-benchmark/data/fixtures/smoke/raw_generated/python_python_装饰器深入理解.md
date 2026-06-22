# Python 装饰器深入理解

## 装饰器基础

Python 装饰器是高阶函数，接收函数作为参数并返回增强版函数。@decorator 语法糖等价于 func = decorator(func)。

## 带参数的装饰器

需要嵌套三层函数：外层接收参数，中层接收原函数，内层接收原函数参数并包装调用。

## functools.wraps

使用 @functools.wraps 保持原函数的元信息（__name__、__doc__）不变，否则调试困难。

### 计时装饰器

```p
y
```

### import time

def timer(func):
	@functools.wraps(func)
	def wrapper(*args, **kwargs):
		start = time.time()
		result = func(*args, **kwargs)
		print(f'{func.__name__} took {time.time()-start:.2f}s')
		return result
	return wrapper

```p
y
```
