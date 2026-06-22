# Python CPython 字节码

## dis 模块

dis.dis(func) 查看函数的字节码。LOAD_FAST（局部变量）、LOAD_GLOBAL、LOAD_ATTR（属性）、BINARY_OP（运算）。

## pyc 文件

__pycache__ 下的 .pyc 是编译结果。Python 3.7+ 默认 Hash-based pyc。Python 3.10 内联缓存优化属性访问。
