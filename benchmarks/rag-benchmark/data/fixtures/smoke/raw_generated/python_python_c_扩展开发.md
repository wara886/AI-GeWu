# Python C 扩展开发

## PyObject

Python 一切皆对象。PyObject 结构体只含 ob_refcnt 和 ob_type。PyVarObject 额外含 ob_size。引用计数为 0 时销毁。

## Cython 快速开发

Cython 编译 Python 子集到 C。静态类型声明（cdef int）提速 10-100 倍。cdef class 定义 C 级别的类。

## setuptools 打包

Extension 模块用 setuptools.Extension 定义。编译选项通过 extra_compile_args 传递。wheel 打包避免每次安装编译。
