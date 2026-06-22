# Python Pickle 安全风险

## 反序列化漏洞

pickle.loads 任意代码执行：构造 __reduce__ 返回恶意可调用对象 + 参数。不要 pickle 不可信数据。

## 安全替代

json/serialize 只做数据不做对象。cloudpickle 功能更强风险更大。shelve 基于 pickle 同样不安全。
