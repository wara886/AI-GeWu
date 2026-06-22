# Python 元类实践

## type 与元类

元类是创建类的类。默认元类是 type。自定义元类继承 type 并重写 __new__ 来调整类创建行为。

## 常用场景

ORM（SQLAlchemy 用 DeclarativeMeta 注册模型）、验证框架（Pydantic 重写 __init_subclass__）、单例模式。

## 替代方案

元类强大但复杂，多数场景可用类装饰器或 __init_subclass__ 替代。优先选简单方案。
