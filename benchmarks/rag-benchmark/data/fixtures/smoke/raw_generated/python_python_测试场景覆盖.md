# Python 测试场景覆盖

## pytest fixtures

scope=session/module/class/function 控制 fixture 生命周期。autouse 自动应用。conftest.py 共享 fixture。fixture 依赖也注入。

## parametrize

标记化参数多组输入期望。标记（marks）打包 metadata 选跑。lazy fixtures 延迟构建参数。

## mock 技巧

patch.object 替换特定方法。side_effect 迭代或异常。spec=True 确保 mock 原型不漂移。MagicMock 自动处理魔术方法。
