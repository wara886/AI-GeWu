# Python 包管理工具对比

## pip + venv

Python 标准工具。pip 安装包，venv 创建虚拟环境。适合简单项目。依赖解析是贪心的（无回溯）。

## Poetry

pyproject.toml 统一配置。lock 文件确保可复现构建。依赖解析使用 SAT 求解器，更准确但慢。

## Conda

跨语言包管理。擅长科学计算生态（CUDA、OpenCV）。环境管理更强大但包体积大。
