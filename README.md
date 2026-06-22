# forage-train

苜蓿草图像等级分类训练项目，采用 `src/train/` 包结构。根目录只保留项目入口文件，训练、数据、评估、分析代码都通过 Python module 运行。

类别：`G`、`GA`、`WD1`、`WD2`。

## Start Here

- 环境搭建与依赖安装：[docs/setup.md](docs/setup.md)
- 架构与目录职责：[docs/architecture.md](docs/architecture.md)
- 常用命令：[docs/commands.md](docs/commands.md)
- 数据说明：[docs/data.md](docs/data.md)
- 常见问题：[docs/troubleshooting.md](docs/troubleshooting.md)
- EDA 报告：[docs/reports/eda.md](docs/reports/eda.md)
- 模型报告：[docs/reports/model.md](docs/reports/model.md)
- 文档索引：[docs/index.md](docs/index.md)
- 协作提示词：[docs/prompts/index.md](docs/prompts/index.md)

## Quick Setup

首次配置请按 [docs/setup.md](docs/setup.md) 安装 PyTorch、timm、pandas、TensorBoard 等依赖。依赖已安装后，已有 `balco_env` 时：

```bash
conda activate balco_env
pip install -e .
```

依赖已安装后，使用 `.venv` 时：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
pip install -e .
```

未安装 package 时，在项目根目录使用 `PYTHONPATH`：

```bash
export PYTHONPATH="$PWD/src:${PYTHONPATH}"
```

常用命令文档里的示例已经内置 `PYTHONPATH`，可以直接复制执行。

推荐训练入口：

```bash
HF_ENDPOINT=https://hf-mirror.com bash scripts/run_train.sh
```
