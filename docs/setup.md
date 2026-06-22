# Setup

本文件说明开发、数据处理和训练前需要准备的 Python 环境。运行命令统一见 [commands.md](commands.md)。

## 环境选择

项目支持两种常见方式：

- `.venv`：适合轻量开发、数据脚本、文档验证。
- `conda`：推荐用于 GPU 训练，便于管理 CUDA/PyTorch 组合。

训练脚本依赖 CUDA/NCCL，正式训练需要可用 NVIDIA GPU。数据构建、增量合并、部分文档检查可以在 CPU 环境运行。

## conda 环境

推荐环境名：`balco_env`。

```bash
conda create -n balco_env python=3.11 -y
conda activate balco_env
python -m pip install -U pip setuptools wheel
```

安装 PyTorch。当前项目已在 `torch 2.1.0+cu121`、双 RTX 4090 环境验证通过：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

安装项目依赖：

```bash
pip install timm pandas numpy pillow opencv-python matplotlib seaborn scikit-learn tqdm tensorboard
pip install -e .
```

## .venv 环境

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install timm pandas numpy pillow opencv-python matplotlib seaborn scikit-learn tqdm tensorboard
pip install -e .
```

`.venv/` 已在 `.gitignore` 中忽略，不会被提交。

## 临时 PYTHONPATH

如果没有执行 `pip install -e .`，需要让 Python 能找到 `src/train/`：

```bash
export PYTHONPATH="$PWD/src:${PYTHONPATH}"
```

[commands.md](commands.md) 中的可复制命令已经内置 `PYTHONPATH`，可以直接运行。

## GPU 与依赖验证

检查 GPU：

```bash
nvidia-smi
```

检查 PyTorch、CUDA 和 timm：

```bash
python -c "import torch, timm; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), timm.__version__)"
```

期望正式训练环境中：

- `torch.cuda.is_available()` 为 `True`
- `torch.cuda.device_count()` 至少为 `1`
- 双卡训练时至少为 `2`

基础代码验证：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" python -m unittest discover -s tests
python -m compileall src tests
```

## 预训练权重下载

SwinV2 和 ConvNeXt 通过 `timm` 加载预训练权重。网络不稳定时可设置 Hugging Face 镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

一键训练脚本默认会设置 HTTP/HTTPS 代理，可用环境变量控制：

```bash
USE_PROXY=0 bash scripts/run_train.sh
PROXY_HOST=192.168.17.198 PROXY_PORT=7897 bash scripts/run_train.sh
```

如果服务器不能访问外网，需要先在可联网环境预下载权重，或配置可用代理后再启动训练。

## 中文字体

EDA 和评估图表会尽量自动选择中文字体。若图表中文仍显示异常，可安装 Noto CJK 字体：

```bash
sudo apt-get update
sudo apt-get install -y fonts-noto-cjk
```
