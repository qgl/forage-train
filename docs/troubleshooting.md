# Troubleshooting

本文件记录项目常见运行问题。命令路径以当前 `src/train/` 架构为准。

## 找不到 train 包

现象：

```text
ModuleNotFoundError: No module named 'train'
```

原因：项目代码在 `src/train/`，当前环境没有安装当前包，也没有设置 `PYTHONPATH`。

处理：

```bash
pip install -e .
```

或临时运行：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" torchrun --nproc_per_node=2 --module train.training.swinv2_v3
```

## GPU 不可见

先检查驱动：

```bash
nvidia-smi
```

再检查 PyTorch：

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

如果 `nvidia-smi` 可用但 PyTorch 不可用，通常是 PyTorch 安装的 CUDA 版本不合适，按 [setup.md](setup.md) 重新安装 PyTorch。

## DDP 或 NCCL 报错

先用单卡排查：

```bash
NPROC_PER_NODE=1 bash scripts/run_train.sh --epochs 1
```

再回到双卡：

```bash
NPROC_PER_NODE=2 bash scripts/run_train.sh
```

确认 `torch.cuda.device_count()` 至少等于 `NPROC_PER_NODE`。

## 预训练权重下载失败

常见现象：`Connection reset`、Hugging Face 超时、`timm.create_model(..., pretrained=True)` 失败。

优先设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

使用一键脚本时可开启或关闭代理：

```bash
USE_PROXY=1 bash scripts/run_train.sh
USE_PROXY=0 bash scripts/run_train.sh
```

如果仍失败，先在可联网环境预下载模型权重，再回到训练环境运行。

## 图片路径缺失或训练样本为 0

检查 metadata 中的目标图片是否都存在：

```bash
python - <<'PY'
import csv
from pathlib import Path

root = Path.cwd()
missing = []
with (root / "data/processed/forage-v1/metadata_split.csv").open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        raw = row.get("target_rel_path") or row.get("dst_path") or row.get("source_path")
        path = Path(raw)
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            missing.append(raw)

print("missing_images", len(missing))
if missing:
    print(missing[0])
PY
```

如果缺失图片不为 0，先重新构建数据集或检查 `data/processed/forage-v1/` 是否被移动。

## TensorBoard 端口占用

默认端口：

```bash
tensorboard --logdir artifacts/experiments --port 6006
```

如果 `6006` 被占用，换一个端口：

```bash
tensorboard --logdir artifacts/experiments --port 16006
```

## 新训练混入旧 TensorBoard 曲线

现象：

- TensorBoard 中同一个实验名出现旧曲线和新曲线混在一起。
- `artifacts/experiments/<exp_name>/tensorboard/` 里有不同日期的 `events.out.tfevents.*`。
- 新训练可能覆盖同一目录下的 `checkpoints/best_by_sample_acc.pth`。

原因：训练时没有显式传入唯一 `--exp_name`，脚本使用了默认实验名。例如 SwinV2 V3 默认写入：

```text
artifacts/experiments/swinv2_v3_focal_ls_tta/
```

预防：每次正式训练都指定唯一实验名。

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" torchrun --nproc_per_node=2 --module train.training.swinv2_v3 \
  --metadata_csv data/processed/forage-v1/metadata_split.csv \
  --output_dir artifacts/experiments \
  --exp_name "swinv2_v3_$(date +%Y%m%d_%H%M)" \
  --epochs 50 \
  --batch_size 32 \
  --val_batch_size 8 \
  --grad_accum_steps 2
```

排查当前目录文件：

```bash
find artifacts/experiments/<exp_name> -maxdepth 4 -type f -printf '%TY-%Tm-%Td %TH:%TM:%TS %s %p\n' | sort
```

恢复思路：不要删除文件，把误写入的 event/checkpoint 移动到新的归档实验目录，保留原目录中旧训练的 event、PNG 和报告。

示例：

```bash
mkdir -p artifacts/experiments/<new_archive_exp>/tensorboard artifacts/experiments/<new_archive_exp>/checkpoints
mv artifacts/experiments/<old_exp>/tensorboard/events.out.tfevents.<new_run>* artifacts/experiments/<new_archive_exp>/tensorboard/
mv artifacts/experiments/<old_exp>/checkpoints/best_by_sample_acc.pth artifacts/experiments/<new_archive_exp>/checkpoints/
```

注意：如果同名 `best_by_sample_acc.pth` 已经被新训练覆盖，且没有备份或其他副本，旧 checkpoint 无法仅靠文件名还原。TensorBoard 曲线只要旧 event 文件仍在，就可以通过移走新 event 来恢复。

## EDA 图表中文乱码

安装中文字体：

```bash
sudo apt-get update
sudo apt-get install -y fonts-noto-cjk
```

安装后重新运行 EDA：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" python -m train.analysis.eda
```

## rescue_eval 加载 checkpoint 失败

`train.evaluation.rescue_eval` 会根据 `--exp_name` 推断模型结构。`swinv2_v3_focal_ls_tta` 不能用 ConvNeXt 模型加载，ConvNeXt 实验也不能用 SwinV2 模型加载。

确认实验名和 checkpoint 目录一致：

```bash
ls artifacts/experiments/<exp_name>/checkpoints/
```

再重跑评估：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" torchrun --nproc_per_node=2 --module train.evaluation.rescue_eval \
  --metadata_csv data/processed/forage-v1/metadata_split.csv \
  --output_dir artifacts/experiments \
  --exp_name <exp_name>
```

## 错题盲审没有导出图片

先确认：

- `data/processed/forage-v1/metadata_split.csv` 中存在 `val` split。
- `artifacts/experiments/<exp_name>/checkpoints/best_by_sample_acc.pth` 存在。
- 传入的 `--exp_name` 是实际训练产物目录名。

如果模型在验证集上错误很少，导出数量少是正常现象。
