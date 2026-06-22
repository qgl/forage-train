# 常用命令

本文件是项目唯一的命令索引。所有命令默认在项目根目录执行。

首次配置环境和依赖见 [setup.md](setup.md)。

项目代码位于 `src/train/`。如果已经安装当前包，可以直接运行命令：

```bash
pip install -e .
```

如果没有安装 package，下面的命令已经内置 `PYTHONPATH="$PWD/src:${PYTHONPATH}"`，可以直接复制执行。

手动方式也可以先执行：

```bash
export PYTHONPATH="$PWD/src:${PYTHONPATH}"
```

## 1. 构建训练数据集

用途：从 `data/raw/dumps/*.csv` 和 `data/raw/uploads/sample_<id>/` 重新生成训练集。

输入：
- `data/raw/dumps/samples.csv`
- `data/raw/dumps/images.csv`
- `data/raw/dumps/corrections.csv`
- `data/raw/uploads/`

输出：
- `data/processed/forage-v1/train`
- `data/processed/forage-v1/val`
- `data/processed/forage-v1/test`
- `data/processed/forage-v1/metadata_split.csv`

命令：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" python -m train.data.build_dataset --clean-output
```

注意：`--clean-output` 会清空并重建 `data/processed/forage-v1/`。

## 2. 合并已分类增量图片

用途：把已经人工分到 `G/GA/WD1/WD2` 的新增图片追加到训练集。

输入：
- `data/raw/uploads/G/`
- `data/raw/uploads/GA/`
- `data/raw/uploads/WD1/`
- `data/raw/uploads/WD2/`

输出：
- 新图片复制到 `data/processed/forage-v1/train/<label>/`
- 新记录追加到 `data/processed/forage-v1/metadata_split.csv`

先检查将要合并多少张：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" python -m train.data.merge_classified_uploads --dry-run
```

确认数量无误后执行：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" python -m train.data.merge_classified_uploads
```

注意：脚本会跳过 metadata 中已经存在的 `source_path`，避免重复合并。

## 3. 运行 EDA

用途：检查训练数据的分辨率、色彩分布、样本一致性和修正流向。

输入：
- `data/processed/forage-v1/metadata_split.csv`
- `data/raw/dumps/corrections.csv`

输出：
- `artifacts/eda/figures/`
- `docs/reports/eda.md`

命令：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" python -m train.analysis.eda
```

## 4. 训练模型

推荐入口：SwinV2 V3。

输入：
- `data/processed/forage-v1/metadata_split.csv`

输出：
- `artifacts/experiments/<exp_name>/checkpoints/`
- `artifacts/experiments/<exp_name>/tensorboard/`
- `artifacts/experiments/<exp_name>/reports/`

命令：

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

其他训练入口：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" torchrun --nproc_per_node=2 --module train.training.convnext_v1
PYTHONPATH="$PWD/src:${PYTHONPATH}" torchrun --nproc_per_node=2 --module train.training.convnext_v2
```

一键脚本：

```bash
bash scripts/run_train.sh
```

代理与镜像：

```bash
HF_ENDPOINT=https://hf-mirror.com bash scripts/run_train.sh
USE_PROXY=0 bash scripts/run_train.sh
PROXY_HOST=192.168.17.198 PROXY_PORT=7897 bash scripts/run_train.sh
```

重要：
- 正式训练建议每次都显式传入唯一 `--exp_name`。
- 如果不传 `--exp_name`，SwinV2 V3 默认写入 `artifacts/experiments/swinv2_v3_focal_ls_tta/`。
- 复用默认目录会把新的 TensorBoard event 混进旧曲线，并可能覆盖 `checkpoints/best_by_sample_acc.pth`。
- 一键脚本也可以这样指定实验名：

```bash
HF_ENDPOINT=https://hf-mirror.com bash scripts/run_train.sh --exp_name "swinv2_v3_$(date +%Y%m%d_%H%M)"
```

## 5. 查看训练输出与 TensorBoard

训练输出目录结构：

```text
artifacts/experiments/<exp_name>/
  checkpoints/best_by_sample_acc.pth
  tensorboard/
  learning_curves.png
  reports/
    evaluation_report.txt
    roc_curve.png
    pr_curve.png
```

查看全部实验：

```bash
tensorboard --logdir artifacts/experiments --port 6006
```

查看指定实验：

```bash
tensorboard --logdir artifacts/experiments/swinv2_v3_focal_ls_tta/tensorboard --port 6006
```

如果只想看某一次训练，优先指向该实验自己的 `tensorboard/` 目录，不要直接看混有多个 run 的父目录。

对比多个实验：

```bash
tensorboard --logdir_spec base:artifacts/experiments/convnextv2_base_focal_cutmix/tensorboard,v2:artifacts/experiments/convnextv2_v2_focal_ls_tta/tensorboard,v3:artifacts/experiments/swinv2_v3_focal_ls_tta/tensorboard --port 6006
```

远程服务器访问：

```bash
tensorboard --logdir artifacts/experiments --host 0.0.0.0 --port 6006
```

常看指标：
- `train/loss`
- `train/lr`
- `val/loss`
- `val/image_accuracy`
- `val/sample_accuracy`

训练过程中可在 TensorBoard 的 Images 面板查看：
- `val/confusion_matrix`
- `val/sample_visualization`

文件形式的 `learning_curves.png` 会在训练循环结束后生成，`reports/roc_curve.png` 和 `reports/pr_curve.png` 会在最终评估报告生成时写入。训练中途停止时，这些 PNG 可能还没有更新。

如果 `6006` 被占用，改用其他端口：

```bash
tensorboard --logdir artifacts/experiments --port 16006
```

## 6. 重跑评估报告

用途：训练已完成后，重新加载最佳 checkpoint，补生成或刷新评估报告。

输入：
- `artifacts/experiments/<exp_name>/checkpoints/best_by_sample_acc.pth`
- `data/processed/forage-v1/metadata_split.csv`

输出：
- `artifacts/experiments/<exp_name>/reports/`

命令：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" torchrun --nproc_per_node=2 --module train.evaluation.rescue_eval \
  --metadata_csv data/processed/forage-v1/metadata_split.csv \
  --output_dir artifacts/experiments \
  --exp_name swinv2_v3_focal_ls_tta
```

## 7. 导出验证集错题

用途：把验证集中预测错误的图片导出成匿名文件，便于业务专家盲审。

输入：
- `artifacts/experiments/<exp_name>/checkpoints/best_by_sample_acc.pth`
- `data/processed/forage-v1/metadata_split.csv`

输出：
- `artifacts/error_analysis/blind_images/`
- `artifacts/error_analysis/error_mapping.csv`

命令：

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" python -m train.evaluation.export_errors \
  --metadata_csv data/processed/forage-v1/metadata_split.csv \
  --output_dir artifacts/experiments \
  --exp_name swinv2_v3_focal_ls_tta
```

说明：
- 盲审图片文件名为匿名序号，不包含真实标签、预测标签或 `sample_id`。
- 标签、预测结果和原图路径只保存在内部映射表 `artifacts/error_analysis/error_mapping.csv`。

## 8. 快速验证

用途：在改代码或移动目录后，确认基础行为没有断。

```bash
PYTHONPATH="$PWD/src:${PYTHONPATH}" python -m unittest discover -s tests
PYTHONPATH="$PWD/src:${PYTHONPATH}" python -m compileall src tests
PYTHONPATH="$PWD/src:${PYTHONPATH}" python -m train.data.merge_classified_uploads --dry-run
```
