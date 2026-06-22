# arate：苜蓿草等级分类项目

本项目用于苜蓿草图像等级分类，包含：
- 数据集构建（Kaggle ImageFolder 风格）
- 训练前 EDA（含可视化与自动报告）
- PyTorch + timm 的 DDP 训练脚本（`train.py` / `train_v2.py` / `train_v3.py`）
- 独立评估脚本（`rescue_eval.py`）
- 验证集错题盲审导出脚本（`export_errors.py`）

当前类别：`G`、`GA`、`WD1`、`WD2`。

---

## 1. 项目结构

```text
forage-train/
├── data/
│   ├── train/ val/ test/
│   ├── metadata_split.csv
│   ├── excluded_records.csv
│   └── analysis_report.md
├── dumps/
│   ├── samples.csv
│   ├── images.csv
│   └── corrections.csv
├── outputs/
├── eda_outputs/
├── rescue_eval.py
├── export_errors.py
├── prompts/
├── scripts/
│   ├── build_kaggle_dataset.py
│   ├── eda_analysis.py
│   └── plot_utils.py
├── train.py
├── train_v2.py
├── train_v3.py
├── run_train.sh
├── Data_Report.md
└── EDA_Report.md
```

---

## 2. 环境准备

### 2.1 Python 环境

推荐 Python 3.10+。

可使用你当前项目的 `.venv` 或 conda 环境，确保以下依赖可用：

```bash
pip install torch torchvision timm pandas numpy pillow opencv-python matplotlib seaborn scikit-learn tqdm tensorboard
```

### 2.2 多卡训练（可选）

- 需要可用 CUDA + NCCL
- 使用 `torchrun --nproc_per_node=<卡数>` 启动

---

## 3. 数据构建（如需重建）

从 `dumps/*.csv` 构建训练目录与 `metadata_split.csv`：

```bash
python scripts/build_kaggle_dataset.py --clean-output
```

常用参数：
- `--train-ratio` / `--val-ratio` / `--test-ratio`
- `--seed`

构建结果会写入：
- `data/train|val|test`
- `data/metadata_split.csv`
- `data/excluded_records.csv`
- `data/analysis_report.md`

---

## 4. 运行 EDA

```bash
python scripts/eda_analysis.py
```

产物：
- 图像：`eda_outputs/figures/*.png`
- 报告：`EDA_Report.md`

### 4.1 中文乱码说明（已修复）

`eda_analysis.py` 已改为“自动检测系统已安装字体并优先使用中文字体”，避免 Linux 下因单一字体缺失导致图题/坐标轴中文乱码。

若系统本身缺少中文字体，建议安装：

```bash
sudo apt-get update && sudo apt-get install -y fonts-noto-cjk
```

---

## 5. 训练

### 5.1 基础训练（`train.py`）

```bash
torchrun --nproc_per_node=2 train.py \
  --metadata_csv data/metadata_split.csv \
  --epochs 50 \
  --batch_size 32 \
  --num_workers 8
```

### 5.2 V2 训练（`train_v2.py`）

V2 包含：RandomCrop、FiveCrop TTA、Label Smoothing + Focal Loss、终局评估报告。

```bash
torchrun --nproc_per_node=2 train_v2.py \
  --metadata_csv data/metadata_split.csv \
  --epochs 50 \
  --batch_size 32 \
  --val_batch_size 8 \
  --num_workers 8
```

### 5.3 V3 训练（`train_v3.py`，推荐）

V3 包含：SwinV2、Warmup+Cosine、FiveCrop TTA、自动评估报告，且已处理 DDP 下的常见同步与可视化后端问题。

```bash
torchrun --nproc_per_node=2 train_v3.py \
   --metadata_csv data/metadata_split.csv \
   --epochs 50 \
   --batch_size 32 \
   --val_batch_size 8 \
   --grad_accum_steps 2
```

若你使用代理访问 Hugging Face：

```bash
source /home/qinggele/cmd/proxy.sh on
```

### 5.4 一键脚本

```bash
bash run_train.sh
```

可通过环境变量/参数覆盖默认值，例如：

```bash
NPROC_PER_NODE=2 EPOCHS=80 BATCH_SIZE=24 bash run_train.sh --exp_name exp_80e
```

### 5.5 独立评估（`rescue_eval.py`）

当训练已完成、但你想单独重跑验证集评估并重新导出 `evaluation_report.txt`、ROC、PR 图时，可使用：

评估 V1：

```bash
torchrun --nproc_per_node=2 rescue_eval.py \
   --metadata_csv data/metadata_split.csv \
   --batch_size 32 \
   --val_batch_size 8 \
   --grad_accum_steps 2 \
   --exp_name convnextv2_base_focal_cutmix
```

评估 V2：

```bash
torchrun --nproc_per_node=2 rescue_eval.py \
   --metadata_csv data/metadata_split.csv \
   --batch_size 32 \
   --val_batch_size 8 \
   --grad_accum_steps 2 \
   --exp_name convnextv2_v2_focal_ls_tta
```

评估 V3：

```bash
torchrun --nproc_per_node=2 rescue_eval.py \
   --metadata_csv data/metadata_split.csv \
   --batch_size 32 \
   --val_batch_size 8 \
   --grad_accum_steps 2 \
   --exp_name swinv2_v3_focal_ls_tta
```

说明：
- `rescue_eval.py` 会根据 `--exp_name` 自动推断模型结构（`convnextv2` 或 `swinv2`）；
- 若不传或传错 `--exp_name`，会导致 checkpoint 与模型结构不匹配；
- 输出仍写回对应实验目录下的 `outputs/<exp_name>/reports/`。

### 5.6 错题盲审导出（`export_errors.py`）

当你想把验证集中的“模型预测错误样本”导出给业务专家进行盲审时，可使用：

```bash
conda activate balco_env
python export_errors.py \
   --metadata_csv data/metadata_split.csv \
   --output_dir outputs \
   --exp_name swinv2_v3_focal_ls_tta \
   --val_batch_size 8 \
   --num_workers 8
```

说明：
- 当前脚本默认读取 `outputs/swinv2_v3_focal_ls_tta/checkpoints/best_by_sample_acc.pth`；
- 推理时复用 `train_v3.py` 的验证变换，默认继续使用 FiveCrop TTA；
- 导出的盲审图片文件名形如 `error_0001.jpg`，不会包含真实标签、预测标签或 `sample_id`；
- 盲审图片输出到 `outputs/error_analysis/blind_images/`；
- 内部参考映射表输出到 `outputs/error_analysis/error_mapping.csv`。

---

## 6. 输出说明

以 `train_v3.py` 为例，默认输出到：

```text
outputs/<exp_name>/
├── checkpoints/best_by_sample_acc.pth
├── tensorboard/
├── learning_curves.png
└── reports/
    ├── evaluation_report.txt
    ├── roc_curve.png
    └── pr_curve.png
```

`export_errors.py` 的额外输出：

```text
outputs/error_analysis/
├── blind_images/
│   ├── error_0001.jpg
│   ├── error_0002.jpg
│   └── ...
└── error_mapping.csv
```

TensorBoard 查看：

```bash
tensorboard --logdir outputs
```

### 6.1 TensorBoard 使用说明

1. **启动 TensorBoard**

```bash
tensorboard --logdir outputs --port 6006
```

2. **浏览器打开**

- 本机：`http://127.0.0.1:6006`
- 若在远程服务器运行，可使用：

```bash
tensorboard --logdir outputs --host 0.0.0.0 --port 6006
```

然后通过 `http://<服务器IP>:6006` 访问（注意安全组/防火墙放通端口）。

3. **指定某个实验目录（推荐）**

```bash
tensorboard --logdir outputs/swinv2_v3_focal_ls_tta/tensorboard --port 6006
```

4. **对比多个实验**

```bash
tensorboard --logdir_spec base:outputs/convnextv2_base_focal_cutmix/tensorboard,v2:outputs/convnextv2_v2_focal_ls_tta/tensorboard,v3:outputs/swinv2_v3_focal_ls_tta/tensorboard --port 6006
```

5. **常看指标（Scalars）**

- `train/loss`
- `val/loss`
- `val/sample_accuracy`
- （`train.py` 还会记录）`val/image_accuracy`

6. **端口占用处理**

若 6006 被占用，改用其他端口：

```bash
tensorboard --logdir outputs --port 16006
```

---

## 7. 已有报告

- 数据构建报告：`Data_Report.md`
- EDA 报告：`EDA_Report.md`
- 模型实验报告：`Model_Report.md`
- 提示词沉淀：`prompts/`
- 数据分析明细：`data/analysis_report.md`
- 盲审错题映射：`outputs/error_analysis/error_mapping.csv`

---

## 8. 常见问题

1. **找不到图片路径 / 训练样本为 0**
   - 检查 `data/metadata_split.csv` 是否存在；
   - 检查路径列（`dst_path/target_rel_path/source_path/src_path`）是否可访问。

2. **DDP 启动报 NCCL 错误**
   - 先用单卡排查：`--nproc_per_node=1`；
   - 确认 CUDA 与驱动匹配。

3. **SwinV2 权重下载失败（Connection reset / HF 超时）**
   - 先设置代理后再启动训练：`source /home/qinggele/cmd/proxy.sh on`；
   - 或设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`；
   - 可先单独预下载模型再启动多卡训练。

4. **EDA 图像中文仍显示异常**
   - 安装 `fonts-noto-cjk` 后重新运行 EDA。

5. **训练结束后在 final eval 卡住（all_gather timeout）**
   - 更新到当前版本的 `train_v3.py`；
   - 该问题由“仅 rank0 进入最终评估”引起，现版本已改为所有 rank 共同执行最终 `validate`，仅 rank0 负责写报告。

6. **`rescue_eval.py` 评估时报 checkpoint / 模型不匹配**
   - 检查是否传入了正确的 `--exp_name`；
   - 当前脚本会根据实验名自动选择 `convnextv2_base` 或 `swinv2_base...`；
   - 例如 `swinv2_v3_focal_ls_tta` 不能用 `convnextv2` 模型去加载。

7. **`export_errors.py` 没有导出任何错题**
   - 先确认加载的是预期 checkpoint，而不是其他实验目录下的权重；
   - 检查 `data/metadata_split.csv` 中是否存在 `val` 切分样本；
   - 若验证集准确率本身较高，错题数量少是正常现象。

8. **盲审目录中混入了上一次导出的旧图片**
   - 当前版本会在导出前清理 `outputs/error_analysis/blind_images/` 下的旧文件；
   - 若你手动放入了其他文件，也会被一并清理，建议不要在该目录存放非本次导出内容。

9. **担心盲审文件名泄露标签信息**
   - 当前脚本仅使用递增匿名命名，如 `error_0001.jpg`；
   - 真实标签、预测标签与 `sample_id` 仅保存在内部使用的 `error_mapping.csv` 中。

---

## 9. 提示词建议模板（可复用）

下面模板用于在本项目中向 AI 助手提需求，目标是“少来回、可直接落地”。

### 9.1 EDA 中文乱码修复模板

```text
请修复 EDA 图片中文乱码，要求：
1) 先定位根因（字体缺失、字体被样式覆盖、fallback 到 DejaVu 等）；
2) 在代码层修复（不要只给安装字体命令）；
3) 给出验证步骤（运行命令 + 关键日志检查项）；
4) 同步更新 README 的排查说明。
环境：Linux，conda 环境 balco_env。
```

### 9.2 训练脚本问题定位模板

```text
请排查并修复 train.py / train_v2.py 的训练问题，要求：
1) 先复现并给出最小可复现命令；
2) 定位根因并做最小改动修复；
3) 不改动无关逻辑；
4) 修复后执行一次快速验证并汇报结果。
附加信息：报错日志如下（粘贴完整 traceback）。
```

### 9.3 TensorBoard 使用与对比模板

```text
请补充本项目 TensorBoard 使用说明，要求：
1) 单实验查看命令；
2) 多实验对比命令（logdir_spec）；
3) 远程服务器访问方式；
4) 常看指标含义（train/loss、val/loss、val/sample_accuracy 等）；
5) 端口占用排查。
并直接更新 README。
```

### 9.4 README 文档补全模板

```text
请完善 README，要求结构包含：
环境准备、数据构建、EDA、训练、输出目录、TensorBoard、常见问题。
要求：
1) 命令可直接复制运行；
2) 与当前仓库脚本/路径一致；
3) 不写空泛描述，优先给最短可执行路径。
```

### 9.5 公共模块重构模板

```text
请将重复逻辑抽到公共模块并替换调用，要求：
1) 先识别重复代码位置；
2) 新增公共工具文件；
3) 逐个文件替换并保证行为不变；
4) 最后执行静态检查并汇报改动文件清单。
```
