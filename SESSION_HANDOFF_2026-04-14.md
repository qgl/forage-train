# Session Handoff - 2026-04-14

项目：arate  
路径：`/home/qinggele/vs_projects/balcoProjects/arate`  
任务：苜蓿草 4 分类（`G` / `GA` / `WD1` / `WD2`）

---

## 1. 本次会话完成了什么

本次主要完成了 5 类工作：

1. 修复 `train_v3.py` 的多卡训练稳定性问题。
2. 修复 `rescue_eval.py` 的模型结构与 checkpoint 错配问题。
3. 更新项目文档 `README.md`。
4. 新建模型实验报告 `Model_Report.md`。
5. 新建并沉淀 `prompts/` 提示词目录。

---

## 2. 当前关键文件

### 2.1 训练主脚本
- `train_v3.py`
  - 当前是 SwinV2 版本。
  - 默认实验名：`swinv2_v3_focal_ls_tta`
  - 已修复 DDP / HF 权重 / matplotlib / final eval 等问题。

### 2.2 独立评估脚本
- `rescue_eval.py`
  - 用于训练后单独重跑验证集评估。
  - 现已支持根据 `--exp_name` 自动识别模型：
    - 包含 `swinv2` → `swinv2_base_window12to24_192to384.ms_in22k_ft_in1k`
    - 包含 `convnextv2` → `convnextv2_base`

### 2.3 主要文档
- `README.md`
- `Model_Report.md`
- `Data_Report.md`
- `EDA_Report.md`

### 2.4 提示词目录
- `prompts/README.md`
- `prompts/01_训练数据整理.md`
- `prompts/02_EDA分析.md`
- `prompts/03_train.py_基线训练.md`
- `prompts/04_train_v2_增强训练.md`
- `prompts/05_train_v3_SwinV2训练.md`
- `prompts/06_rescue_eval_评估补救.md`

---

## 3. `train_v3.py` 已修复的核心问题

### 3.1 Hugging Face / timm 预训练权重下载问题
之前多卡启动时，多个 rank 会同时拉取 Hugging Face 权重，导致：
- `Connection reset by peer`
- `Cannot send a request, as the client has been closed`

当前处理方式：
- rank0 先创建 SwinV2 预训练模型；
- 其他 rank 等待；
- rank0 下载失败时直接中止，不允许 `pretrained=False` 从零训练；
- 推荐先设置：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

或：

```bash
source /home/qinggele/cmd/proxy.sh on
```

### 3.2 matplotlib / tkinter 多进程崩溃
之前报错：
- `RuntimeError: main thread is not in main loop`
- `Tcl_AsyncDelete: async handler deleted by the wrong thread`

当前处理方式：
- 在 `train_v3.py` 中强制：

```python
import matplotlib
matplotlib.use("Agg")
```

避免使用 GUI backend。

### 3.3 NCCL barrier 警告
之前有：
- `barrier(): using the device under current context`

当前处理方式：
- 增加了 `ddp_barrier(local_rank)`；
- 在 NCCL 下使用：

```python
dist.barrier(device_ids=[local_rank])
```

### 3.4 训练结束后的 final eval 卡死
之前在训练完成后，只有 rank0 进入最终 `validate()`，其他 rank 没进入相同 collective，导致：
- `ALLGATHER timeout`
- `ProcessGroupNCCL watchdog timeout`

当前处理方式：
- 所有 rank 都参与最终 `validate()`；
- 仅 rank0 生成最终报告；
- 最终评估前后都做同步。

---

## 4. `rescue_eval.py` 已修复的核心问题

### 4.1 模型结构与 checkpoint 错配
之前问题：
- `rescue_eval.py` 硬编码构建 `convnextv2_base`；
- 但默认 `--exp_name` 来自 `train_v3.py`，通常是 `swinv2_v3_focal_ls_tta`；
- 导致加载 `SwinV2` 的 checkpoint 到 `ConvNeXtV2` 上，`load_state_dict` 直接报错。

当前处理方式：
- 新增 `build_eval_model(exp_name, ...)`；
- 根据实验名自动推断模型；
- 若无法识别，直接抛出明确错误。

### 4.2 DDP 评估流程对齐
`rescue_eval.py` 当前：
- 所有 rank 都执行 `validate()`；
- rank0 单独写 `reports/`；
- 收尾前使用 `ddp_barrier(local_rank)`。

---

## 5. 当前推荐命令

### 5.1 训练 V3

```bash
source /home/qinggele/cmd/proxy.sh on
export HF_ENDPOINT=https://hf-mirror.com

torchrun --nproc_per_node=2 train_v3.py \
  --metadata_csv data/metadata_split.csv \
  --epochs 50 \
  --batch_size 32 \
  --val_batch_size 8 \
  --grad_accum_steps 2
```

### 5.2 评估 V1

```bash
torchrun --nproc_per_node=2 rescue_eval.py \
  --metadata_csv data/metadata_split.csv \
  --batch_size 32 \
  --val_batch_size 8 \
  --grad_accum_steps 2 \
  --exp_name convnextv2_base_focal_cutmix
```

### 5.3 评估 V2

```bash
torchrun --nproc_per_node=2 rescue_eval.py \
  --metadata_csv data/metadata_split.csv \
  --batch_size 32 \
  --val_batch_size 8 \
  --grad_accum_steps 2 \
  --exp_name convnextv2_v2_focal_ls_tta
```

### 5.4 评估 V3

```bash
torchrun --nproc_per_node=2 rescue_eval.py \
  --metadata_csv data/metadata_split.csv \
  --batch_size 32 \
  --val_batch_size 8 \
  --grad_accum_steps 2 \
  --exp_name swinv2_v3_focal_ls_tta
```

---

## 6. 当前已有实验与产物

### 6.1 已有实验目录
- `outputs/convnextv2_base_focal_cutmix/`
- `outputs/convnextv2_v2_focal_ls_tta/`
- `outputs/swinv2_v3_focal_ls_tta/`

### 6.2 当前已确认存在的权重
- `outputs/convnextv2_base_focal_cutmix/checkpoints/best_by_sample_acc.pth`
- `outputs/convnextv2_v2_focal_ls_tta/checkpoints/best_by_sample_acc.pth`
- `outputs/swinv2_v3_focal_ls_tta/checkpoints/best_by_sample_acc.pth`

### 6.3 当前已确认存在的评估报告
- `outputs/swinv2_v3_focal_ls_tta/reports/evaluation_report.txt`

说明：
- `Model_Report.md` 中记录为：ConvNeXt 两个实验当前未发现统一导出的 `evaluation_report.txt`；
- 可用 `rescue_eval.py` 重新评估并补齐。

---

## 7. 当前最重要结果

来源：`outputs/swinv2_v3_focal_ls_tta/reports/evaluation_report.txt`

### 7.1 V3 总体指标
- Accuracy: `0.7866`
- Macro F1: `0.7778`
- Weighted F1: `0.7856`
- image-level 样本数：`956`

### 7.2 V3 分类别结果
- `G`: P=`0.8067`, R=`0.7862`, F1=`0.7963`
- `GA`: P=`0.7765`, R=`0.8309`, F1=`0.8028`
- `WD1`: P=`0.7847`, R=`0.6726`, F1=`0.7244`
- `WD2`: P=`0.7800`, R=`0.7959`, F1=`0.7879`

### 7.3 训练日志关键点
- 在第 `50/50` epoch 记录到：`val_sample_acc=0.8008`
- 当前主要短板类别是：`WD1`

---

## 8. 当前文档状态

### 8.1 README
`README.md` 已更新，内容包括：
- 环境准备
- 数据构建
- EDA
- `train.py` / `train_v2.py` / `train_v3.py`
- `rescue_eval.py` 独立评估
- TensorBoard
- 常见问题
- prompts 入口

### 8.2 模型报告
`Model_Report.md` 已创建，包含：
- 实验总览
- V3 指标
- 结论
- 下一步建议

### 8.3 提示词目录
`prompts/` 已创建并可直接复用。

---

## 9. 下一步最值得做的事

按优先级建议：

1. 用 `rescue_eval.py` 为 ConvNeXt 两个实验补齐统一评估报告。
2. 更新 `Model_Report.md`，把 3 个实验放在同一口径下对比。
3. 若继续优化 V3，优先针对 `WD1 recall` 做改进：
   - 类别重采样
   - class-balanced loss
   - 针对性增强
4. 给 `train_v3.py` 增加一个：
   - `--skip_final_eval`
   便于长训后先拿到 checkpoint，再单独评估。
5. 可以考虑补一个自动汇总文件，例如：
   - `outputs/metrics_summary.csv`

---

## 10. 若下次换机器继续，优先确认这些前置条件

1. Python 环境是否可用：
   - `torch`
   - `torchvision`
   - `timm`
   - `pandas`
   - `numpy`
   - `matplotlib`
   - `seaborn`
   - `scikit-learn`
   - `tensorboard`

2. 数据是否齐全：
   - `data/metadata_split.csv`
   - `data/train/`
   - `data/val/`
   - `data/test/`

3. 输出目录是否已拷贝：
   - `outputs/*/checkpoints/best_by_sample_acc.pth`

4. 若跑 SwinV2 训练：
   - 配置代理或镜像；
   - 推荐 `HF_ENDPOINT=https://hf-mirror.com`

5. 若跑多卡：
   - CUDA / NCCL 正常；
   - `torchrun --nproc_per_node=2` 可用。

---

## 11. 建议下次继续时优先阅读的文件顺序

1. `SESSION_HANDOFF_2026-04-14.md`（本文件）
2. `README.md`
3. `Model_Report.md`
4. `train_v3.py`
5. `rescue_eval.py`
6. `prompts/README.md`

---

## 12. 备注

当前项目已经从“能跑”推进到“基本可稳定训练、可独立评估、文档可追溯”的状态。  
最关键的经验是：
- SwinV2 多卡训练时，HF 权重下载与 DDP 同步必须格外谨慎；
- 多卡下所有 collectives 必须保证所有 rank 顺序一致；
- 评估脚本必须根据实验名加载正确 backbone，不能硬编码。
