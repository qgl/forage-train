# Model Report（模型实验报告）

更新时间：2026-04-14
项目：arate（苜蓿草等级分类，4 类：G / GA / WD1 / WD2）

---

## 1. 实验概览

| 实验名 | 脚本 | Backbone | 训练状态 | 最佳权重 | 评估报告 |
|---|---|---|---|---|---|
| convnextv2_base_focal_cutmix | train.py | ConvNeXtV2-Base | 已完成训练 | ✅ | ⚠️ 未发现 `evaluation_report.txt` |
| convnextv2_v2_focal_ls_tta | train_v2.py | ConvNeXtV2-Base | 已完成训练 | ✅ | ⚠️ 未发现 `evaluation_report.txt` |
| swinv2_v3_focal_ls_tta | train_v3.py | SwinV2-Base | 已完成训练与评估 | ✅ | ✅ |

说明：
- 上表基于 `outputs/*` 目录当前产物统计。
- 若需补全 ConvNeXt 两组实验的统一评估，可使用 `rescue_eval.py` 对各自 best checkpoint 重新导出报告。

---

## 2. V3（SwinV2）关键结果

结果来源：`outputs/swinv2_v3_focal_ls_tta/reports/evaluation_report.txt`

### 2.1 总体指标

- Accuracy: **0.7866**
- Macro F1: **0.7778**
- Weighted F1: **0.7856**
- 验证样本数（image-level）：**956**

### 2.2 分类别指标

| 类别 | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| G | 0.8067 | 0.7862 | 0.7963 | 276 |
| GA | 0.7765 | 0.8309 | 0.8028 | 414 |
| WD1 | 0.7847 | 0.6726 | 0.7244 | 168 |
| WD2 | 0.7800 | 0.7959 | 0.7879 | 98 |

### 2.3 训练过程观察（日志）

- 在第 50/50 epoch 记录到 `val_sample_acc=0.8008`。
- 当前版本 `train_v3.py` 已修复：
  - HuggingFace 预训练权重多卡并发下载问题（rank0 先下载 + 同步）
  - matplotlib/tkinter 多进程崩溃问题（非 GUI 后端）
  - 训练结束 final eval 阶段 DDP collectives 不一致导致的 NCCL timeout

---

## 3. 结论

- 当前可复现实验中，`swinv2_v3_focal_ls_tta` 已具备完整的训练→评估闭环，指标稳定在 **~0.79 image-level accuracy**，`sample_acc` 达到 **0.8008**。
- 主要短板类别是 **WD1（Recall 0.6726）**，说明该类漏检仍较明显。

---

## 4. 建议的下一步（按优先级）

1. **先补齐基线可比性**：用 `rescue_eval.py` 为 ConvNeXt 两组实验导出同口径 `evaluation_report.txt`。
2. **针对 WD1 召回优化**：
   - 采用类别重采样或 class-balanced loss；
   - 定向增强（颜色/纹理扰动）提升 WD1 可分性。
3. **稳定性与可用性**：在 `train_v3.py` 增加 `--skip_final_eval` 开关，便于长训后快速收敛验证。
4. **报表统一化**：将关键指标（accuracy / macro-f1 / sample-acc）自动写入一个 `metrics_summary.csv`，便于横向比较。

---

## 5. 复现实验命令（当前推荐）

```bash
source /home/qinggele/cmd/proxy.sh on
torchrun --nproc_per_node=2 train_v3.py \
  --metadata_csv data/metadata_split.csv \
  --epochs 50 \
  --batch_size 32 \
  --val_batch_size 8 \
  --grad_accum_steps 2
```

评估（已训练权重）：

```bash
torchrun --nproc_per_node=2 rescue_eval.py \
  --metadata_csv data/metadata_split.csv \
  --batch_size 32 \
  --val_batch_size 8 \
  --grad_accum_steps 2
```
