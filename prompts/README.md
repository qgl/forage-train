# 提示词目录

本目录用于沉淀本项目可复用的 AI 提示词，按任务阶段拆分，目标是：
- 少来回
- 可直接执行
- 与当前仓库结构一致
- 产出可落地的代码、文档或排查结果

## 文件说明

- `01_训练数据整理.md`：数据清洗、重建目录、生成 `metadata_split.csv`
- `02_EDA分析.md`：EDA 图表、类别分布、样本质量、中文字体与报告输出
- `03_train.py_基线训练.md`：基础 ConvNeXtV2 训练
- `04_train_v2_增强训练.md`：V2 训练（Focal Loss、Label Smoothing、TTA）
- `05_train_v3_SwinV2训练.md`：V3 训练（SwinV2、多卡、HF 权重、final eval）
- `06_rescue_eval_评估补救.md`：独立评估、checkpoint 重跑、模型结构自动匹配
- `07_export_errors_盲审错题导出.md`：导出验证集错题图片、生成盲审匿名文件与映射表

## 使用建议

1. 先把对应文件全文复制给 AI 助手。
2. 再追加你的具体上下文：报错日志、目标指标、当前命令、运行环境。
3. 如果要让助手直接改代码，建议额外补一句：

```text
请直接在当前仓库内修改文件，并在修改后做一次快速检查。
```

## 推荐补充上下文

```text
环境：Linux，Python/conda 环境 balco_env。
项目路径：~/vs_projects/balcoProjects/forage-train
数据文件：data/metadata_split.csv
当前使用：torchrun --nproc_per_node=2 ...
```

## 新增场景建议

- 当你需要把验证集错题交给业务专家做盲审时，优先使用 `07_export_errors_盲审错题导出.md`
- 该类需求的关键约束通常包括：
	- 文件名不能泄露 `true_label` 或 `predicted_label`
	- 必须同步生成内部可回查的 `error_mapping.csv`
	- 推理逻辑要尽量复用训练脚本，避免数据变换漂移
