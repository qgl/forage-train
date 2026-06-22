# Data

本文件说明 `forage-v1` 数据集的来源、构建规则和当前统计结果。运行命令统一见 [commands.md](commands.md)。

## 数据来源

- 原始样本表：`data/raw/dumps/samples.csv`
- 图片明细表：`data/raw/dumps/images.csv`
- 修正记录表：`data/raw/dumps/corrections.csv`
- 原始图片：`data/raw/uploads/sample_<id>/`
- 已分类增量图片：`data/raw/uploads/G|GA|WD1|WD2/`
- 训练数据集：`data/processed/forage-v1/`

## 构建规则

- 过滤 `farm_pin` 以 `JJ` 开头的样本。
- 标签优先使用 `confirmed_grade`，为空时回退到 `predicted_grade`。
- 基础数据按 sample 级别分层切分，比例为 `train/val/test = 0.7/0.15/0.15`，随机种子 `42`。
- 已分类增量图片只追加到 `train` split，不改动 `val/test`。
- 增量图片没有原始 sample 分组信息时，每张图作为独立 `sample_id`。

## 基础构建统计

- `samples.csv` 行数：`2366`
- `images.csv` 行数：`9314`
- `corrections.csv` 行数：`1982`
- 过滤后候选样本：`1632`
- 有效图片：`6388`
- 排除记录：`734`，详见 `data/processed/forage-v1/excluded_records.csv`

基础标签分布：

| 标签 | sample | image |
|---|---:|---:|
| G | 469 | 1838 |
| GA | 698 | 2740 |
| WD1 | 295 | 1152 |
| WD2 | 170 | 658 |

基础切分结果：

| split | sample | image |
|---|---:|---:|
| train | 1142 | 4474 |
| val | 246 | 956 |
| test | 244 | 958 |

## 增量合并统计

2026-06-22 已将 `data/raw/uploads/G|GA|WD1|WD2` 中的已分类图片追加到训练集。

| 标签 | 增量图片 | 合并后 train 图片 |
|---|---:|---:|
| G | 2840 | 4125 |
| GA | 2314 | 4230 |
| WD1 | 1911 | 2720 |
| WD2 | 2769 | 3233 |

- 增量总数：`9834`
- 合并后 `metadata_split.csv` 行数：`16222`
- `val/test` 未追加增量数据。
- 合并前 metadata 备份：`data/processed/forage-v1/metadata_split.csv.bak_20260622_112801`

## 数据集文件

- `data/processed/forage-v1/metadata_split.csv`
- `data/processed/forage-v1/excluded_records.csv`
- `data/processed/forage-v1/analysis_report.md`
