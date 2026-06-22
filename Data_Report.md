# 苜蓿草等级分类训练数据集构建说明

本项目用于把原始采集图片与等级数据整理为可直接用于模型训练的 Kaggle ImageFolder 风格数据集。

> 当前文档对应一次已执行构建结果（`seed=42`，`train/val/test=0.7/0.15/0.15`）。

---

## 1. 数据来源

- `uploads/`：原始图片目录，按 `sample_<id>` 分文件夹，每个样本 1~4 张图片。
- `dumps/samples.csv`：样本主表（**等级标签以此表为准**）。
- `dumps/images.csv`：图片明细表（图片与 sample 的映射）。
- `dumps/corrections.csv`：等级修正记录（本次只用于分析，不覆盖标签）。

---

## 2. 业务规则（严格执行）

1. **过滤规则**：不使用 `farm_pin` 以 `JJ` 开头的样本。
2. **标签规则**（基于 `samples.csv`）：
   - `final_grade = confirmed_grade`（若不为空）
   - 否则使用 `predicted_grade`
3. **切分规则**：按 `sample` 级别分层切分到 `train/val/test`，避免同一 sample 多张图片泄漏到不同集合。
4. **切分比例**：`0.7 / 0.15 / 0.15`
5. **随机种子**：`42`

---

## 3. 三个 CSV 分析结果（本次构建）

### 3.1 总体规模

- `samples.csv` 行数：`2366`
- `images.csv` 行数：`9314`
- `corrections.csv` 行数：`1982`
- 有图片的样本数：`2366`
- 无图片的样本数：`0`
- 在 `corrections.csv` 中出现过的样本数：`1971`

### 3.2 过滤后有效数据

- 过滤 `farm_pin` 以 `JJ` 开头、并去除空标签后，候选样本：`1632`
- 有效样本（至少有一张可用图片）：`1632`
- 最终有效图片：`6388`
- 排除记录总数：`734`（详见 `data/excluded_records.csv`）

### 3.3 标签分布

- 按 sample：
  - `G: 469`
  - `GA: 698`
  - `WD1: 295`
  - `WD2: 170`
- 按 image：
  - `G: 1838`
  - `GA: 2740`
  - `WD1: 1152`
  - `WD2: 658`

### 3.4 切分结果

- 按 sample：
  - `train: 1142`
  - `val: 246`
  - `test: 244`
- 按 image：
  - `train: 4474`
  - `val: 956`
  - `test: 958`

---

## 4. 产出目录结构

```text
data/
  train/
    G/
    GA/
    WD1/
    WD2/
  val/
    G/
    GA/
    WD1/
    WD2/
  test/
    G/
    GA/
    WD1/
    WD2/
  metadata_split.csv
  excluded_records.csv
  analysis_report.md
```

说明：
- `metadata_split.csv`：每张图对应的 split、label、sample_id、源路径、目标路径。
- `excluded_records.csv`：被排除的样本/图片及原因（例如 `farm_pin_JJ`、缺失图片等）。
- `analysis_report.md`：完整分析报告（与终端输出一致）。

---

## 5. 运行环境与执行方式

### 5.1 环境

```bash
conda activate balco_env
```

> 脚本依赖：`python`、`pandas`。

### 5.2 一键构建

在项目根目录执行：

```bash
python scripts/build_kaggle_dataset.py --clean-output
```

参数说明：

- `--clean-output`：构建前清空 `data/`，保证可重复结果。
- `--train-ratio` / `--val-ratio` / `--test-ratio`：可自定义切分比例（总和必须为 1）。
- `--seed`：随机种子，控制切分复现性。

示例：

```bash
python scripts/build_kaggle_dataset.py --clean-output --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 --seed 42
```

---

## 6. 关键脚本说明

- 脚本路径：`scripts/build_kaggle_dataset.py`
- 特点：
  - Python 代码含详细中文注解。
  - 分析过程可见（终端摘要 + `data/analysis_report.md`）。
  - 严格执行 `farm_pin` 的 `JJ` 过滤规则。
  - 以 `samples.csv` 为标签主依据，不被 `corrections.csv` 覆盖。

---

## 7. 复核建议（可选）

可在训练前先快速检查：

1. 各类别图片数量是否与预期一致（尤其 `WD2` 相对较少）。
2. `excluded_records.csv` 中排除原因是否符合业务逻辑。
3. 随机抽查 `metadata_split.csv` 中源图与目标目录标签是否一致。
