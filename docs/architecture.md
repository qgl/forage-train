# Architecture

项目按“代码、数据、产物、文档”四类资产分层。

```text
forage-train/
  src/train/
    data/          # 构建 processed dataset，合并已分类增量图片
    training/      # 训练入口：ConvNeXt V1/V2、SwinV2 V3
    evaluation/    # checkpoint 重评估、错题盲审导出
    analysis/      # EDA
    utils/         # 跨模块工具
  data/
    raw/           # 原始输入：dumps 表、uploads 图片
    processed/     # 可直接训练的数据集版本
  artifacts/
    experiments/   # checkpoint、TensorBoard、实验报告
    eda/           # EDA 图表
    error_analysis/# 盲审错题导出
  docs/
    setup.md       # 环境搭建、依赖安装、CUDA 验证
    data.md        # 数据来源、构建规则、数据集统计
    commands.md    # 数据、训练、评估、TensorBoard 命令
    troubleshooting.md # 常见问题与处理方式
    reports/       # 分析/实验报告
    prompts/       # 可复制给 AI 助手的任务模板
    handoffs/      # 历史交接记录
  scripts/         # shell 级便捷入口
  tests/           # 自动化测试
```

## Data Flow

```text
data/raw/dumps + data/raw/uploads
  -> train.data.build_dataset
  -> data/processed/forage-v1
  -> train.training.*
  -> artifacts/experiments
  -> train.evaluation.* / train.analysis.*
```

## Boundaries

- `src/train/` 是唯一 Python package；新增 Python 代码优先放这里。
- `data/raw/` 保存原始输入，不直接作为训练读取目标。
- `data/processed/<dataset-version>/` 是训练脚本读取的稳定数据集。
- `artifacts/` 保存可再生成的运行产物，不作为源代码或报告事实源。
- 环境搭建放在 [setup.md](setup.md)；运行命令统一放在 [commands.md](commands.md)。
- 数据说明放在 [data.md](data.md)；分析/实验报告放在 `docs/reports/`。
- 常见问题放在 [troubleshooting.md](troubleshooting.md)，避免 README 堆积排障细节。
