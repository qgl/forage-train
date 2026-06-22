# train.evaluation.rescue_eval 评估补救提示词

```text
请检查并优化本项目的 train.evaluation.rescue_eval，目标是：训练完成后能够稳定重跑验证集评估，正确加载 checkpoint，重新生成 evaluation_report.txt、ROC 和 PR 图。

项目上下文：
- 项目路径：~/vs_projects/balcoProjects/arate
- 评估脚本：train.evaluation.rescue_eval
- 数据索引：data/processed/forage-v1/metadata_split.csv
- 训练产物目录：artifacts/experiments/<exp_name>/checkpoints/best_by_sample_acc.pth
- 当前环境：Linux，CUDA，多卡 DDP

常用命令示例：
1. 评估 ConvNeXtV2 基线：
   torchrun --nproc_per_node=2 --module train.evaluation.rescue_eval --metadata_csv data/processed/forage-v1/metadata_split.csv --batch_size 32 --val_batch_size 8 --grad_accum_steps 2 --exp_name convnextv2_base_focal_cutmix
2. 评估 ConvNeXtV2 V2：
   torchrun --nproc_per_node=2 --module train.evaluation.rescue_eval --metadata_csv data/processed/forage-v1/metadata_split.csv --batch_size 32 --val_batch_size 8 --grad_accum_steps 2 --exp_name convnextv2_v2_focal_ls_tta
3. 评估 SwinV2 V3：
   torchrun --nproc_per_node=2 --module train.evaluation.rescue_eval --metadata_csv data/processed/forage-v1/metadata_split.csv --batch_size 32 --val_batch_size 8 --grad_accum_steps 2 --exp_name swinv2_v3_focal_ls_tta

请重点检查以下问题：
1. checkpoint 与模型结构是否匹配
   - 是否根据 `--exp_name` 自动选择正确 backbone；
   - 是否会出现 `convnextv2` 模型去加载 `swinv2` 权重的情况；
   - 如果实验名无法识别，是否能给出明确错误。
2. DDP collectives 是否对齐
   - 所有 rank 是否都会进入 `validate()`；
   - 是否存在 only-rank0 进入 `all_gather_object` 的死锁风险；
   - barrier 是否使用了正确 device。
3. 输出与目录
   - `best_by_sample_acc.pth` 是否存在；
   - 报告是否写回 `artifacts/experiments/<exp_name>/reports/`；
   - 日志是否清楚打印当前实验名、模型名、checkpoint 路径。
4. 行为一致性
   - 是否尽量复用 `train.training.swinv2_v3` 中的数据增强、验证、报告逻辑；
   - 是否避免复制粘贴出多套不一致的评估实现。

工作要求：
1. 先读代码与报错日志，再定位根因。
2. 做最小必要修改，不改无关文件。
3. 修改后做一次快速检查。
4. 汇报时请明确：
   - 根因；
   - 改动文件；
   - 推荐评估命令；
   - 是否还存在前置条件（例如需要正确 `--exp_name`）。

如果没有报错，也请从“可维护性”和“防误用”角度，提出最值得优先补强的点。
```
