# train.training.convnext_v2 增强训练提示词

```text
请排查并优化本项目的 train.training.convnext_v2，目标是让增强版训练流程稳定、指标可信、评估闭环完整。

项目上下文：
- 项目路径：~/vs_projects/balcoProjects/arate
- 数据索引：data/processed/forage-v1/metadata_split.csv
- 训练脚本：train.training.convnext_v2
- V2 特性：RandomCrop、FiveCrop TTA、Label Smoothing、Focal Loss、终局评估报告

要求：
1. 先阅读 train.training.convnext_v2，确认：
   - 模型 backbone
   - 数据增强与验证 TTA 流程
   - loss 与 scheduler
   - sample-level / image-level 指标实现
   - reports 输出逻辑
2. 重点检查以下问题：
   - TTA 后 logits 聚合是否正确；
   - sample_id 聚合逻辑是否正确；
   - 多卡 gather/all_gather_object 是否可能死锁；
   - matplotlib / TensorBoard 是否可能在多进程下出错；
   - 训练结束后的最终评估是否所有 rank 都参与。
3. 若发现 bug，请直接修复，并用最小修改方式保证行为清晰。
4. 若没有 bug，请给出 2~3 个最值得继续演进到 V3 的方向。
5. 最终请输出：
   - 改动清单
   - 关键风险点
   - 推荐训练命令
   - 推荐评估命令

附加要求：
- 如果报错涉及 NCCL / DDP / all_gather，请重点检查 collectives 是否在所有 rank 上顺序一致。
- 如果报错涉及图像可视化，请检查是否误用了 GUI backend。
```
