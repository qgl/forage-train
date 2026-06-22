# train.training.convnext_v1 基线训练提示词

```text
请检查并优化本项目的基线训练脚本 train.training.convnext_v1，要求围绕“能稳定训练、能正常验证、结果可记录”三个目标直接落地。

项目上下文：
- 项目路径：~/vs_projects/balcoProjects/arate
- 数据索引：data/processed/forage-v1/metadata_split.csv
- 基线脚本：train.training.convnext_v1
- 启动方式：torchrun --nproc_per_node=2 --module train.training.convnext_v1 ...

要求：
1. 先阅读 train.training.convnext_v1，概括它当前的模型、损失函数、数据增强、验证流程、输出目录。
2. 检查并修复以下常见问题：
   - DDP 初始化与 barrier 使用是否安全；
   - DataLoader / DistributedSampler 是否正确；
   - 训练与验证指标是否一致；
   - checkpoint 保存逻辑是否可靠；
   - TensorBoard 指标是否齐全；
   - 是否存在路径写死、设备不一致、随机种子缺失等问题。
3. 如果用户提供了报错日志，请先定位根因，再做最小改动修复。
4. 如果没有报错，请给出“最值得优先优化的 3 项改进”，并在代码中落地其中收益最高的一项。
5. 修改后请执行一次快速检查，并汇报：
   - 改动文件
   - 根因/优化点
   - 验证结果
   - 推荐启动命令

约束：
- 不要无关重构；
- 保持现有项目结构不变；
- 优先兼容多卡训练。
```
