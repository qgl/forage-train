# train.training.swinv2_v3 SwinV2 训练提示词

```text
请作为本项目的高级训练调试助手，排查并优化 train.training.swinv2_v3。目标是：SwinV2 多卡训练稳定、预训练权重加载可靠、最终评估不死锁、报告可正常生成。

项目上下文：
- 项目路径：~/vs_projects/balcoProjects/arate
- 训练脚本：train.training.swinv2_v3
- 数据索引：data/processed/forage-v1/metadata_split.csv
- 推荐启动命令：
  torchrun --nproc_per_node=2 --module train.training.swinv2_v3 --metadata_csv data/processed/forage-v1/metadata_split.csv --epochs 50 --batch_size 32 --val_batch_size 8 --grad_accum_steps 2
- 当前环境：Linux，CUDA，多卡 DDP
- 代理脚本：/home/qinggele/cmd/proxy.sh

请重点关注以下问题：
1. Hugging Face / timm 预训练权重下载
   - 多卡并发下载是否会冲突；
   - 是否需要仅 rank0 下载、其他 rank 等待；
   - 代理或镜像未设置时如何给出更稳妥的处理。
2. DDP 与 collectives
   - barrier 的 device 使用是否规范；
   - all_gather_object 是否所有 rank 都会进入；
   - final eval 阶段是否只有 rank0 在跑验证而导致死锁。
3. 可视化与日志
   - matplotlib 是否强制使用非 GUI backend；
   - TensorBoard 是否只在 rank0 写入；
   - reports 输出是否只在 rank0 生成。
4. 训练策略
   - SwinV2 的输入尺寸与窗口约束是否匹配；
   - warmup + cosine 是否设置合理；
   - grad accumulation、batch size、learning rate 是否协调。

工作要求：
1. 先读代码和报错日志，再定位根因，不要凭经验盲改。
2. 只做必要修改，避免大规模重构。
3. 修改后请做一次快速检查。
4. 最终汇报时请明确：
   - 根因是什么；
   - 改了哪些文件；
   - 为什么这样改；
   - 现在建议如何启动训练。

如果没有报错，也请从“稳定性”和“可复现性”角度给出最值得优先落实的改进项。
```
