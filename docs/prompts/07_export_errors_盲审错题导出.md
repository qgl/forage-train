# train.evaluation.export_errors 盲审错题导出提示词

```text
请为本项目编写或检查 `train.evaluation.export_errors`，目标是：加载已训练好的最佳模型，对验证集执行推理，并把所有预测错误的图片导出给业务专家做 Blind Review。

项目上下文：
- 项目路径：~/vs_projects/balcoProjects/forage-train
- 训练脚本：train.training.swinv2_v3
- 导出脚本：train.evaluation.export_errors
- 数据索引：data/processed/forage-v1/metadata_split.csv
- 默认权重：artifacts/experiments/swinv2_v3_focal_ls_tta/checkpoints/best_by_sample_acc.pth
- 当前环境：Linux，conda 环境 balco_env
- 类别：G / GA / WD1 / WD2

请严格满足以下要求：
1. 逻辑复用
   - 尽量直接复用 `train.training.swinv2_v3` 中的 `parse_args`、`CustomAlfalfaDataset`、`build_transforms`、`LABELS`、`IDX_TO_LABEL`；
   - 不要重新写一套容易漂移的数据集或标签映射逻辑；
   - 推理侧保持与 V3 一致的验证预处理，优先复用 FiveCrop TTA。
2. 权重与模型
   - 模型结构固定为 `swinv2_base_window12to24_192to384.ms_in22k_ft_in1k`；
   - checkpoint 使用 `model_state_dict` 键加载；
   - 权重已经去掉 `module.` 前缀，不要重复剥离。
3. 盲审防泄露
   - 错题图片输出到 `artifacts/error_analysis/blind_images/`；
   - 文件名绝对不能出现真实标签、预测标签、sample_id；
   - 文件名格式建议使用 `error_0001.jpg` 这种递增匿名命名。
4. Secret Mapping
   - 在 `artifacts/error_analysis/error_mapping.csv` 中写出映射关系；
   - CSV 至少包含：`blind_filename`, `original_image_path`, `true_label`, `predicted_label`, `sample_id`。
5. 工程要求
   - 单卡单进程即可，不需要 DDP；
   - 给出清晰中文注释；
   - 尽量做最小必要实现，不引入无关复杂度；
   - 修改后做一次快速静态检查。

请重点检查以下风险：
1. FiveCrop 输入 shape 是否被正确还原并做均值融合；
2. `DataLoader(shuffle=False)` 时，推理结果与 `val_dataset.records` 的索引是否一一对应；
3. 导出目录是否会混入上一次运行的旧图片；
4. 图片保存失败时是否有兜底，避免 CSV 和图片数量不一致；
5. 输出日志是否清楚打印：设备、checkpoint 路径、错题数量、输出目录。

工作要求：
1. 先读 `train.training.swinv2_v3` 与当前 `train.evaluation.export_errors`；
2. 优先做最小修改；
3. 修改后检查脚本错误；
4. 汇报时请明确：
   - 是否继续复用了 V3 的验证变换；
   - 错题图片输出目录；
   - 映射表路径；
   - 推荐运行命令。

如果当前脚本已经可用，也请从“盲审防泄露”和“结果可追溯”两个角度再做一轮审查。
```