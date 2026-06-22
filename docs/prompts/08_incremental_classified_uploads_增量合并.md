# 已分类增量图片合并提示词

```text
请帮我把当前项目 uploads 目录中已经按 G、GA、WD1、WD2 分类好的增量图片合并到训练数据中，要求基于当前仓库结构直接落地。

项目背景：
- 项目名称：arate
- 任务：苜蓿草图像等级分类
- 类别：G、GA、WD1、WD2
- 增量图片目录：data/raw/uploads/G、data/raw/uploads/GA、data/raw/uploads/WD1、data/raw/uploads/WD2
- 目标训练目录：data/processed/forage-v1/train/<label>
- 训练索引文件：data/processed/forage-v1/metadata_split.csv
- 当前训练脚本通过 metadata_split.csv 读取数据，不直接扫描 data 目录。

要求：
1. 先检查 data/raw/uploads/G|GA|WD1|WD2 当前图片数量和非图片文件数量。
2. 不要直接修改 python -m train.data.build_dataset 的全量重建逻辑，除非明确需要把增量目录纳入每次全量重建。
3. 优先使用或补齐 python -m train.data.merge_classified_uploads。
4. 合并规则：
   - 递归读取增量目录下的图片；
   - 非图片文件忽略；
   - 只写入 data/processed/forage-v1/train/<label>；
   - 保持 data/processed/forage-v1/val 和 data/processed/forage-v1/test 不变；
   - 从 metadata_split.csv 当前最大 sample_id 和 image_id 后继续递增；
   - 每张增量图默认作为独立 sample_id；
   - 合并前备份 metadata_split.csv；
   - 已存在 source_path 时跳过，避免重复合并。
5. 先运行 dry-run 并汇报各类别计划合并数量。
6. dry-run 无误后再执行实际合并。
7. 合并后验证：
   - metadata_split.csv 行数增加是否符合预期；
   - data/processed/forage-v1/train/<label> 文件数是否增加；
   - 再次运行 dry-run 应显示 0 张待合并；
   - 单元测试通过。
8. 同步更新 README 或 docs/data.md 中的数据处理说明。

请直接在当前仓库内修改文件并执行验证，最后汇报改动文件、执行命令和验证结果。
```
