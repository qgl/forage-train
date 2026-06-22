# EDA 分析提示词

```text
请对本项目做一次可落地的 EDA 分析，并直接使用当前仓库内的脚本与路径，不要只输出泛泛分析框架。

项目背景：
- 项目路径：~/vs_projects/balcoProjects/arate
- 数据索引：data/processed/forage-v1/metadata_split.csv
- 现有 EDA 脚本：python -m train.analysis.eda
- 图像输出目录：artifacts/eda/figures
- 报告文件：docs/reports/eda.md

要求：
1. 先检查现有 EDA 代码和已有产物，确认目前已经分析了什么、缺了什么。
2. 补充或修复以下分析内容：
   - 类别分布
   - train/val/test 分布
   - 图像尺寸分布
   - 样本级别统计（如同一个 sample_id 下图片数）
   - 异常样本/坏图识别
   - 可视化图表是否清晰可读
3. Linux 环境下中文字体经常出问题，请确保图标题、坐标轴、图例中的中文可正常显示。
4. 如果现有脚本有问题，请直接修改脚本并说明原因。
5. 输出结果要包括：
   - 更新后的图像文件列表
   - docs/reports/eda.md 的关键结论
   - 数据风险点（类别不平衡、标签噪声、分布偏差等）
   - 对训练的具体建议
6. 修改后请执行一次快速验证，并说明如何复现。

特别要求：
- 不要只做 image-level 统计，尽量补 sample-level 视角。
- 结论要与本项目四分类任务直接相关。
- 若有中文乱码，请在代码层修复，不要只建议安装字体。
```
