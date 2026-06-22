# 苜蓿草等级分类 EDA 报告

## 0. 运行配置
- 随机种子: 42
- HSV 每类采样上限: 200
- 元数据文件: /home/qinggele/vs_projects/balco_projects/forage-train/data/processed/forage-v1/metadata_split.csv
- 修正文件: /home/qinggele/vs_projects/balco_projects/forage-train/data/raw/dumps/corrections.csv

## 1. 图像分辨率与宽高比分析（Task 1）
- 训练集图片总数: 4474
- 成功读取: 4474，读取失败: 0
- 平均宽/高: 721.02 / 1280.11
- 中位宽/高: 720.00 / 1280.00
- 宽高比均值: 0.5636，P5-P95: [0.5625, 0.5625]
- 分辨率散点图: ![](../../artifacts/eda/figures/task1_resolution_scatter.png)
- 宽高比分布图: ![](../../artifacts/eda/figures/task1_aspect_ratio_hist.png)

## 2. 色彩空间分析（Task 2）
- 各类别有效采样数（train split）:
  - G: 200
  - GA: 200
  - WD1: 200
  - WD2: 200
- H 通道曲线: ![](../../artifacts/eda/figures/task2_hue_curve.png)
- S 通道曲线: ![](../../artifacts/eda/figures/task2_saturation_curve.png)
- H 通道分布余弦相似度（越接近 1 说明越重叠）:
  - WD1 vs WD2: 0.9965
  - GA vs WD1: 0.9898
  - GA vs WD2: 0.9760
  - G vs GA: 0.9727
  - G vs WD1: 0.9326
  - G vs WD2: 0.9053

## 3. 样本内一致性可视化（Task 3）
- 随机抽样的 sample_id（每个应含4张图）:
  - sample_id=795, label=G
  - sample_id=490, label=GA
  - sample_id=1147, label=WD1
- 3x4 网格图: ![](../../artifacts/eda/figures/task3_sample_consistency_grid.png)

## 4. 难例与边界噪声前瞻（Task 4）
- 修正前后不一致记录数: 1980
- 修正流向热力图: ![](../../artifacts/eda/figures/task4_correction_confusion_heatmap.png)
- Top 流向（Predicted -> Confirmed）:
  - WD2 -> GA: 964
  - WD2 -> G: 657
  - WD2 -> WD1: 352
  - WD1 -> GA: 4
  - WD1 -> G: 3

## 5. 特征相关性结论（面向建模）
1. 分辨率与宽高比：
   - 当前数据宽高比 P5-P95 为 [0.562, 0.562]，说明绝大多数样本宽高比集中，可优先采用“等比缩放 + 中心裁剪/填充”策略，降低几何形变风险。
2. 颜色特征可分性：
   - H 通道最重叠类别对为 WD1 vs WD2（相似度 0.997），提示这两类在色相上边界接近，建议在模型中加强纹理/结构特征或引入多尺度信息。
3. 边界噪声与难例：
   - 最大修正流向为 WD2 -> GA（964 条），可作为重点难例池用于后续 hard-example mining 与标注复核。
4. 训练策略建议：
   - 结合颜色敏感任务特性，可优先尝试：ColorJitter(谨慎幅度)、类别重加权或 Focal Loss、以及在验证集中重点观察高重叠类别的召回率。