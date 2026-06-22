#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
苜蓿草等级分类数据集 EDA 脚本（中英双语注释版）

作者定位 / Role:
- 资深 CV 算法工程实践脚本
- 面向训练前的数据体检（Data Health Check before model training）

实现任务 / Implemented Tasks:
1) 图像分辨率与宽高比分析（train split）
2) HSV 色彩空间类别分布分析（每类随机采样）
3) Sample 内一致性可视化（3x4 图像网格）
4) corrections 前后流向分析（混淆矩阵热力图）

输出产物 / Outputs:
- eda_outputs/figures/*.png     -> 各类图表
- EDA_Report.md                 -> 中文报告（包含特征相关性结论）

运行方式 / Usage:
    conda activate balco_env
    python scripts/eda_analysis.py
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

try:
    from scripts.plot_utils import configure_matplotlib_fonts
except ModuleNotFoundError:
    from plot_utils import configure_matplotlib_fonts


# =========================
# 全局可视化设置 / Global Plot Settings
# =========================
sns.set_style("whitegrid")
FONT_STACK = configure_matplotlib_fonts()
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class EDAConfig:
    """EDA 配置对象 / Config container for paths and hyper-parameters."""

    project_root: Path
    data_dir: Path
    dumps_dir: Path
    metadata_csv: Path
    corrections_csv: Path
    output_dir: Path
    figures_dir: Path
    random_seed: int = 42
    hsv_sample_per_label: int = 200


def parse_args() -> argparse.Namespace:
    """解析命令行参数 / Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="苜蓿草数据集 EDA 脚本")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="项目根目录，默认自动推断",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--hsv-sample-per-label", type=int, default=200, help="HSV 分析每个类别采样张数")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    """确保目录存在 / Ensure output directory exists."""
    path.mkdir(parents=True, exist_ok=True)


def load_metadata(metadata_csv: Path) -> pd.DataFrame:
    """
    加载 metadata_split.csv 并做字段兼容。

    兼容字段 / Compatible column names:
    - 路径列：dst_path / target_rel_path / source_path / src_path
    - 标签列：label
    - 切分列：split
    - 样本列：sample_id
    """
    if not metadata_csv.exists():
        raise FileNotFoundError(f"未找到 metadata 文件: {metadata_csv}")

    df = pd.read_csv(metadata_csv)

    required = {"split", "label", "sample_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata 缺失必要列: {sorted(missing)}")

    # 统一路径列名为 image_path_abs
    # Unify path column to image_path_abs for downstream image reading.
    path_candidates = ["dst_path", "target_rel_path", "source_path", "src_path"]
    path_col = None
    for col in path_candidates:
        if col in df.columns:
            path_col = col
            break

    if path_col is None:
        raise ValueError(
            "metadata_split.csv 中未找到路径列，期望之一: "
            "dst_path/target_rel_path/source_path/src_path"
        )

    df = df.copy()
    df["path_col_used"] = path_col
    return df


def resolve_image_path(row: pd.Series, project_root: Path) -> Path:
    """
    将 metadata 行里的路径解析成绝对路径。

    解析策略 / Resolve priority:
    1. dst_path / target_rel_path 若为相对路径，则拼 project_root
    2. source_path / src_path 若为绝对路径，直接使用
    3. 若首选列不可读，自动回退其它候选列
    """
    candidates = ["dst_path", "target_rel_path", "source_path", "src_path"]
    for col in candidates:
        if col not in row or pd.isna(row[col]):
            continue
        raw = str(row[col]).strip()
        if not raw:
            continue
        p = Path(raw)
        if p.is_absolute():
            if p.exists():
                return p
        else:
            abs_p = (project_root / p).resolve()
            if abs_p.exists():
                return abs_p

    # 若都不存在，返回基于首个可用列解析的路径（便于日志定位）
    for col in candidates:
        if col in row and not pd.isna(row[col]):
            raw = str(row[col]).strip()
            if not raw:
                continue
            p = Path(raw)
            return p if p.is_absolute() else (project_root / p)

    return Path("")


def safe_read_image_bgr(path: Path) -> Optional[np.ndarray]:
    """
    安全读取图片（BGR）。

    健壮性策略 / Robustness:
    - 文件不存在 -> 返回 None
    - cv2 解码失败 -> 返回 None
    """
    if not path or not path.exists() or not path.is_file():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return img


def task1_resolution_aspect(
    train_df: pd.DataFrame,
    project_root: Path,
    figures_dir: Path,
) -> Dict[str, float]:
    """
    任务1：图像分辨率与宽高比分析（train）。

    返回关键统计值，供报告使用。
    """
    widths: List[int] = []
    heights: List[int] = []
    ratios: List[float] = []
    failed = 0

    # tqdm 进度条用于可视化处理进度
    for _, row in tqdm(train_df.iterrows(), total=len(train_df), desc="[Task1] 提取分辨率"):
        img_path = resolve_image_path(row, project_root)
        img = safe_read_image_bgr(img_path)
        if img is None:
            failed += 1
            continue

        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            failed += 1
            continue

        widths.append(w)
        heights.append(h)
        ratios.append(w / h)

    if len(widths) == 0:
        raise RuntimeError("Task1 无可用图片，无法绘图。")

    # 1) 分辨率散点图
    plt.figure(figsize=(12, 8))
    plt.scatter(widths, heights, s=12, alpha=0.45, c="#2a9d8f", edgecolors="none")
    plt.title("任务1：训练集分辨率散点图 / Resolution Scatter (Train)", fontsize=14)
    plt.xlabel("Width (像素)", fontsize=12)
    plt.ylabel("Height (像素)", fontsize=12)
    plt.tight_layout()
    scatter_path = figures_dir / "task1_resolution_scatter.png"
    plt.savefig(scatter_path, dpi=180)
    plt.close()

    # 2) 宽高比分布直方图
    plt.figure(figsize=(12, 8))
    sns.histplot(ratios, bins=50, kde=True, color="#e76f51")
    plt.title("任务1：宽高比分布 / Aspect Ratio Distribution (Train)", fontsize=14)
    plt.xlabel("Aspect Ratio = Width / Height", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.tight_layout()
    hist_path = figures_dir / "task1_aspect_ratio_hist.png"
    plt.savefig(hist_path, dpi=180)
    plt.close()

    stats = {
        "task1_total_train_images": int(len(train_df)),
        "task1_valid_images": int(len(widths)),
        "task1_failed_images": int(failed),
        "width_mean": float(np.mean(widths)),
        "height_mean": float(np.mean(heights)),
        "width_median": float(np.median(widths)),
        "height_median": float(np.median(heights)),
        "aspect_mean": float(np.mean(ratios)),
        "aspect_p5": float(np.percentile(ratios, 5)),
        "aspect_p95": float(np.percentile(ratios, 95)),
        "task1_scatter_path": str(scatter_path),
        "task1_hist_path": str(hist_path),
    }
    return stats


def _average_hs_hist(paths: List[Path]) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    计算一组图片的 H/S 平均直方图。

    输出 / Output:
    - h_hist_mean: shape=(180,)
    - s_hist_mean: shape=(256,)
    - valid_count: 有效读取图片数

    说明 / Note:
    - OpenCV HSV 中 H 范围为 [0,179]，S 范围为 [0,255]
    - 每张图先归一化到概率分布，再做平均，避免分辨率差异影响
    """
    h_hists = []
    s_hists = []
    valid = 0

    for p in tqdm(paths, desc="[Task2] HSV直方图", leave=False):
        img = safe_read_image_bgr(p)
        if img is None:
            continue

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0]
        s_channel = hsv[:, :, 1]

        h_hist = cv2.calcHist([h_channel], [0], None, [180], [0, 180]).flatten().astype(np.float64)
        s_hist = cv2.calcHist([s_channel], [0], None, [256], [0, 256]).flatten().astype(np.float64)

        if h_hist.sum() > 0:
            h_hist = h_hist / h_hist.sum()
        if s_hist.sum() > 0:
            s_hist = s_hist / s_hist.sum()

        h_hists.append(h_hist)
        s_hists.append(s_hist)
        valid += 1

    if valid == 0:
        return np.zeros(180), np.zeros(256), 0

    return np.mean(np.stack(h_hists, axis=0), axis=0), np.mean(np.stack(s_hists, axis=0), axis=0), valid


def task2_color_space_analysis(
    train_df: pd.DataFrame,
    project_root: Path,
    figures_dir: Path,
    sample_per_label: int,
    seed: int,
) -> Dict[str, object]:
    """
    任务2：按类别进行 HSV 分析。

    步骤 / Steps:
    1) 每类随机采样最多 sample_per_label 张训练图
    2) 计算 H 和 S 的平均直方图
    3) 绘制多类别曲线对比图
    """
    rng = random.Random(seed)

    labels_order = ["G", "GA", "WD1", "WD2"]
    color_map = {
        "G": "#2ca02c",
        "GA": "#1f77b4",
        "WD1": "#ff7f0e",
        "WD2": "#d62728",
    }

    label_to_h = {}
    label_to_s = {}
    label_to_valid_n = {}

    for label in labels_order:
        sub = train_df[train_df["label"] == label].copy()
        if sub.empty:
            label_to_h[label] = np.zeros(180)
            label_to_s[label] = np.zeros(256)
            label_to_valid_n[label] = 0
            continue

        records = sub.to_dict("records")
        rng.shuffle(records)
        selected = records[: min(sample_per_label, len(records))]

        paths = [resolve_image_path(pd.Series(r), project_root) for r in selected]
        h_mean, s_mean, valid_n = _average_hs_hist(paths)

        label_to_h[label] = h_mean
        label_to_s[label] = s_mean
        label_to_valid_n[label] = valid_n

    # 图1：H 通道平均直方图曲线
    plt.figure(figsize=(12, 8))
    x_h = np.arange(180)
    for label in labels_order:
        plt.plot(x_h, label_to_h[label], label=f"{label} (n={label_to_valid_n[label]})", linewidth=2, color=color_map[label])
    plt.title("任务2：H通道平均直方图 / Mean Hue Histogram by Label", fontsize=14)
    plt.xlabel("Hue Bin (0~179)", fontsize=12)
    plt.ylabel("Normalized Frequency", fontsize=12)
    plt.legend(fontsize=11)
    plt.tight_layout()
    h_fig = figures_dir / "task2_hue_curve.png"
    plt.savefig(h_fig, dpi=180)
    plt.close()

    # 图2：S 通道平均直方图曲线
    plt.figure(figsize=(12, 8))
    x_s = np.arange(256)
    for label in labels_order:
        plt.plot(x_s, label_to_s[label], label=f"{label} (n={label_to_valid_n[label]})", linewidth=2, color=color_map[label])
    plt.title("任务2：S通道平均直方图 / Mean Saturation Histogram by Label", fontsize=14)
    plt.xlabel("Saturation Bin (0~255)", fontsize=12)
    plt.ylabel("Normalized Frequency", fontsize=12)
    plt.legend(fontsize=11)
    plt.tight_layout()
    s_fig = figures_dir / "task2_saturation_curve.png"
    plt.savefig(s_fig, dpi=180)
    plt.close()

    # 类间分布相似度（以 H 通道余弦相似度为例）
    # Used in report to discuss feature separability / overlap.
    sim_rows = []
    for i, l1 in enumerate(labels_order):
        for j, l2 in enumerate(labels_order):
            if j <= i:
                continue
            v1 = label_to_h[l1]
            v2 = label_to_h[l2]
            denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
            sim = float(np.dot(v1, v2) / denom) if denom > 0 else 0.0
            sim_rows.append((l1, l2, sim))

    return {
        "label_valid_counts": label_to_valid_n,
        "h_fig": str(h_fig),
        "s_fig": str(s_fig),
        "h_cosine_similarity_pairs": sim_rows,
    }


def task3_sample_level_consistency(
    meta_df: pd.DataFrame,
    project_root: Path,
    figures_dir: Path,
    seed: int,
) -> Dict[str, object]:
    """
    任务3：样本内一致性可视化。

    逻辑 / Logic:
    - 找出恰好有 4 张图的 sample_id
    - 优先覆盖不同 label（若可行）
    - 绘制 3 行 4 列网格，每行一个 sample 的 4 张图
    """
    rng = random.Random(seed)

    # 统计每个 sample 的图片数
    group = meta_df.groupby("sample_id", as_index=False).agg(
        n_images=("sample_id", "size"),
        label=("label", "first"),
    )

    complete_samples = group[group["n_images"] == 4].copy()

    if complete_samples.empty:
        return {
            "selected_samples": [],
            "grid_fig": "",
            "note": "没有找到包含完整4张图片的样本",
        }

    # 尝试覆盖不同等级 / Try to cover different labels first
    selected_ids: List[int] = []
    for label in ["G", "GA", "WD1", "WD2"]:
        cands = complete_samples[complete_samples["label"] == label]["sample_id"].tolist()
        if cands:
            selected_ids.append(rng.choice(cands))
        if len(selected_ids) == 3:
            break

    # 不足 3 个则随机补齐
    if len(selected_ids) < 3:
        remaining = [sid for sid in complete_samples["sample_id"].tolist() if sid not in set(selected_ids)]
        rng.shuffle(remaining)
        selected_ids.extend(remaining[: 3 - len(selected_ids)])

    selected_ids = selected_ids[:3]

    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    if len(selected_ids) < 3:
        # 保险兜底，避免 axes 维度仍是 3x4 但数据不足时报错
        for r in range(3):
            for c in range(4):
                axes[r, c].axis("off")

    selected_rows_info = []

    for r, sample_id in enumerate(selected_ids):
        sub = meta_df[meta_df["sample_id"] == sample_id].copy()

        # 按 image_id 排序（若有）保证同一行展示顺序稳定
        if "image_id" in sub.columns:
            sub = sub.sort_values("image_id")

        label = str(sub["label"].iloc[0]) if not sub.empty else "Unknown"
        selected_rows_info.append({"sample_id": int(sample_id), "label": label})

        # 只取前4张
        sub = sub.head(4)

        for c in range(4):
            ax = axes[r, c]
            ax.axis("off")

            if c >= len(sub):
                continue

            row = sub.iloc[c]
            img_path = resolve_image_path(row, project_root)
            img = safe_read_image_bgr(img_path)
            if img is None:
                ax.set_title(f"读取失败\n{img_path.name}", fontsize=10)
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
            ax.set_title(f"img#{c+1}", fontsize=10)

        # 在每行第一个子图上方标注 sample 与 label
        axes[r, 0].text(
            0.0,
            1.18,
            f"sample_id={sample_id}, label={label}",
            transform=axes[r, 0].transAxes,
            fontsize=12,
            fontweight="bold",
            va="bottom",
        )

    plt.suptitle("任务3：样本内一致性可视化 / Sample-Level Consistency (3x4)", fontsize=16, y=1.02)
    plt.tight_layout()
    grid_fig = figures_dir / "task3_sample_consistency_grid.png"
    plt.savefig(grid_fig, dpi=180, bbox_inches="tight")
    plt.close()

    return {
        "selected_samples": selected_rows_info,
        "grid_fig": str(grid_fig),
        "note": "ok",
    }


def load_corrections_compatible(corrections_csv: Path) -> pd.DataFrame:
    """
    加载 corrections.csv 并兼容列名。

    兼容两种命名：
    - predicted_grade / confirmed_grade（用户描述）
    - original_grade / corrected_grade（当前实际文件）
    """
    if not corrections_csv.exists():
        raise FileNotFoundError(f"未找到 corrections 文件: {corrections_csv}")

    # corrections 使用分号分隔
    df = pd.read_csv(corrections_csv, sep=";")

    # 映射到统一字段
    pred_col = "predicted_grade" if "predicted_grade" in df.columns else None
    conf_col = "confirmed_grade" if "confirmed_grade" in df.columns else None

    if pred_col is None and "original_grade" in df.columns:
        pred_col = "original_grade"
    if conf_col is None and "corrected_grade" in df.columns:
        conf_col = "corrected_grade"

    if pred_col is None or conf_col is None:
        raise ValueError(
            "corrections.csv 缺少必要列，需包含 predicted_grade/confirmed_grade "
            "或 original_grade/corrected_grade"
        )

    out = df.copy()
    out["predicted_grade_u"] = out[pred_col].astype(str)
    out["confirmed_grade_u"] = out[conf_col].astype(str)
    return out


def task4_correction_confusion(
    corrections_df: pd.DataFrame,
    figures_dir: Path,
) -> Dict[str, object]:
    """
    任务4：修正流向分析与热力图。

    输出：
    - 仅保留“修正前后不一致”的记录
    - 绘制 predicted -> confirmed 的流向矩阵（混淆矩阵热力图）
    """
    # 仅保留真实发生修正的行
    mismatch = corrections_df[
        corrections_df["predicted_grade_u"].notna()
        & corrections_df["confirmed_grade_u"].notna()
        & (corrections_df["predicted_grade_u"].str.strip() != corrections_df["confirmed_grade_u"].str.strip())
    ].copy()

    if mismatch.empty:
        # 仍输出一个空图，保持流程完整
        plt.figure(figsize=(12, 8))
        plt.title("任务4：修正流向热力图 / Correction Flow Heatmap (无不一致样本)")
        plt.axis("off")
        fig_path = figures_dir / "task4_correction_confusion_heatmap.png"
        plt.savefig(fig_path, dpi=180)
        plt.close()
        return {
            "mismatch_count": 0,
            "top_flows": [],
            "fig_path": str(fig_path),
        }

    # 类别顺序固定，便于横向比较
    labels = ["G", "GA", "WD1", "WD2"]

    ct = pd.crosstab(
        mismatch["predicted_grade_u"].str.strip(),
        mismatch["confirmed_grade_u"].str.strip(),
        dropna=False,
    )

    # 把常见标签放前面，其它标签（若有）追加在后
    all_rows = list(ct.index)
    all_cols = list(ct.columns)
    row_order = [x for x in labels if x in all_rows] + [x for x in all_rows if x not in labels]
    col_order = [x for x in labels if x in all_cols] + [x for x in all_cols if x not in labels]
    ct = ct.reindex(index=row_order, columns=col_order, fill_value=0)

    plt.figure(figsize=(12, 8))
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlOrRd", cbar=True)
    plt.title("任务4：修正前后流向热力图 / Correction Flow (Predicted -> Confirmed)", fontsize=14)
    plt.xlabel("Confirmed Grade（修正后）", fontsize=12)
    plt.ylabel("Predicted Grade（修正前）", fontsize=12)
    plt.tight_layout()
    fig_path = figures_dir / "task4_correction_confusion_heatmap.png"
    plt.savefig(fig_path, dpi=180)
    plt.close()

    flow_df = (
        mismatch.groupby(["predicted_grade_u", "confirmed_grade_u"], as_index=False)
        .size()
        .sort_values("size", ascending=False)
    )

    top_flows = flow_df.head(10).to_dict("records")

    return {
        "mismatch_count": int(len(mismatch)),
        "top_flows": top_flows,
        "fig_path": str(fig_path),
        "confusion_table": ct,
    }


def build_report_md(
    report_path: Path,
    cfg: EDAConfig,
    task1_stats: Dict[str, float],
    task2_stats: Dict[str, object],
    task3_stats: Dict[str, object],
    task4_stats: Dict[str, object],
) -> None:
    """
    自动生成中文 EDA 报告（包含特征相关性结论）。

    说明 / Note:
    - 报告偏向“训练前决策支持”：输入尺寸策略、颜色特征有效性、样本一致性、边界噪声
    """
    lines: List[str] = []
    rel = lambda p: str(Path(p).resolve().relative_to(cfg.project_root)) if p else ""

    lines.append("# 苜蓿草等级分类 EDA 报告")
    lines.append("")
    lines.append("## 0. 运行配置")
    lines.append(f"- 随机种子: {cfg.random_seed}")
    lines.append(f"- HSV 每类采样上限: {cfg.hsv_sample_per_label}")
    lines.append(f"- 元数据文件: {cfg.metadata_csv}")
    lines.append(f"- 修正文件: {cfg.corrections_csv}")
    lines.append("")

    lines.append("## 1. 图像分辨率与宽高比分析（Task 1）")
    lines.append(f"- 训练集图片总数: {task1_stats['task1_total_train_images']}")
    lines.append(f"- 成功读取: {task1_stats['task1_valid_images']}，读取失败: {task1_stats['task1_failed_images']}")
    lines.append(f"- 平均宽/高: {task1_stats['width_mean']:.2f} / {task1_stats['height_mean']:.2f}")
    lines.append(f"- 中位宽/高: {task1_stats['width_median']:.2f} / {task1_stats['height_median']:.2f}")
    lines.append(f"- 宽高比均值: {task1_stats['aspect_mean']:.4f}，P5-P95: [{task1_stats['aspect_p5']:.4f}, {task1_stats['aspect_p95']:.4f}]")
    lines.append(f"- 分辨率散点图: ![]({rel(task1_stats['task1_scatter_path'])})")
    lines.append(f"- 宽高比分布图: ![]({rel(task1_stats['task1_hist_path'])})")
    lines.append("")

    lines.append("## 2. 色彩空间分析（Task 2）")
    lines.append("- 各类别有效采样数（train split）:")
    for k, v in task2_stats["label_valid_counts"].items():
        lines.append(f"  - {k}: {v}")
    lines.append(f"- H 通道曲线: ![]({rel(task2_stats['h_fig'])})")
    lines.append(f"- S 通道曲线: ![]({rel(task2_stats['s_fig'])})")

    sim_pairs = task2_stats.get("h_cosine_similarity_pairs", [])
    if sim_pairs:
        lines.append("- H 通道分布余弦相似度（越接近 1 说明越重叠）:")
        for l1, l2, sim in sorted(sim_pairs, key=lambda x: x[2], reverse=True):
            lines.append(f"  - {l1} vs {l2}: {sim:.4f}")
    lines.append("")

    lines.append("## 3. 样本内一致性可视化（Task 3）")
    if task3_stats.get("selected_samples"):
        lines.append("- 随机抽样的 sample_id（每个应含4张图）:")
        for item in task3_stats["selected_samples"]:
            lines.append(f"  - sample_id={item['sample_id']}, label={item['label']}")
        lines.append(f"- 3x4 网格图: ![]({rel(task3_stats['grid_fig'])})")
    else:
        lines.append(f"- 未生成网格图，原因: {task3_stats.get('note', '未知')}" )
    lines.append("")

    lines.append("## 4. 难例与边界噪声前瞻（Task 4）")
    lines.append(f"- 修正前后不一致记录数: {task4_stats.get('mismatch_count', 0)}")
    lines.append(f"- 修正流向热力图: ![]({rel(task4_stats.get('fig_path', ''))})")

    top_flows = task4_stats.get("top_flows", [])
    if top_flows:
        lines.append("- Top 流向（Predicted -> Confirmed）:")
        for row in top_flows[:10]:
            lines.append(
                f"  - {row['predicted_grade_u']} -> {row['confirmed_grade_u']}: {row['size']}"
            )
    lines.append("")

    # ======= 特征相关性结论（必交）=======
    lines.append("## 5. 特征相关性结论（面向建模）")
    lines.append("1. 分辨率与宽高比：")
    lines.append(
        f"   - 当前数据宽高比 P5-P95 为 [{task1_stats['aspect_p5']:.3f}, {task1_stats['aspect_p95']:.3f}]，"
        "说明绝大多数样本宽高比集中，可优先采用“等比缩放 + 中心裁剪/填充”策略，"
        "降低几何形变风险。"
    )

    if sim_pairs:
        highest = sorted(sim_pairs, key=lambda x: x[2], reverse=True)[0]
        lines.append("2. 颜色特征可分性：")
        lines.append(
            f"   - H 通道最重叠类别对为 {highest[0]} vs {highest[1]}（相似度 {highest[2]:.3f}），"
            "提示这两类在色相上边界接近，建议在模型中加强纹理/结构特征或引入多尺度信息。"
        )

    if top_flows:
        top1 = top_flows[0]
        lines.append("3. 边界噪声与难例：")
        lines.append(
            f"   - 最大修正流向为 {top1['predicted_grade_u']} -> {top1['confirmed_grade_u']}（{top1['size']} 条），"
            "可作为重点难例池用于后续 hard-example mining 与标注复核。"
        )

    lines.append("4. 训练策略建议：")
    lines.append(
        "   - 结合颜色敏感任务特性，可优先尝试：ColorJitter(谨慎幅度)、类别重加权或 Focal Loss、"
        "以及在验证集中重点观察高重叠类别的召回率。"
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """脚本主入口 / Main entry."""
    args = parse_args()

    print(f"[Font] Matplotlib 字体候选: {FONT_STACK}")

    project_root = args.project_root.resolve()
    data_dir = project_root / "data"
    dumps_dir = project_root / "dumps"

    cfg = EDAConfig(
        project_root=project_root,
        data_dir=data_dir,
        dumps_dir=dumps_dir,
        metadata_csv=data_dir / "metadata_split.csv",
        corrections_csv=dumps_dir / "corrections.csv",
        output_dir=project_root / "eda_outputs",
        figures_dir=project_root / "eda_outputs" / "figures",
        random_seed=args.seed,
        hsv_sample_per_label=args.hsv_sample_per_label,
    )

    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.figures_dir)

    # 读取 metadata
    meta_df = load_metadata(cfg.metadata_csv)

    # train split for Task1/Task2
    train_df = meta_df[meta_df["split"].astype(str).str.lower() == "train"].copy()
    if train_df.empty:
        raise RuntimeError("metadata_split.csv 中未找到 train split 数据。")

    # ===== 执行四项任务 =====
    task1_stats = task1_resolution_aspect(train_df, cfg.project_root, cfg.figures_dir)
    task2_stats = task2_color_space_analysis(
        train_df,
        cfg.project_root,
        cfg.figures_dir,
        sample_per_label=cfg.hsv_sample_per_label,
        seed=cfg.random_seed,
    )
    task3_stats = task3_sample_level_consistency(meta_df, cfg.project_root, cfg.figures_dir, seed=cfg.random_seed)

    corrections_df = load_corrections_compatible(cfg.corrections_csv)
    task4_stats = task4_correction_confusion(corrections_df, cfg.figures_dir)

    # 生成 Markdown 报告
    report_path = cfg.project_root / "EDA_Report.md"
    build_report_md(report_path, cfg, task1_stats, task2_stats, task3_stats, task4_stats)

    print("=" * 72)
    print("EDA 执行完成")
    print("=" * 72)
    print(f"- 图表输出目录: {cfg.figures_dir}")
    print(f"- 报告文件: {report_path}")
    print(f"- Task1 有效/失败: {task1_stats['task1_valid_images']} / {task1_stats['task1_failed_images']}")
    print(f"- Task4 不一致修正数: {task4_stats.get('mismatch_count', 0)}")


if __name__ == "__main__":
    main()
