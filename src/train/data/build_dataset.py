#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
构建苜蓿草图片等级分类训练数据集（Kaggle ImageFolder 风格）

功能概览：
1. 分析 dumps 目录下 3 个 CSV（samples.csv / images.csv / corrections.csv）
2. 按业务规则过滤数据：排除 farm_pin 以 JJ 开头的样本
3. 以 samples.csv 为准生成标签（confirmed_grade 优先，空值回退 predicted_grade）
4. 按 sample 级别进行分层切分（train / val / test），避免同一样本图片泄漏到不同集合
5. 拷贝图片到 data/{train,val,test}/{label}/ 目录
6. 输出元数据、排除清单与分析报告，便于审计与复现

运行示例：
    conda activate balco_env
    python -m train.data.build_dataset
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def require_pandas():
    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("运行数据构建需要安装 pandas：pip install pandas") from exc
    return pd


@dataclass
class BuildConfig:
    """数据集构建配置。"""

    project_root: Path
    dumps_dir: Path
    uploads_dir: Path
    output_dir: Path
    train_ratio: float
    val_ratio: float
    test_ratio: float
    random_seed: int


@dataclass
class SampleRecord:
    """样本基础信息（来自 samples.csv）。"""

    sample_id: int
    farm_pin: str
    predicted_grade: str
    confirmed_grade: str

    @property
    def final_grade(self) -> str:
        """
        计算最终训练标签。

        规则：
        - 优先 confirmed_grade（人工确认）
        - 若 confirmed_grade 为空，则回退 predicted_grade
        - 两者都为空则返回空字符串
        """
        confirmed = (self.confirmed_grade or "").strip()
        predicted = (self.predicted_grade or "").strip()
        return confirmed if confirmed else predicted


@dataclass
class ImageRecord:
    """图片基础信息（来自 images.csv）。"""

    image_id: int
    sample_id: int
    image_filename: str
    image_path_raw: str


@dataclass
class ExcludedRecord:
    """被排除记录，便于审计。"""

    entity_type: str
    entity_id: str
    reason: str
    detail: str


@dataclass
class AssignmentRecord:
    """图片分配记录（输出 metadata_split.csv）。"""

    split: str
    label: str
    sample_id: int
    image_id: int
    source_path: str
    target_rel_path: str


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="构建苜蓿草图片分级训练数据集")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="项目根目录，默认自动推断",
    )
    parser.add_argument("--dumps-dir", type=Path, default=None, help="CSV 数据目录，默认 <project-root>/data/raw/dumps")
    parser.add_argument("--uploads-dir", type=Path, default=None, help="原始图片目录，默认 <project-root>/data/raw/uploads")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录，默认 <project-root>/data/processed/forage-v1",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70, help="训练集比例，默认 0.70")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例，默认 0.15")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="测试集比例，默认 0.15")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="构建前是否清空输出目录（建议启用，保证可重复构建）",
    )
    return parser.parse_args()


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    """校验切分比例总和是否等于 1。"""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if not math.isclose(ratio_sum, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"切分比例之和必须为 1.0，当前为 {ratio_sum:.6f} "
            f"(train={train_ratio}, val={val_ratio}, test={test_ratio})"
        )


def load_samples(samples_csv: Path) -> Dict[int, SampleRecord]:
    """
    读取 samples.csv 并转换为字典（key=sample_id）。

    说明：
    - CSV 使用分号 `;` 分隔，需要显式指定 sep=';'
    - 保留 farm_pin、predicted_grade、confirmed_grade 供后续过滤与标签决策
    """
    pd = require_pandas()
    df = pd.read_csv(samples_csv, sep=";", dtype={"id": "Int64", "farm_pin": "string", "predicted_grade": "string", "confirmed_grade": "string"})

    required_columns = {"id", "farm_pin", "predicted_grade", "confirmed_grade"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"samples.csv 缺少必要字段: {sorted(missing)}")

    records: Dict[int, SampleRecord] = {}
    for row in df.itertuples(index=False):
        if pd.isna(row.id):
            continue
        sample_id = int(row.id)
        records[sample_id] = SampleRecord(
            sample_id=sample_id,
            farm_pin="" if pd.isna(row.farm_pin) else str(row.farm_pin),
            predicted_grade="" if pd.isna(row.predicted_grade) else str(row.predicted_grade),
            confirmed_grade="" if pd.isna(row.confirmed_grade) else str(row.confirmed_grade),
        )
    return records


def load_images(images_csv: Path) -> List[ImageRecord]:
    """
    读取 images.csv。

    说明：
    - image_path 是应用内路径（例如 /app/uploads/sample_89/xxx.jpg）
    - 实际文件位于本地 uploads/sample_<id>/ 下
    """
    pd = require_pandas()
    df = pd.read_csv(
        images_csv,
        sep=";",
        dtype={"id": "Int64", "sample_id": "Int64", "image_filename": "string", "image_path": "string"},
    )

    required_columns = {"id", "sample_id", "image_filename", "image_path"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"images.csv 缺少必要字段: {sorted(missing)}")

    records: List[ImageRecord] = []
    for row in df.itertuples(index=False):
        if pd.isna(row.id) or pd.isna(row.sample_id):
            continue
        records.append(
            ImageRecord(
                image_id=int(row.id),
                sample_id=int(row.sample_id),
                image_filename="" if pd.isna(row.image_filename) else str(row.image_filename),
                image_path_raw="" if pd.isna(row.image_path) else str(row.image_path),
            )
        )
    return records


def load_corrections(corrections_csv: Path) -> pd.DataFrame:
    """读取 corrections.csv（用于分析，不用于覆盖标签）。"""
    pd = require_pandas()
    return pd.read_csv(corrections_csv, sep=";")


def apportion_counts(total: int, ratios: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """
    把一个类别中的样本数按比例分配到 train/val/test。

    实现细节：
    - 先按 floor(total * ratio) 得到基础值
    - 再按小数部分从大到小分配余数，确保总和精确等于 total
    """
    if total <= 0:
        return 0, 0, 0

    raw = [total * ratios[0], total * ratios[1], total * ratios[2]]
    base = [int(math.floor(v)) for v in raw]
    remainder = total - sum(base)

    frac_order = sorted(
        [(idx, raw[idx] - base[idx]) for idx in range(3)],
        key=lambda item: item[1],
        reverse=True,
    )
    for idx, _ in frac_order[:remainder]:
        base[idx] += 1

    return base[0], base[1], base[2]


def stratified_split_by_sample(
    sample_to_label: Dict[int, str],
    ratios: Tuple[float, float, float],
    seed: int,
) -> Dict[int, str]:
    """
    按 sample 粒度进行分层切分。

    返回：
        {sample_id: split_name}，split_name ∈ {train, val, test}

    关键点：
    - 同一 sample 的多张图片必然落入同一个 split，避免数据泄漏
    - 按标签分层，尽量保持各 split 的类别比例一致
    """
    label_to_samples: Dict[str, List[int]] = defaultdict(list)
    for sample_id, label in sample_to_label.items():
        label_to_samples[label].append(sample_id)

    rng = random.Random(seed)
    assignment: Dict[int, str] = {}

    for label, sample_ids in label_to_samples.items():
        sample_ids = list(sample_ids)
        rng.shuffle(sample_ids)

        n_train, n_val, n_test = apportion_counts(len(sample_ids), ratios)

        # 当某类别样本极少时，允许 val 或 test 为 0，这是现实数据中常见情况。
        # 这样可以保证不会因为强行最小分配而扭曲总体比例。
        train_ids = sample_ids[:n_train]
        val_ids = sample_ids[n_train : n_train + n_val]
        test_ids = sample_ids[n_train + n_val : n_train + n_val + n_test]

        for sample_id in train_ids:
            assignment[sample_id] = "train"
        for sample_id in val_ids:
            assignment[sample_id] = "val"
        for sample_id in test_ids:
            assignment[sample_id] = "test"

    return assignment


def ensure_clean_dir(path: Path, clean: bool) -> None:
    """确保目录可用；当 clean=True 时先删除后重建。"""
    if clean and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def resolve_local_image_path(uploads_dir: Path, img: ImageRecord) -> Path:
    """
    解析图片本地路径。

    优先使用 uploads/sample_<sample_id>/<image_filename>。
    如果 image_filename 为空，则尝试从 image_path_raw 的最后一段提取文件名。
    """
    filename = (img.image_filename or "").strip()
    if not filename:
        filename = Path(str(img.image_path_raw)).name
    return uploads_dir / f"sample_{img.sample_id}" / filename


def write_csv(path: Path, rows: Iterable[dict], fieldnames: List[str]) -> None:
    """写出 CSV，统一使用 UTF-8 与逗号分隔。"""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_dataset(config: BuildConfig, clean_output: bool = True) -> dict:
    """
    主流程：分析 + 过滤 + 切分 + 拷贝 + 输出报告。

    返回字典用于终端打印摘要。
    """
    samples_csv = config.dumps_dir / "samples.csv"
    images_csv = config.dumps_dir / "images.csv"
    corrections_csv = config.dumps_dir / "corrections.csv"

    if not samples_csv.exists() or not images_csv.exists() or not corrections_csv.exists():
        raise FileNotFoundError("dumps 目录下缺少 samples.csv / images.csv / corrections.csv")

    samples = load_samples(samples_csv)
    images = load_images(images_csv)
    corrections_df = load_corrections(corrections_csv)

    # ========== 1) 基础分析（3个CSV） ==========
    sample_count_total = len(samples)
    image_count_total = len(images)
    correction_count_total = len(corrections_df)

    images_per_sample = Counter(img.sample_id for img in images)

    # ========== 2) 过滤与标签确定 ==========
    excluded: List[ExcludedRecord] = []
    eligible_sample_to_label: Dict[int, str] = {}

    for sample_id, sample in samples.items():
        farm_pin = (sample.farm_pin or "").strip()
        if farm_pin.upper().startswith("JJ"):
            excluded.append(
                ExcludedRecord(
                    entity_type="sample",
                    entity_id=str(sample_id),
                    reason="farm_pin_JJ",
                    detail=f"farm_pin={farm_pin}",
                )
            )
            continue

        final_grade = sample.final_grade.strip()
        if not final_grade:
            excluded.append(
                ExcludedRecord(
                    entity_type="sample",
                    entity_id=str(sample_id),
                    reason="empty_grade",
                    detail="confirmed_grade 与 predicted_grade 均为空",
                )
            )
            continue

        eligible_sample_to_label[sample_id] = final_grade

    # 只保留“过滤后且有标签”的样本对应图片
    eligible_images: List[ImageRecord] = []
    for img in images:
        if img.sample_id not in eligible_sample_to_label:
            continue
        eligible_images.append(img)

    # ========== 3) 检查图片可用性 ==========
    sample_has_valid_image: Dict[int, bool] = defaultdict(bool)
    valid_images: List[ImageRecord] = []

    for img in eligible_images:
        local_path = resolve_local_image_path(config.uploads_dir, img)
        if local_path.exists() and local_path.is_file():
            valid_images.append(img)
            sample_has_valid_image[img.sample_id] = True
        else:
            excluded.append(
                ExcludedRecord(
                    entity_type="image",
                    entity_id=str(img.image_id),
                    reason="missing_image_file",
                    detail=str(local_path),
                )
            )

    # 若某 sample 过滤后无任何有效图片，则将 sample 排除
    valid_sample_to_label: Dict[int, str] = {}
    for sample_id, label in eligible_sample_to_label.items():
        if sample_has_valid_image.get(sample_id, False):
            valid_sample_to_label[sample_id] = label
        else:
            excluded.append(
                ExcludedRecord(
                    entity_type="sample",
                    entity_id=str(sample_id),
                    reason="no_valid_images",
                    detail="该样本无任何可用图片",
                )
            )

    # 有效图片再按“有效样本”过滤一次
    valid_images = [img for img in valid_images if img.sample_id in valid_sample_to_label]

    # ========== 4) sample级分层切分 ==========
    assignment = stratified_split_by_sample(
        sample_to_label=valid_sample_to_label,
        ratios=(config.train_ratio, config.val_ratio, config.test_ratio),
        seed=config.random_seed,
    )

    # ========== 5) 目录构建与图片拷贝 ==========
    ensure_clean_dir(config.output_dir, clean=clean_output)
    for split in ("train", "val", "test"):
        (config.output_dir / split).mkdir(parents=True, exist_ok=True)

    metadata_rows: List[AssignmentRecord] = []

    for img in valid_images:
        split = assignment.get(img.sample_id)
        if split not in {"train", "val", "test"}:
            excluded.append(
                ExcludedRecord(
                    entity_type="image",
                    entity_id=str(img.image_id),
                    reason="split_not_assigned",
                    detail=f"sample_id={img.sample_id}",
                )
            )
            continue

        label = valid_sample_to_label[img.sample_id]
        label_dir = config.output_dir / split / label
        label_dir.mkdir(parents=True, exist_ok=True)

        src = resolve_local_image_path(config.uploads_dir, img)

        # 目标命名加入 sample_id，进一步避免潜在重名覆盖
        target_name = f"sample_{img.sample_id}__{img.image_filename}"
        dst = label_dir / target_name

        shutil.copy2(src, dst)

        metadata_rows.append(
            AssignmentRecord(
                split=split,
                label=label,
                sample_id=img.sample_id,
                image_id=img.image_id,
                source_path=str(src),
                target_rel_path=str(dst.relative_to(config.project_root)),
            )
        )

    # ========== 6) 输出 CSV 报表 ==========
    metadata_csv = config.output_dir / "metadata_split.csv"
    write_csv(
        metadata_csv,
        rows=(
            {
                "split": r.split,
                "label": r.label,
                "sample_id": r.sample_id,
                "image_id": r.image_id,
                "source_path": r.source_path,
                "target_rel_path": r.target_rel_path,
            }
            for r in metadata_rows
        ),
        fieldnames=["split", "label", "sample_id", "image_id", "source_path", "target_rel_path"],
    )

    excluded_csv = config.output_dir / "excluded_records.csv"
    write_csv(
        excluded_csv,
        rows=(
            {
                "entity_type": r.entity_type,
                "entity_id": r.entity_id,
                "reason": r.reason,
                "detail": r.detail,
            }
            for r in excluded
        ),
        fieldnames=["entity_type", "entity_id", "reason", "detail"],
    )

    # ========== 7) 统计汇总 ==========
    sample_split_counter = Counter(assignment.values())
    image_split_counter = Counter(r.split for r in metadata_rows)

    label_sample_counter = Counter(valid_sample_to_label.values())
    label_image_counter = Counter(r.label for r in metadata_rows)

    split_label_image_counter: Dict[str, Counter] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }
    for r in metadata_rows:
        split_label_image_counter[r.split][r.label] += 1

    # corrections 与 samples 的关联情况（仅分析）
    corrections_sample_ids = set(corrections_df["sample_id"].dropna().astype(int).tolist()) if "sample_id" in corrections_df.columns else set()
    samples_with_correction = len(corrections_sample_ids & set(samples.keys()))

    analysis = {
        "csv_overview": {
            "samples_rows": sample_count_total,
            "images_rows": image_count_total,
            "corrections_rows": correction_count_total,
            "samples_with_any_images": sum(1 for sid in samples if images_per_sample.get(sid, 0) > 0),
            "samples_without_images": sum(1 for sid in samples if images_per_sample.get(sid, 0) == 0),
            "samples_with_corrections": samples_with_correction,
        },
        "filtering": {
            "eligible_samples_after_jj_and_label": len(eligible_sample_to_label),
            "valid_samples_with_images": len(valid_sample_to_label),
            "valid_images": len(metadata_rows),
            "excluded_records": len(excluded),
        },
        "split_samples": dict(sample_split_counter),
        "split_images": dict(image_split_counter),
        "label_sample_distribution": dict(label_sample_counter),
        "label_image_distribution": dict(label_image_counter),
        "split_label_image_distribution": {
            split: dict(counter) for split, counter in split_label_image_counter.items()
        },
        "paths": {
            "output_dir": str(config.output_dir),
            "metadata_csv": str(metadata_csv),
            "excluded_csv": str(excluded_csv),
        },
        "config": {
            "train_ratio": config.train_ratio,
            "val_ratio": config.val_ratio,
            "test_ratio": config.test_ratio,
            "random_seed": config.random_seed,
            "label_rule": "final_grade = confirmed_grade if not empty else predicted_grade",
            "exclude_rule": "farm_pin startswith 'JJ'",
        },
    }

    # 写 markdown 报告，满足“分析过程可见”要求
    report_path = config.output_dir / "analysis_report.md"
    report_lines: List[str] = []
    report_lines.append("# 数据集构建分析报告")
    report_lines.append("")
    report_lines.append("## 1. 输入 CSV 概况")
    for key, val in analysis["csv_overview"].items():
        report_lines.append(f"- {key}: {val}")

    report_lines.append("")
    report_lines.append("## 2. 过滤与有效数据")
    for key, val in analysis["filtering"].items():
        report_lines.append(f"- {key}: {val}")

    report_lines.append("")
    report_lines.append("## 3. 标签分布（按 sample）")
    for label, count in sorted(analysis["label_sample_distribution"].items()):
        report_lines.append(f"- {label}: {count}")

    report_lines.append("")
    report_lines.append("## 4. 标签分布（按 image）")
    for label, count in sorted(analysis["label_image_distribution"].items()):
        report_lines.append(f"- {label}: {count}")

    report_lines.append("")
    report_lines.append("## 5. 数据切分统计")
    report_lines.append("### 5.1 按 sample")
    for split, count in sorted(analysis["split_samples"].items()):
        report_lines.append(f"- {split}: {count}")

    report_lines.append("")
    report_lines.append("### 5.2 按 image")
    for split, count in sorted(analysis["split_images"].items()):
        report_lines.append(f"- {split}: {count}")

    report_lines.append("")
    report_lines.append("### 5.3 各 split 内标签图片分布")
    for split in ("train", "val", "test"):
        report_lines.append(f"- {split}:")
        split_dist = analysis["split_label_image_distribution"].get(split, {})
        if not split_dist:
            report_lines.append("  - (无数据)")
            continue
        for label, count in sorted(split_dist.items()):
            report_lines.append(f"  - {label}: {count}")

    report_lines.append("")
    report_lines.append("## 6. 关键规则")
    report_lines.append(f"- 标签规则: {analysis['config']['label_rule']}")
    report_lines.append(f"- 过滤规则: {analysis['config']['exclude_rule']}")
    report_lines.append(
        f"- 切分比例: train={config.train_ratio}, val={config.val_ratio}, test={config.test_ratio}"
    )
    report_lines.append(f"- 随机种子: {config.random_seed}")

    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    analysis["paths"]["report_md"] = str(report_path)

    return analysis


def print_summary(analysis: dict) -> None:
    """在终端打印摘要，便于快速查看构建结果。"""
    print("=" * 72)
    print("数据集构建完成：摘要")
    print("=" * 72)

    print("[CSV 概况]")
    for key, val in analysis["csv_overview"].items():
        print(f"- {key}: {val}")

    print("\n[过滤与有效数据]")
    for key, val in analysis["filtering"].items():
        print(f"- {key}: {val}")

    print("\n[按样本切分]")
    for key, val in sorted(analysis["split_samples"].items()):
        print(f"- {key}: {val}")

    print("\n[按图片切分]")
    for key, val in sorted(analysis["split_images"].items()):
        print(f"- {key}: {val}")

    print("\n[输出路径]")
    for key, val in analysis["paths"].items():
        print(f"- {key}: {val}")


def main() -> None:
    """主入口。"""
    args = parse_args()

    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    project_root = args.project_root.resolve()
    dumps_dir = (args.dumps_dir or (project_root / "data" / "raw" / "dumps")).resolve()
    uploads_dir = (args.uploads_dir or (project_root / "data" / "raw" / "uploads")).resolve()
    output_dir = (args.output_dir or (project_root / "data" / "processed" / "forage-v1")).resolve()

    config = BuildConfig(
        project_root=project_root,
        dumps_dir=dumps_dir,
        uploads_dir=uploads_dir,
        output_dir=output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
    )

    analysis = build_dataset(config=config, clean_output=args.clean_output)
    print_summary(analysis)


if __name__ == "__main__":
    main()
