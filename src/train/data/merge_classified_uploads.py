#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
把已按类别整理的增量图片合并到现有训练集。

适用场景：
- 增量图片已经放在 data/raw/uploads/G、data/raw/uploads/GA、data/raw/uploads/WD1、data/raw/uploads/WD2
- 希望保持 processed dataset 的 val 和 test 不变，只把增量加入 train split
- 训练脚本继续使用 data/processed/forage-v1/metadata_split.csv 读取样本

运行示例：
    python -m train.data.merge_classified_uploads --dry-run
    python -m train.data.merge_classified_uploads
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


LABELS: Tuple[str, ...] = ("G", "GA", "WD1", "WD2")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
METADATA_FIELDS = ["split", "label", "sample_id", "image_id", "source_path", "target_rel_path"]


@dataclass(frozen=True)
class MergeConfig:
    project_root: Path
    uploads_dir: Path
    data_dir: Path
    metadata_csv: Path
    split: str = "train"
    labels: Sequence[str] = LABELS
    dry_run: bool = False
    backup_metadata: bool = True


@dataclass(frozen=True)
class ClassifiedImage:
    label: str
    source_path: Path


@dataclass
class PlannedMerge:
    image: ClassifiedImage
    sample_id: int
    image_id: int
    target_path: Path
    target_rel_path: str


@dataclass
class MergeResult:
    discovered_images: int
    ignored_non_images: int
    skipped_existing: int
    merged_images: int
    merged_by_label: Dict[str, int] = field(default_factory=dict)
    backup_path: Optional[Path] = None


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="合并 data/raw/uploads/<label>/ 下已分类的增量图片到 processed train split")
    parser.add_argument("--project-root", type=Path, default=project_root, help="项目根目录")
    parser.add_argument("--uploads-dir", type=Path, default=None, help="增量图片根目录，默认 <project-root>/data/raw/uploads")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="训练数据目录，默认 <project-root>/data/processed/forage-v1",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=None,
        help="metadata_split.csv 路径，默认 <project-root>/data/processed/forage-v1/metadata_split.csv",
    )
    parser.add_argument("--split", choices=("train", "val", "test"), default="train", help="写入目标 split，默认 train")
    parser.add_argument("--labels", nargs="+", default=list(LABELS), help="要合并的类别目录，默认 G GA WD1 WD2")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不复制图片、不写 metadata")
    parser.add_argument("--no-backup", action="store_true", help="实际写入时不备份 metadata_split.csv")
    return parser.parse_args()


def normalize_config(args: argparse.Namespace) -> MergeConfig:
    project_root = args.project_root.resolve()
    uploads_dir = (args.uploads_dir or project_root / "data" / "raw" / "uploads").resolve()
    data_dir = (args.data_dir or project_root / "data" / "processed" / "forage-v1").resolve()
    metadata_csv = (args.metadata_csv or data_dir / "metadata_split.csv").resolve()
    return MergeConfig(
        project_root=project_root,
        uploads_dir=uploads_dir,
        data_dir=data_dir,
        metadata_csv=metadata_csv,
        split=args.split,
        labels=tuple(args.labels),
        dry_run=args.dry_run,
        backup_metadata=not args.no_backup,
    )


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def collect_classified_images(config: MergeConfig) -> Tuple[List[ClassifiedImage], int]:
    images: List[ClassifiedImage] = []
    ignored_non_images = 0

    for label in config.labels:
        label_dir = config.uploads_dir / label
        if not label_dir.exists():
            continue
        for path in sorted(label_dir.rglob("*")):
            if not path.is_file():
                continue
            if is_image_file(path):
                images.append(ClassifiedImage(label=label, source_path=path.resolve()))
            else:
                ignored_non_images += 1

    return images, ignored_non_images


def read_metadata_rows(metadata_csv: Path) -> List[dict]:
    if not metadata_csv.exists():
        raise FileNotFoundError(f"未找到 metadata 文件: {metadata_csv}")

    with metadata_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [field for field in METADATA_FIELDS if field not in fieldnames]
        if missing:
            raise ValueError(f"metadata 缺少必要字段: {missing}")
        return list(reader)


def max_int_field(rows: Iterable[dict], field: str) -> int:
    max_value = 0
    for row in rows:
        raw = str(row.get(field, "")).strip()
        if not raw:
            continue
        max_value = max(max_value, int(raw))
    return max_value


def metadata_source_paths(rows: Iterable[dict]) -> set[str]:
    sources: set[str] = set()
    for row in rows:
        raw = str(row.get("source_path", "")).strip()
        if not raw:
            continue
        path = Path(raw)
        sources.add(str(path.resolve() if path.exists() else path))
    return sources


def safe_filename(name: str) -> str:
    safe_chars = []
    for char in name:
        if char.isalnum() or char in {".", "-", "_"}:
            safe_chars.append(char)
        else:
            safe_chars.append("_")
    safe = "".join(safe_chars).strip("._")
    return safe or "image"


def build_target_path(config: MergeConfig, image: ClassifiedImage) -> Path:
    digest = hashlib.sha1(str(image.source_path).encode("utf-8")).hexdigest()[:12]
    filename = safe_filename(image.source_path.name)
    target_name = f"incremental_{image.label}_{digest}__{filename}"
    return config.data_dir / config.split / image.label / target_name


def relative_to_project(config: MergeConfig, path: Path) -> str:
    try:
        return path.relative_to(config.project_root).as_posix()
    except ValueError:
        return path.as_posix()


def plan_merge(config: MergeConfig, rows: List[dict], images: List[ClassifiedImage]) -> Tuple[List[PlannedMerge], int]:
    existing_sources = metadata_source_paths(rows)
    next_sample_id = max_int_field(rows, "sample_id") + 1
    next_image_id = max_int_field(rows, "image_id") + 1

    planned: List[PlannedMerge] = []
    skipped_existing = 0

    for image in images:
        source_key = str(image.source_path.resolve())
        if source_key in existing_sources:
            skipped_existing += 1
            continue

        target_path = build_target_path(config, image)
        planned.append(
            PlannedMerge(
                image=image,
                sample_id=next_sample_id,
                image_id=next_image_id,
                target_path=target_path,
                target_rel_path=relative_to_project(config, target_path),
            )
        )
        existing_sources.add(source_key)
        next_sample_id += 1
        next_image_id += 1

    return planned, skipped_existing


def next_backup_path(metadata_csv: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = metadata_csv.with_name(f"{metadata_csv.name}.bak_{timestamp}")
    counter = 1
    while candidate.exists():
        candidate = metadata_csv.with_name(f"{metadata_csv.name}.bak_{timestamp}_{counter}")
        counter += 1
    return candidate


def write_metadata_rows(metadata_csv: Path, rows: List[dict]) -> None:
    with metadata_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in METADATA_FIELDS})


def execute_plan(config: MergeConfig, rows: List[dict], planned: List[PlannedMerge]) -> Optional[Path]:
    if not planned:
        return None

    backup_path: Optional[Path] = None
    if config.backup_metadata:
        backup_path = next_backup_path(config.metadata_csv)
        shutil.copy2(config.metadata_csv, backup_path)

    appended_rows: List[dict] = []
    for item in planned:
        item.target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item.image.source_path, item.target_path)
        appended_rows.append(
            {
                "split": config.split,
                "label": item.image.label,
                "sample_id": item.sample_id,
                "image_id": item.image_id,
                "source_path": str(item.image.source_path),
                "target_rel_path": item.target_rel_path,
            }
        )

    write_metadata_rows(config.metadata_csv, rows + appended_rows)
    return backup_path


def merge_incremental_uploads(config: MergeConfig) -> MergeResult:
    images, ignored_non_images = collect_classified_images(config)
    rows = read_metadata_rows(config.metadata_csv)
    planned, skipped_existing = plan_merge(config, rows, images)

    counts = Counter(item.image.label for item in planned)
    backup_path = None if config.dry_run else execute_plan(config, rows, planned)

    return MergeResult(
        discovered_images=len(images),
        ignored_non_images=ignored_non_images,
        skipped_existing=skipped_existing,
        merged_images=len(planned),
        merged_by_label=dict(sorted(counts.items())),
        backup_path=backup_path,
    )


def print_result(result: MergeResult, dry_run: bool) -> None:
    mode = "DRY-RUN" if dry_run else "APPLY"
    print("=" * 72)
    print(f"增量分类图片合并摘要 [{mode}]")
    print("=" * 72)
    print(f"- discovered_images: {result.discovered_images}")
    print(f"- ignored_non_images: {result.ignored_non_images}")
    print(f"- skipped_existing: {result.skipped_existing}")
    print(f"- merged_images: {result.merged_images}")
    print("- merged_by_label:")
    if result.merged_by_label:
        for label, count in result.merged_by_label.items():
            print(f"  - {label}: {count}")
    else:
        print("  - (none)")
    if result.backup_path is not None:
        print(f"- metadata_backup: {result.backup_path}")


def main() -> None:
    config = normalize_config(parse_args())
    result = merge_incremental_uploads(config)
    print_result(result, dry_run=config.dry_run)


if __name__ == "__main__":
    main()
