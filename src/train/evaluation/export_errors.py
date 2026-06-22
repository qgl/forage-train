#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
导出验证集错题图片脚本（Blind Review 专用）

功能说明：
1. 复用 `train.training.swinv2_v3` 中的数据集、标签字典、验证变换参数与参数解析逻辑。
2. 加载 SwinV2 V3 的最佳权重，对验证集执行单卡单进程推理。
3. 导出所有预测错误的验证集图片到盲审目录，文件名不包含真实标签或预测标签。
4. 同时生成一份仅供内部参考的 `error_mapping.csv`，用于盲审结束后回查。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader

# 直接复用 SwinV2 V3 中的已有组件，确保数据处理和标签定义保持一致。
from train.training.swinv2_v3 import (
    IDX_TO_LABEL,
    LABELS,
    CustomAlfalfaDataset,
    build_transforms,
    parse_args,
)


MODEL_NAME = "swinv2_base_window12to24_192to384.ms_in22k_ft_in1k"
DEFAULT_CKPT_NAME = "best_by_sample_acc.pth"


def build_model(crop_size: int, device: torch.device) -> torch.nn.Module:
    """构建与 SwinV2 V3 完全一致的模型结构。"""
    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=len(LABELS),
        img_size=crop_size,
    )
    return model.to(device)


def load_checkpoint(model: torch.nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    """加载训练得到的最佳权重。"""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"未找到 checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise KeyError("checkpoint 中缺少 `model_state_dict` 键")

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)


def prepare_output_dirs(base_output_dir: Path) -> Dict[str, Path]:
    """准备盲审输出目录，并清理上一次导出的旧文件。"""
    analysis_dir = base_output_dir
    blind_dir = analysis_dir / "blind_images"

    blind_dir.mkdir(parents=True, exist_ok=True)

    # 目录专用于错题导出，运行前清空旧图片，避免历史结果混入本次盲审。
    for old_file in blind_dir.iterdir():
        if old_file.is_file():
            old_file.unlink()

    mapping_path = analysis_dir / "error_mapping.csv"
    if mapping_path.exists():
        mapping_path.unlink()

    return {
        "analysis_dir": analysis_dir,
        "blind_dir": blind_dir,
        "mapping_path": mapping_path,
    }


def run_inference(
    model: torch.nn.Module,
    val_loader: DataLoader,
    val_dataset: CustomAlfalfaDataset,
    device: torch.device,
) -> List[Dict[str, object]]:
    """
    对验证集执行推理，收集所有预测错误的图片记录。

    返回结果中的每条记录都包含：
    - 原始图片路径
    - 真实标签
    - 预测标签
    - sample_id
    """
    model.eval()
    error_rows: List[Dict[str, object]] = []
    dataset_ptr = 0

    use_amp = device.type == "cuda"

    with torch.no_grad():
        for images, labels, sample_ids in val_loader:
            batch_size = labels.size(0)
            batch_indices = list(range(dataset_ptr, dataset_ptr + batch_size))
            dataset_ptr += batch_size

            labels_cpu = labels.cpu()
            sample_ids_cpu = sample_ids.cpu()

            if images.ndim == 5:
                # FiveCrop TTA: [B, 5, C, H, W] -> [B*5, C, H, W] -> 平均投票
                bs, n_crops, c, h, w = images.shape
                images = images.view(-1, c, h, w).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(images)
                logits = logits.view(bs, n_crops, -1).mean(dim=1)
            else:
                images = images.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(images)

            preds = logits.argmax(dim=1).cpu()

            for dataset_index, true_idx, pred_idx, sample_id in zip(
                batch_indices,
                labels_cpu.tolist(),
                preds.tolist(),
                sample_ids_cpu.tolist(),
            ):
                if pred_idx == true_idx:
                    continue

                rec = val_dataset.records[dataset_index]
                error_rows.append(
                    {
                        "original_image_path": str(rec.image_path),
                        "true_label": IDX_TO_LABEL[int(true_idx)],
                        "predicted_label": IDX_TO_LABEL[int(pred_idx)],
                        "sample_id": int(sample_id),
                    }
                )

    return error_rows


def save_blind_copy(src_path: Path, dst_path: Path) -> None:
    """
    统一保存为 JPG，保证盲审文件命名风格一致。
    若原图读取失败，则保存一张黑图占位，避免映射丢失。
    """
    try:
        image = Image.open(src_path).convert("RGB")
    except Exception:
        image = Image.new("RGB", (384, 384), color=(0, 0, 0))
    image.save(dst_path, format="JPEG", quality=95)


def export_errors(error_rows: List[Dict[str, object]], blind_dir: Path) -> List[Dict[str, object]]:
    """导出盲审图片，并生成最终映射表内容。"""
    mapping_rows: List[Dict[str, object]] = []

    for idx, row in enumerate(error_rows, start=1):
        blind_filename = f"error_{idx:04d}.jpg"
        blind_path = blind_dir / blind_filename
        save_blind_copy(Path(str(row["original_image_path"])), blind_path)

        mapping_rows.append(
            {
                "blind_filename": blind_filename,
                "original_image_path": str(row["original_image_path"]),
                "true_label": str(row["true_label"]),
                "predicted_label": str(row["predicted_label"]),
                "sample_id": int(row["sample_id"]),
            }
        )

    return mapping_rows


def main() -> None:
    # 直接复用 SwinV2 V3 的参数定义，避免数据路径、尺寸参数出现漂移。
    args = parse_args()

    project_root = Path(__file__).resolve().parents[3]
    exp_output_dir = project_root / args.output_dir / args.exp_name
    checkpoint_path = exp_output_dir / "checkpoints" / DEFAULT_CKPT_NAME

    output_paths = prepare_output_dirs(project_root / "artifacts" / "error_analysis")
    blind_dir = output_paths["blind_dir"]
    mapping_path = output_paths["mapping_path"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = torch.cuda.is_available()

    # 训练时验证集采用 FiveCrop TTA，这里继续复用相同逻辑。
    _, val_tf = build_transforms(args.resize_size, args.crop_size)
    val_dataset = CustomAlfalfaDataset(
        metadata_csv=project_root / args.metadata_csv,
        split="val",
        transform=val_tf,
        project_root=project_root,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(args.crop_size, device)
    load_checkpoint(model, checkpoint_path, device)

    print(f"[INFO] 使用设备: {device}")
    print(f"[INFO] 加载权重: {checkpoint_path}")
    print(f"[INFO] 验证集样本数: {len(val_dataset)}")
    print("[INFO] 开始导出验证集预测错误图片（Blind Review 模式）...")

    error_rows = run_inference(model, val_loader, val_dataset, device)
    mapping_rows = export_errors(error_rows, blind_dir)

    pd.DataFrame(
        mapping_rows,
        columns=["blind_filename", "original_image_path", "true_label", "predicted_label", "sample_id"],
    ).to_csv(mapping_path, index=False, encoding="utf-8-sig")

    print(f"[DONE] 错题图片数量: {len(mapping_rows)}")
    print(f"[DONE] 盲审图片目录: {blind_dir}")
    print(f"[DONE] 映射表文件: {mapping_path}")


if __name__ == "__main__":
    main()


# 运行示例：
# conda activate balco_env
# python -m train.evaluation.export_errors \
#   --metadata_csv data/processed/forage-v1/metadata_split.csv \
#   --output_dir artifacts/experiments \
#   --exp_name swinv2_v3_focal_ls_tta \
#   --val_batch_size 8 \
#   --num_workers 8
