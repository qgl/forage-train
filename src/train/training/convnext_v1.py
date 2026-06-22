#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
苜蓿草等级分类训练脚本（PyTorch + timm + DDP + AMP）

核心功能 / Core Features:
1) 使用 torchrun + DDP 进行多卡分布式训练
2) 使用 timm 的 convnextv2_base 作为主干网络
3) 使用 Focal Loss 处理类别不平衡与难例
4) 训练阶段支持 CutMix（概率 0.5）
5) 验证阶段同时计算：
   - Image-level Accuracy（单图准确率）
   - Sample-level Accuracy（同一 sample_id 多图 logits 平均后再分类）
6) Rank 0 记录 TensorBoard：
   - train/loss, train/lr, val/image_accuracy, val/sample_accuracy
   - 验证混淆矩阵（归一化）
   - 样本级可视化（每个 sample 展示所有原图+预测）

运行示例 / Usage:
    conda activate balco_env
    torchrun --nproc_per_node=2 --module train.training.convnext_v1 \
        --metadata_csv data/processed/forage-v1/metadata_split.csv \
        --epochs 30 \
        --batch_size 32
"""

from __future__ import annotations

import argparse
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from torchvision.transforms import v2

from train.utils.amp import create_grad_scaler
from train.utils.plotting import configure_matplotlib_fonts


# =========================
# 全局可视化字体设置 / Matplotlib Font Setup
# （与前序可视化脚本保持一致，便于中文显示）
# =========================
sns.set_style("whitegrid")
FONT_STACK = configure_matplotlib_fonts()
plt.rcParams["axes.unicode_minus"] = False


LABELS: List[str] = ["G", "GA", "WD1", "WD2"]
LABEL_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(LABELS)}
IDX_TO_LABEL: Dict[int, str] = {idx: name for name, idx in LABEL_TO_IDX.items()}


@dataclass
class SampleMeta:
    """单条样本元信息（每张图一条记录）。"""

    image_path: Path
    label_idx: int
    sample_id: int


class CustomAlfalfaDataset(Dataset):
    """
    自定义苜蓿草数据集。

    设计说明 / Design Notes:
    - 通过 metadata_split.csv 读取图像路径与标签
    - __getitem__ 严格返回 (image_tensor, label_idx, sample_id)
    - 可通过 self.records[index] 访问当前 index 对应的原图路径（用于可视化）
    """

    def __init__(
        self,
        metadata_csv: Path,
        split: str,
        transform: transforms.Compose,
        project_root: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.metadata_csv = Path(metadata_csv)
        self.split = split
        self.transform = transform
        self.project_root = project_root if project_root is not None else Path.cwd()

        if not self.metadata_csv.exists():
            raise FileNotFoundError(f"未找到 metadata 文件: {self.metadata_csv}")

        df = pd.read_csv(self.metadata_csv)
        required = {"split", "label", "sample_id"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"metadata 缺少必要列: {sorted(missing)}")

        # 兼容路径列命名：优先 dst_path，其次 target_rel_path/source_path/src_path
        path_col = None
        for col in ["dst_path", "target_rel_path", "source_path", "src_path"]:
            if col in df.columns:
                path_col = col
                break
        if path_col is None:
            raise ValueError("metadata 缺少图片路径列（dst_path/target_rel_path/source_path/src_path）")

        split_df = df[df["split"].astype(str).str.lower() == split.lower()].copy()
        if split_df.empty:
            raise ValueError(f"split={split} 在 metadata 中没有数据")

        self.records: List[SampleMeta] = []
        dropped = 0
        for _, row in split_df.iterrows():
            label_name = str(row["label"]).strip()
            if label_name not in LABEL_TO_IDX:
                dropped += 1
                continue

            sample_id = int(row["sample_id"])
            image_path = self._resolve_path(str(row[path_col]).strip())
            if image_path is None:
                dropped += 1
                continue

            self.records.append(
                SampleMeta(
                    image_path=image_path,
                    label_idx=LABEL_TO_IDX[label_name],
                    sample_id=sample_id,
                )
            )

        if len(self.records) == 0:
            raise RuntimeError(f"split={split} 无有效记录，请检查 metadata 路径与标签")

        if dist.is_available() and dist.is_initialized() and dist.get_rank() == 0 and dropped > 0:
            print(f"[Dataset:{split}] 已过滤无效记录 {dropped} 条")

    def _resolve_path(self, raw_path: str) -> Optional[Path]:
        """
        解析并校验图片路径。

        路径策略 / Path Strategy:
        - 绝对路径：直接使用
        - 相对路径：基于 project_root 拼接
        """
        if raw_path == "":
            return None

        p = Path(raw_path)
        if not p.is_absolute():
            p = (self.project_root / p).resolve()
        if not p.exists() or not p.is_file():
            return None
        return p

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        rec = self.records[idx]

        try:
            image = Image.open(rec.image_path).convert("RGB")
        except Exception:
            # 健壮性兜底：若图像异常，则返回黑图，避免训练中断
            image = Image.new("RGB", (360, 640), color=(0, 0, 0))

        image_tensor = self.transform(image)
        return image_tensor, rec.label_idx, rec.sample_id


class FocalLoss(nn.Module):
    """
    Focal Loss（支持 hard label 与 soft label）。

    数学形式 / Formula:
      FL(p_t) = - (1 - p_t)^gamma * log(p_t)

    支持场景 / Supported:
    - hard label: targets shape [N] (int64)
    - soft label: targets shape [N, C] (float)，用于 CutMix 后标签
    """

    def __init__(self, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)
        log_prob = torch.log_softmax(logits, dim=1)
        prob = log_prob.exp()

        # 若是 hard label，转 one-hot
        if targets.dim() == 1:
            target_prob = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
        else:
            target_prob = targets

        focal_weight = (1.0 - prob).pow(self.gamma)
        loss = -(target_prob * focal_weight * log_prob).sum(dim=1)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def parse_args() -> argparse.Namespace:
    """解析命令行参数，所有关键超参数统一配置。"""
    parser = argparse.ArgumentParser(description="Alfalfa Grade Classification Training (DDP + AMP)")

    # 数据与输出
    parser.add_argument("--metadata_csv", type=str, default="data/processed/forage-v1/metadata_split.csv", help="metadata_split.csv 路径")
    parser.add_argument("--output_dir", type=str, default="artifacts/experiments", help="模型与日志输出目录")
    parser.add_argument("--exp_name", type=str, default="convnextv2_base_focal_cutmix", help="实验名")

    # 训练核心超参数
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=24, help="每卡 batch size")
    parser.add_argument("--val_batch_size", type=int, default=0, help="每卡验证 batch size，0 表示与 batch_size 相同")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=1, help="梯度累积步数，用于在显存不足时保持等效大 batch")
    parser.add_argument(
        "--grad_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用模型梯度检查点以降低显存占用（默认开启）",
    )
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--base_lr", type=float, default=1e-4, help="基准学习率（线性缩放前）")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal Loss gamma")
    parser.add_argument("--seed", type=int, default=42)

    # CutMix
    parser.add_argument("--cutmix_prob", type=float, default=0.5, help="训练阶段启用 CutMix 概率")
    parser.add_argument("--cutmix_alpha", type=float, default=1.0)

    # 可视化与日志
    parser.add_argument("--log_interval", type=int, default=50, help="训练迭代日志间隔")
    parser.add_argument("--sample_vis_every", type=int, default=1, help="每 N 个 epoch 记录一次样本预测可视化")
    parser.add_argument("--sample_vis_count", type=int, default=8, help="样本级可视化抽样 sample 数")
    parser.add_argument("--feature_vis_interval", type=int, default=0, help="每 N epoch 做一次特征降维可视化，0 表示关闭")
    parser.add_argument("--feature_max_points", type=int, default=1200, help="特征可视化最大采样点数")

    return parser.parse_args()


def set_seed(seed: int, rank: int) -> None:
    """设置随机种子，保证可复现。"""
    final_seed = seed + rank
    random.seed(final_seed)
    np.random.seed(final_seed)
    torch.manual_seed(final_seed)
    torch.cuda.manual_seed_all(final_seed)


def setup_ddp() -> Tuple[int, int, int, torch.device]:
    """初始化 DDP 环境，返回 rank/world_size/local_rank/device。"""
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    return rank, world_size, local_rank, device


def cleanup_ddp() -> None:
    """清理 DDP 进程组。"""
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    构建训练与验证增强。

    业务约束 / Business Constraints:
    - 禁用 hue/saturation 增强，避免破坏颜色分级信号
    - 输入统一 Resize((640, 360))
    """
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    train_tf = transforms.Compose(
        [
            transforms.Resize((640, 360)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.0, hue=0.0),
            transforms.ToTensor(),
            normalize,
        ]
    )

    val_tf = transforms.Compose(
        [
            transforms.Resize((640, 360)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    return train_tf, val_tf


def create_model(num_classes: int = 4) -> nn.Module:
    """构建 timm 模型。"""
    model = timm.create_model("convnextv2_base", pretrained=True, num_classes=num_classes)
    return model


def reduce_mean(value: torch.Tensor, world_size: int) -> torch.Tensor:
    """跨进程求平均（标量）。"""
    with torch.no_grad():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= world_size
    return value


def gather_object_from_all_ranks(local_obj):
    """all_gather_object 封装，聚合所有 rank 的 Python 对象。"""
    gather_list = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gather_list, local_obj)
    return gather_list


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    normalize: bool = True,
) -> np.ndarray:
    """计算混淆矩阵，可选行归一化。"""
    cm = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    if normalize:
        row_sum = cm.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        cm = cm / row_sum
    return cm


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], title: str) -> plt.Figure:
    """绘制混淆矩阵图并返回 Figure。"""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".3f", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    return fig


def safe_denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    """
    将归一化张量反归一化并转为 uint8 RGB。

    输入 shape: [3, H, W]
    输出 shape: [H, W, 3]
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=img_tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=img_tensor.device).view(3, 1, 1)
    x = img_tensor * std + mean
    x = x.clamp(0, 1)
    x = (x * 255.0).byte().permute(1, 2, 0).cpu().numpy()
    return x


def build_sample_visualization_figure(
    val_dataset: CustomAlfalfaDataset,
    pred_df: pd.DataFrame,
    sample_acc_df: pd.DataFrame,
    sample_count: int,
    seed: int,
) -> Optional[plt.Figure]:
    """
    构建样本级可视化图。

    展示内容 / Content:
    - 每个 sample 一行，展示该 sample 的全部图片（最多 4 张）
    - 子图标题包含 image-level 预测
    - 行标题包含 sample-level 预测与真实标签

    说明 / Important:
    - 仅 rank0 调用
    - 属于“低频可视化”，不进入训练主路径
    """
    if pred_df.empty or sample_acc_df.empty:
        return None

    rng = random.Random(seed)

    # 优先抽取错误样本，提升人工审查价值
    hard_samples = sample_acc_df[sample_acc_df["sample_pred"] != sample_acc_df["true_label"]]["sample_id"].tolist()
    all_samples = sample_acc_df["sample_id"].tolist()

    selected: List[int] = []
    if len(hard_samples) > 0:
        rng.shuffle(hard_samples)
        selected.extend(hard_samples[: min(len(hard_samples), sample_count // 2)])

    remaining_pool = [sid for sid in all_samples if sid not in set(selected)]
    rng.shuffle(remaining_pool)
    selected.extend(remaining_pool[: max(0, sample_count - len(selected))])

    selected = selected[:sample_count]
    if len(selected) == 0:
        return None

    n_rows = len(selected)
    n_cols = 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3.5 * n_rows))

    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    # 构建 index->pred label 的映射，便于显示 image-level 预测
    # pred_df 必须包含 dataset_index 与 image_pred
    idx_to_pred = {int(r.dataset_index): int(r.image_pred) for r in pred_df.itertuples(index=False)}

    for row_i, sample_id in enumerate(selected):
        row_meta = val_dataset_df_by_sample(val_dataset, sample_id)
        agg_row = sample_acc_df[sample_acc_df["sample_id"] == sample_id].iloc[0]

        true_label = IDX_TO_LABEL[int(agg_row["true_label"])]
        sample_pred = IDX_TO_LABEL[int(agg_row["sample_pred"])]

        for col_i in range(n_cols):
            ax = axes[row_i, col_i]
            ax.axis("off")

            if col_i >= len(row_meta):
                continue

            dataset_index = row_meta[col_i]["dataset_index"]
            image_path = row_meta[col_i]["image_path"]

            try:
                img = Image.open(image_path).convert("RGB")
                img_np = np.array(img)
                ax.imshow(img_np)
            except Exception:
                ax.text(0.5, 0.5, "Image\nRead\nError", ha="center", va="center")

            image_pred = idx_to_pred.get(dataset_index, -1)
            pred_text = IDX_TO_LABEL.get(image_pred, "NA")
            ax.set_title(f"img_pred={pred_text}", fontsize=9)

        axes[row_i, 0].text(
            0.0,
            1.08,
            f"sample_id={sample_id} | true={true_label} | sample_pred={sample_pred}",
            transform=axes[row_i, 0].transAxes,
            fontsize=11,
            fontweight="bold",
            va="bottom",
        )

    plt.suptitle("Validation Sample Visualization（图像级+样本级）", fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


def val_dataset_df_by_sample(val_dataset: CustomAlfalfaDataset, sample_id: int) -> List[Dict[str, object]]:
    """从 val_dataset 中提取某个 sample_id 的所有图像信息（最多 4 张）。"""
    rows = []
    for idx, rec in enumerate(val_dataset.records):
        if rec.sample_id == sample_id:
            rows.append({"dataset_index": idx, "image_path": rec.image_path})
    rows = rows[:4]
    return rows


def maybe_feature_visualization(
    model_ddp: DDP,
    val_loader: DataLoader,
    device: torch.device,
    epoch: int,
    writer: Optional[SummaryWriter],
    max_points: int,
    rank: int,
    world_size: int,
) -> None:
    """
    可选特征可视化（t-SNE），默认关闭。

    实现策略 / Strategy:
    - 仅在低频 epoch 调用（由外部 interval 控制）
    - 每个进程最多采样一部分特征，gather 后在 rank0 统一降维
    - 若 sklearn 不可用则自动跳过，不影响训练
    """
    model_ddp.eval()
    local_feats: List[np.ndarray] = []
    local_labels: List[np.ndarray] = []

    with torch.no_grad():
        collected = 0
        per_rank_budget = max(8, max_points // world_size)
        for images, labels, _sample_ids in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            backbone = model_ddp.module
            feats = backbone.forward_features(images)
            if feats.dim() == 4:
                feats = torch.nn.functional.adaptive_avg_pool2d(feats, output_size=1).flatten(1)
            elif feats.dim() == 3:
                feats = feats.mean(dim=1)
            feats = feats.float()

            take = min(feats.size(0), per_rank_budget - collected)
            if take <= 0:
                break

            local_feats.append(feats[:take].detach().cpu().numpy())
            local_labels.append(labels[:take].detach().cpu().numpy())
            collected += take

            if collected >= per_rank_budget:
                break

    if len(local_feats) == 0:
        gathered = gather_object_from_all_ranks({"feats": np.zeros((0, 1), dtype=np.float32), "labels": np.zeros((0,), dtype=np.int64)})
    else:
        gathered = gather_object_from_all_ranks(
            {
                "feats": np.concatenate(local_feats, axis=0).astype(np.float32),
                "labels": np.concatenate(local_labels, axis=0).astype(np.int64),
            }
        )

    if rank != 0 or writer is None:
        return

    all_feats = np.concatenate([g["feats"] for g in gathered if g["feats"].shape[0] > 0], axis=0)
    all_labels = np.concatenate([g["labels"] for g in gathered if g["labels"].shape[0] > 0], axis=0)

    if all_feats.shape[0] < 10:
        return

    try:
        from sklearn.manifold import TSNE

        perplexity = min(30, max(5, all_feats.shape[0] // 10))
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, init="pca", learning_rate="auto")
        emb = tsne.fit_transform(all_feats)

        fig, ax = plt.subplots(figsize=(8, 6))
        for cls in range(len(LABELS)):
            mask = all_labels == cls
            if np.any(mask):
                ax.scatter(emb[mask, 0], emb[mask, 1], s=10, alpha=0.6, label=IDX_TO_LABEL[cls])
        ax.set_title(f"t-SNE Feature Projection @ epoch {epoch}")
        ax.legend()
        plt.tight_layout()
        writer.add_figure("val/feature_tsne", fig, global_step=epoch)
        plt.close(fig)
    except Exception as e:
        print(f"[Rank0] 跳过特征可视化（t-SNE），原因: {e}")


def train_one_epoch(
    model_ddp: DDP,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler: CosineAnnealingLR,
    criterion: FocalLoss,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    args: argparse.Namespace,
    rank: int,
    world_size: int,
) -> float:
    """单个 epoch 训练逻辑（含 AMP + CutMix）。"""
    model_ddp.train()

    running_loss = 0.0
    running_count = 0

    cutmix = v2.CutMix(num_classes=len(LABELS), alpha=args.cutmix_alpha)

    optimizer.zero_grad(set_to_none=True)

    for step, (images, labels, _sample_ids) in enumerate(train_loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # 按概率触发 CutMix，增强边界样本鲁棒性
        if random.random() < args.cutmix_prob:
            images, labels_for_loss = cutmix(images, labels)
        else:
            labels_for_loss = labels

        # AMP 自动混合精度，加速 4090 吞吐并降低显存
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            logits = model_ddp(images)
            loss = criterion(logits, labels_for_loss)

        # 梯度累积：反向传播使用缩放后的损失，日志仍记录原始损失
        loss_for_backward = loss / max(1, args.grad_accum_steps)

        scaler.scale(loss_for_backward).backward()

        should_step = (step % max(1, args.grad_accum_steps) == 0) or (step == len(train_loader))
        if should_step:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_loss += loss.detach().item() * images.size(0)
        running_count += images.size(0)

        if rank == 0 and step % args.log_interval == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"[Train][Epoch {epoch}] Step {step}/{len(train_loader)} "
                f"loss={loss.item():.4f} lr={lr_now:.6e}"
            )

    scheduler.step()

    # 统计全局平均 loss
    local_loss_tensor = torch.tensor([running_loss, running_count], dtype=torch.float64, device=device)
    dist.all_reduce(local_loss_tensor, op=dist.ReduceOp.SUM)

    global_loss_sum = local_loss_tensor[0].item()
    global_count = max(1.0, local_loss_tensor[1].item())
    return global_loss_sum / global_count


def validate(
    model_ddp: DDP,
    val_loader: DataLoader,
    val_dataset: CustomAlfalfaDataset,
    criterion: FocalLoss,
    device: torch.device,
    epoch: int,
    writer: Optional[SummaryWriter],
    rank: int,
    seed: int,
    sample_vis_every: int,
    sample_vis_count: int,
) -> Tuple[float, float, float]:
    """
    验证逻辑。

    返回 / Returns:
    - val_loss
    - image_acc
    - sample_acc

    关键实现 / Key Logic:
    - 使用 all_gather_object 收集所有 rank 的 logits/labels/sample_ids/dataset_index
    - rank0 统一计算 image-level 与 sample-level 指标
    """
    model_ddp.eval()

    local_losses = []
    local_logits = []
    local_labels = []
    local_sample_ids = []
    local_dataset_indices = []

    # 复现 DistributedSampler 在当前进程的 index 顺序，用于回填每条预测对应的 dataset index
    sampler_indices = list(val_loader.sampler) if isinstance(val_loader.sampler, DistributedSampler) else list(range(len(val_dataset)))
    ptr = 0

    with torch.no_grad():
        for images, labels, sample_ids in val_loader:
            bs = images.size(0)
            batch_indices = sampler_indices[ptr : ptr + bs]
            ptr += bs

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            sample_ids = sample_ids.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model_ddp(images)
                loss = criterion(logits, labels)

            local_losses.append(loss.detach().float().cpu().item() * bs)
            local_logits.append(logits.detach().float().cpu().numpy())
            local_labels.append(labels.detach().cpu().numpy())
            local_sample_ids.append(sample_ids.detach().cpu().numpy())
            local_dataset_indices.append(np.array(batch_indices, dtype=np.int64))

    local_obj = {
        "loss_sum": float(np.sum(local_losses)) if len(local_losses) > 0 else 0.0,
        "count": int(np.sum([len(x) for x in local_labels])) if len(local_labels) > 0 else 0,
        "logits": np.concatenate(local_logits, axis=0) if len(local_logits) > 0 else np.zeros((0, len(LABELS)), dtype=np.float32),
        "labels": np.concatenate(local_labels, axis=0) if len(local_labels) > 0 else np.zeros((0,), dtype=np.int64),
        "sample_ids": np.concatenate(local_sample_ids, axis=0) if len(local_sample_ids) > 0 else np.zeros((0,), dtype=np.int64),
        "dataset_indices": np.concatenate(local_dataset_indices, axis=0) if len(local_dataset_indices) > 0 else np.zeros((0,), dtype=np.int64),
    }

    gathered = gather_object_from_all_ranks(local_obj)

    if rank != 0:
        return 0.0, 0.0, 0.0

    # ===== rank0 全局汇总 =====
    total_loss_sum = sum(x["loss_sum"] for x in gathered)
    total_count = sum(x["count"] for x in gathered)
    val_loss = total_loss_sum / max(1, total_count)

    all_logits = np.concatenate([x["logits"] for x in gathered], axis=0)
    all_labels = np.concatenate([x["labels"] for x in gathered], axis=0)
    all_sample_ids = np.concatenate([x["sample_ids"] for x in gathered], axis=0)
    all_dataset_indices = np.concatenate([x["dataset_indices"] for x in gathered], axis=0)

    # image-level accuracy
    image_preds = all_logits.argmax(axis=1)
    image_acc = float((image_preds == all_labels).mean()) if len(all_labels) > 0 else 0.0

    # sample-level accuracy（同 sample_id 的 logits 平均）
    sample_to_logits: Dict[int, List[np.ndarray]] = defaultdict(list)
    sample_to_label: Dict[int, int] = {}

    for logit, lbl, sid in zip(all_logits, all_labels, all_sample_ids):
        sid_int = int(sid)
        sample_to_logits[sid_int].append(logit)
        if sid_int not in sample_to_label:
            sample_to_label[sid_int] = int(lbl)

    sample_true = []
    sample_pred = []
    sample_rows = []

    for sid, logits_list in sample_to_logits.items():
        avg_logit = np.mean(np.stack(logits_list, axis=0), axis=0)
        pred = int(np.argmax(avg_logit))
        true = int(sample_to_label[sid])
        sample_true.append(true)
        sample_pred.append(pred)
        sample_rows.append({"sample_id": sid, "true_label": true, "sample_pred": pred})

    sample_acc = float((np.array(sample_true) == np.array(sample_pred)).mean()) if len(sample_true) > 0 else 0.0

    # ===== TensorBoard 可视化（仅 rank0） =====
    if writer is not None:
        # 混淆矩阵（image-level）
        cm = compute_confusion_matrix(all_labels, image_preds, num_classes=len(LABELS), normalize=True)
        cm_fig = plot_confusion_matrix(cm, LABELS, title=f"Val Confusion Matrix (Normalized) @ Epoch {epoch}")
        writer.add_figure("val/confusion_matrix", cm_fig, global_step=epoch)
        plt.close(cm_fig)

        # 样本预测可视化：需要 dataset_index 对应回图片路径
        pred_df = pd.DataFrame(
            {
                "dataset_index": all_dataset_indices.astype(np.int64),
                "sample_id": all_sample_ids.astype(np.int64),
                "true_label": all_labels.astype(np.int64),
                "image_pred": image_preds.astype(np.int64),
            }
        )
        sample_df = pd.DataFrame(sample_rows)

        if sample_vis_every > 0 and (epoch % sample_vis_every == 0):
            vis_fig = build_sample_visualization_figure(
                val_dataset=val_dataset,
                pred_df=pred_df,
                sample_acc_df=sample_df,
                sample_count=sample_vis_count,
                seed=seed + epoch,
            )
            if vis_fig is not None:
                writer.add_figure("val/sample_visualization", vis_fig, global_step=epoch)
                plt.close(vis_fig)

    return val_loss, image_acc, sample_acc


def main() -> None:
    args = parse_args()

    # 通过可扩展显存段缓解显存碎片问题，尤其在大模型+多增强场景下更稳定
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    if args.grad_accum_steps < 1:
        raise ValueError("--grad_accum_steps 必须 >= 1")

    rank, world_size, local_rank, device = setup_ddp()
    set_seed(args.seed, rank)

    torch.backends.cudnn.benchmark = True

    project_root = Path.cwd()
    metadata_csv = Path(args.metadata_csv)
    if not metadata_csv.is_absolute():
        metadata_csv = (project_root / metadata_csv).resolve()

    output_dir = Path(args.output_dir) / args.exp_name
    ckpt_dir = output_dir / "checkpoints"
    tb_dir = output_dir / "tensorboard"

    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tb_dir.mkdir(parents=True, exist_ok=True)

    dist.barrier()

    writer = SummaryWriter(log_dir=str(tb_dir)) if rank == 0 else None

    # ===== Dataset / Dataloader =====
    train_tf, val_tf = build_transforms()
    train_dataset = CustomAlfalfaDataset(metadata_csv=metadata_csv, split="train", transform=train_tf, project_root=project_root)
    val_dataset = CustomAlfalfaDataset(metadata_csv=metadata_csv, split="val", transform=val_tf, project_root=project_root)

    train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=False)
    val_sampler = DistributedSampler(val_dataset, shuffle=False, drop_last=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    val_batch_size = args.val_batch_size if args.val_batch_size and args.val_batch_size > 0 else args.batch_size
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    # ===== Model / Optimizer / Scheduler =====
    model = create_model(num_classes=len(LABELS)).to(device)

    # 启用梯度检查点：以算力换显存，适合 4090 上跑 convnextv2_base 大 batch 场景
    if args.grad_checkpointing and hasattr(model, "set_grad_checkpointing"):
        try:
            model.set_grad_checkpointing(True)
        except TypeError:
            model.set_grad_checkpointing(enable=True)

    model_ddp = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # 线性学习率缩放：base_lr * (per_gpu_batch * world_size / 256)
    # 对 2 卡场景等价于用户需求：1e-4 * (batch_size_per_gpu * 2 / 256)
    effective_global_batch = args.batch_size * world_size * max(1, args.grad_accum_steps)
    scaled_lr = args.base_lr * (effective_global_batch / 256.0)

    optimizer = optim.AdamW(model_ddp.parameters(), lr=scaled_lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = FocalLoss(gamma=args.gamma)
    scaler = create_grad_scaler("cuda", enabled=True)

    if rank == 0:
        print("=" * 80)
        print("Start Training")
        print(
            f"World Size: {world_size}, Batch(per GPU): {args.batch_size}, "
            f"Val Batch(per GPU): {val_batch_size}, Accum Steps: {args.grad_accum_steps}, Scaled LR: {scaled_lr:.6e}"
        )
        print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
        print("=" * 80)

    best_sample_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)

        train_loss = train_one_epoch(
            model_ddp=model_ddp,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            scaler=scaler,
            device=device,
            epoch=epoch,
            args=args,
            rank=rank,
            world_size=world_size,
        )

        val_loss, image_acc, sample_acc = validate(
            model_ddp=model_ddp,
            val_loader=val_loader,
            val_dataset=val_dataset,
            criterion=criterion,
            device=device,
            epoch=epoch,
            writer=writer,
            rank=rank,
            seed=args.seed,
            sample_vis_every=args.sample_vis_every,
            sample_vis_count=args.sample_vis_count,
        )

        if rank == 0:
            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"[Epoch {epoch}/{args.epochs}] "
                f"train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
                f"val_img_acc={image_acc:.4f} val_sample_acc={sample_acc:.4f} lr={current_lr:.6e}"
            )

            if writer is not None:
                writer.add_scalar("train/loss", train_loss, epoch)
                writer.add_scalar("train/lr", current_lr, epoch)
                writer.add_scalar("val/loss", val_loss, epoch)
                writer.add_scalar("val/image_accuracy", image_acc, epoch)
                writer.add_scalar("val/sample_accuracy", sample_acc, epoch)

            # 保存最佳 checkpoint：以 sample-level acc 为准
            if sample_acc > best_sample_acc:
                best_sample_acc = sample_acc
                ckpt_path = ckpt_dir / "best_by_sample_acc.pth"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model_ddp.module.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "best_sample_acc": best_sample_acc,
                        "args": vars(args),
                        "labels": LABELS,
                    },
                    ckpt_path,
                )
                print(f"[Checkpoint] 保存最佳模型: {ckpt_path} (sample_acc={best_sample_acc:.4f})")

        # 可选特征可视化（低频，所有 rank 都需参与 gather）
        if args.feature_vis_interval > 0 and (epoch % args.feature_vis_interval == 0):
            maybe_feature_visualization(
                model_ddp=model_ddp,
                val_loader=val_loader,
                device=device,
                epoch=epoch,
                writer=writer,
                max_points=args.feature_max_points,
                rank=rank,
                world_size=world_size,
            )

        # 同步所有 rank，保证日志/保存节奏一致
        dist.barrier()

    if rank == 0 and writer is not None:
        writer.close()
        print("训练完成。")

    cleanup_ddp()


if __name__ == "__main__":
    main()
