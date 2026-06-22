#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
苜蓿草等级分类训练脚本 V3 (Swin Transformer V2 版) - 终极黄金版

=============================================================================
【使用方法 & 启动命令】
1. 激活你的虚拟环境:
   conda activate balco_env

2. 设置 Hugging Face 国内镜像源 (极其重要，防止权重下载死锁):
   export HF_ENDPOINT=https://hf-mirror.com

3. 启动 DDP 训练 (根据你的显卡数量修改 nproc_per_node):
   PYTHONPATH="$PWD/src:${PYTHONPATH}" torchrun --nproc_per_node=2 --module train.training.swinv2_v3 \
       --metadata_csv data/processed/forage-v1/metadata_split.csv \
       --output_dir artifacts/experiments \
       --epochs 50 \
       --batch_size 32 \
       --val_batch_size 8 \
       --grad_accum_steps 2
=============================================================================

【V3 核心降维打击】
1) 全局视野: 切换至 swinv2_base_window12to24_192to384，捕捉枯叶全局面积占比。
2) 严格尺寸约束: Resize(400) -> Crop(384)，完美契合 Swin 的 Window Size。
3) 防爆调度器: Linear Warmup (前 5 epoch) + Cosine Annealing 组合。
4) 最安全 DDP 加载: Rank 0 领头下载，失败直接强行拉闸熔断，严禁从零训练。

【V3 黄金版核心防爆特性】
1. SwinV2 降维打击: 使用 window12to24_192to384，严格适配 384x384 高清裁剪。
2. 彻底解决 GUI 崩溃: 强制锁定 matplotlib.use("Agg") 无界面后端。
3. 彻底解决 权重死锁: Rank 0 领头下载，失败直接强行拉闸熔断，严禁从零训练。
4. 彻底解决 NCCL 超时: 最终全集评估时，所有 Rank 共同执行 validate 保持集合通信对齐。
5. 彻底消除 Barrier 警告: 使用 dist.barrier(device_ids=[local_rank]) 安全同步。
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

import matplotlib
matplotlib.use("Agg")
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
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from torchvision.transforms import v2

from sklearn.metrics import classification_report, roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize
from train.utils.amp import create_grad_scaler
from train.utils.plotting import configure_matplotlib_fonts

# =========================
# 全局可视化字体设置
# =========================
sns.set_style("whitegrid")
FONT_STACK = configure_matplotlib_fonts()
plt.rcParams["axes.unicode_minus"] = False

LABELS: List[str] = ["G", "GA", "WD1", "WD2"]
LABEL_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(LABELS)}
IDX_TO_LABEL: Dict[int, str] = {idx: name for name, idx in LABEL_TO_IDX.items()}

@dataclass
class SampleMeta:
    image_path: Path
    label_idx: int
    sample_id: int

class CustomAlfalfaDataset(Dataset):
    def __init__(self, metadata_csv: Path, split: str, transform: transforms.Compose, project_root: Optional[Path] = None) -> None:
        super().__init__()
        self.metadata_csv = Path(metadata_csv)
        self.split = split
        self.transform = transform
        self.project_root = project_root if project_root is not None else Path.cwd()

        df = pd.read_csv(self.metadata_csv)
        path_col = next((col for col in ["dst_path", "target_rel_path", "source_path", "src_path"] if col in df.columns), None)
        if path_col is None:
            raise ValueError("metadata 缺少图片路径列")

        split_df = df[df["split"].astype(str).str.lower() == split.lower()].copy()
        
        self.records: List[SampleMeta] = []
        for _, row in split_df.iterrows():
            label_name = str(row["label"]).strip()
            if label_name not in LABEL_TO_IDX: continue
            image_path = self._resolve_path(str(row[path_col]).strip())
            if image_path is None: continue
            self.records.append(SampleMeta(image_path=image_path, label_idx=LABEL_TO_IDX[label_name], sample_id=int(row["sample_id"])))

    def _resolve_path(self, raw_path: str) -> Optional[Path]:
        if not raw_path: return None
        p = Path(raw_path)
        if not p.is_absolute(): p = (self.project_root / p).resolve()
        return p if p.exists() and p.is_file() else None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        rec = self.records[idx]
        try:
            image = Image.open(rec.image_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (480, 480), color=(0, 0, 0))
        return self.transform(image), rec.label_idx, rec.sample_id

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, reduction: str = "mean", label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)
        log_prob = torch.log_softmax(logits, dim=1)
        prob = log_prob.exp()

        if targets.dim() == 1:
            target_prob = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
            if self.label_smoothing > 0.0:
                target_prob = target_prob * (1.0 - self.label_smoothing) + self.label_smoothing / num_classes
        else:
            target_prob = targets

        focal_weight = (1.0 - prob).pow(self.gamma)
        loss = -(target_prob * focal_weight * log_prob).sum(dim=1)

        if self.reduction == "mean": return loss.mean()
        if self.reduction == "sum": return loss.sum()
        return loss

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_csv", type=str, default="data/processed/forage-v1/metadata_split.csv")
    parser.add_argument("--output_dir", type=str, default="artifacts/experiments")
    parser.add_argument("--exp_name", type=str, default="swinv2_v3_focal_ls_tta")

    # 超参数 (针对 Transformer)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--base_lr", type=float, default=5e-5)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cutmix_prob", type=float, default=0.5)
    
    # 尺寸设定 (适配 Swin 12/24倍数)
    parser.add_argument("--resize_size", type=int, default=400)
    parser.add_argument("--crop_size", type=int, default=384)

    # 可视化参数
    parser.add_argument("--sample_vis_every", type=int, default=1)
    parser.add_argument("--sample_vis_count", type=int, default=8)

    return parser.parse_args()

def build_transforms(resize_size: int, crop_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    train_tf = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        normalize,
    ])

    val_tf = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.FiveCrop(crop_size),
        transforms.Lambda(lambda crops: torch.stack([normalize(transforms.ToTensor()(crop)) for crop in crops]))
    ])

    return train_tf, val_tf

def setup_ddp():
    if not dist.is_initialized(): dist.init_process_group(backend="nccl", init_method="env://")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size(), local_rank, torch.device("cuda", local_rank)

def ddp_barrier(local_rank: int) -> None:
    if not dist.is_initialized():
        return
    if dist.get_backend() == "nccl":
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()

def gather_object_from_all_ranks(local_obj):
    gather_list = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gather_list, local_obj)
    return gather_list

# =========================
# 可视化工具函数
# =========================
def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int, normalize: bool = True) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(y_true, y_pred): cm[int(t), int(p)] += 1
    if normalize:
        row_sum = cm.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        cm = cm / row_sum
    return cm

def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".3f", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    return fig

def val_dataset_df_by_sample(val_dataset: CustomAlfalfaDataset, sample_id: int) -> List[Dict[str, object]]:
    rows = []
    for idx, rec in enumerate(val_dataset.records):
        if rec.sample_id == sample_id: rows.append({"dataset_index": idx, "image_path": rec.image_path})
    return rows[:4]

def build_sample_visualization_figure(val_dataset: CustomAlfalfaDataset, pred_df: pd.DataFrame, sample_acc_df: pd.DataFrame, sample_count: int, seed: int) -> Optional[plt.Figure]:
    if pred_df.empty or sample_acc_df.empty: return None
    rng = random.Random(seed)

    hard_samples = sample_acc_df[sample_acc_df["sample_pred"] != sample_acc_df["true_label"]]["sample_id"].tolist()
    all_samples = sample_acc_df["sample_id"].tolist()

    selected = []
    if len(hard_samples) > 0:
        rng.shuffle(hard_samples)
        selected.extend(hard_samples[: min(len(hard_samples), sample_count)])
    
    if len(selected) < sample_count:
        remaining_pool = [sid for sid in all_samples if sid not in set(selected)]
        rng.shuffle(remaining_pool)
        selected.extend(remaining_pool[: max(0, sample_count - len(selected))])

    selected = selected[:sample_count]
    if len(selected) == 0: return None

    n_rows, n_cols = len(selected), 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3.5 * n_rows))
    if n_rows == 1: axes = np.expand_dims(axes, axis=0)

    idx_to_pred = {int(r.dataset_index): int(r.image_pred) for r in pred_df.itertuples(index=False)}

    for row_i, sample_id in enumerate(selected):
        row_meta = val_dataset_df_by_sample(val_dataset, sample_id)
        agg_row = sample_acc_df[sample_acc_df["sample_id"] == sample_id].iloc[0]
        true_label = IDX_TO_LABEL[int(agg_row["true_label"])]
        sample_pred = IDX_TO_LABEL[int(agg_row["sample_pred"])]

        for col_i in range(n_cols):
            ax = axes[row_i, col_i]
            ax.axis("off")
            if col_i >= len(row_meta): continue

            dataset_index = row_meta[col_i]["dataset_index"]
            try:
                img = Image.open(row_meta[col_i]["image_path"]).convert("RGB")
                ax.imshow(np.array(img))
            except Exception:
                ax.text(0.5, 0.5, "Image Error", ha="center", va="center")

            image_pred = idx_to_pred.get(dataset_index, -1)
            ax.set_title(f"img_pred={IDX_TO_LABEL.get(image_pred, 'NA')}", fontsize=9)

        color = "red" if true_label != sample_pred else "green"
        axes[row_i, 0].text(0.0, 1.08, f"sample_id={sample_id} | true={true_label} | sample_pred={sample_pred}", 
                            transform=axes[row_i, 0].transAxes, fontsize=11, fontweight="bold", va="bottom", color=color)

    plt.suptitle("Validation Sample Visualization (SwinV2 + TTA)", fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


def train_one_epoch(model_ddp, train_loader, optimizer, criterion, scaler, device, args, cutmix):
    model_ddp.train()
    running_loss, running_count = 0.0, 0
    optimizer.zero_grad(set_to_none=True)

    for step, (images, labels, _) in enumerate(train_loader, start=1):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        if random.random() < args.cutmix_prob: images, labels_for_loss = cutmix(images, labels)
        else: labels_for_loss = labels

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            logits = model_ddp(images)
            loss = criterion(logits, labels_for_loss)

        loss_for_backward = loss / max(1, args.grad_accum_steps)
        scaler.scale(loss_for_backward).backward()

        if step % max(1, args.grad_accum_steps) == 0 or step == len(train_loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_loss += loss.detach().item() * images.size(0)
        running_count += images.size(0)

    local_loss_tensor = torch.tensor([running_loss, running_count], dtype=torch.float64, device=device)
    dist.all_reduce(local_loss_tensor, op=dist.ReduceOp.SUM)
    return local_loss_tensor[0].item() / max(1.0, local_loss_tensor[1].item())

def validate(model_ddp, val_loader, val_dataset, criterion, device, epoch, writer, rank, args):
    model_ddp.eval()
    local_losses, local_logits, local_labels, local_sample_ids, local_dataset_indices = [], [], [], [], []
    sampler_indices = list(val_loader.sampler) if isinstance(val_loader.sampler, DistributedSampler) else list(range(len(val_dataset)))
    ptr = 0

    with torch.no_grad():
        for images, labels, sample_ids in val_loader:
            bs, n_crops, c, h, w = images.size()
            batch_indices = sampler_indices[ptr : ptr + bs]
            ptr += bs

            images = images.view(-1, c, h, w).to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model_ddp(images) 
                logits = logits.view(bs, n_crops, -1).mean(dim=1) 
                loss = criterion(logits, labels)

            local_losses.append(loss.detach().float().cpu().item() * bs)
            local_logits.append(logits.detach().float().cpu().numpy())
            local_labels.append(labels.detach().cpu().numpy())
            local_sample_ids.append(sample_ids.detach().cpu().numpy())
            local_dataset_indices.append(np.array(batch_indices, dtype=np.int64))

    local_obj = {
        "loss_sum": float(np.sum(local_losses)) if local_losses else 0.0,
        "count": int(np.sum([len(x) for x in local_labels])) if local_labels else 0,
        "logits": np.concatenate(local_logits, axis=0) if local_logits else np.zeros((0, 4), dtype=np.float32),
        "labels": np.concatenate(local_labels, axis=0) if local_labels else np.zeros((0,), dtype=np.int64),
        "sample_ids": np.concatenate(local_sample_ids, axis=0) if local_sample_ids else np.zeros((0,), dtype=np.int64),
        "dataset_indices": np.concatenate(local_dataset_indices, axis=0) if local_dataset_indices else np.zeros((0,), dtype=np.int64),
    }

    gathered = gather_object_from_all_ranks(local_obj)
    if rank != 0: return 0.0, 0.0, 0.0, None, None

    total_loss_sum = sum(x["loss_sum"] for x in gathered)
    total_count = sum(x["count"] for x in gathered)
    val_loss = total_loss_sum / max(1, total_count)

    all_logits = np.concatenate([x["logits"] for x in gathered], axis=0)
    all_labels = np.concatenate([x["labels"] for x in gathered], axis=0)
    all_sample_ids = np.concatenate([x["sample_ids"] for x in gathered], axis=0)
    all_dataset_indices = np.concatenate([x["dataset_indices"] for x in gathered], axis=0)

    image_preds = all_logits.argmax(axis=1)
    image_acc = float((image_preds == all_labels).mean()) if len(all_labels) > 0 else 0.0

    sample_to_logits, sample_to_label = defaultdict(list), {}
    for logit, lbl, sid in zip(all_logits, all_labels, all_sample_ids):
        sid_int = int(sid)
        sample_to_logits[sid_int].append(logit)
        sample_to_label[sid_int] = int(lbl)

    sample_true, sample_pred, sample_rows = [], [], []
    for sid, logits_list in sample_to_logits.items():
        avg_logit = np.mean(np.stack(logits_list, axis=0), axis=0)
        pred = int(np.argmax(avg_logit))
        true = int(sample_to_label[sid])
        sample_pred.append(pred)
        sample_true.append(true)
        sample_rows.append({"sample_id": sid, "true_label": true, "sample_pred": pred})

    sample_acc = float((np.array(sample_true) == np.array(sample_pred)).mean()) if len(sample_true) > 0 else 0.0

    if writer is not None and epoch > 0:
        cm = compute_confusion_matrix(all_labels, image_preds, num_classes=len(LABELS), normalize=True)
        cm_fig = plot_confusion_matrix(cm, LABELS, title=f"Val Confusion Matrix (Normalized) @ Epoch {epoch}")
        writer.add_figure("val/confusion_matrix", cm_fig, global_step=epoch)
        plt.close(cm_fig)

        pred_df = pd.DataFrame({"dataset_index": all_dataset_indices, "sample_id": all_sample_ids, "true_label": all_labels, "image_pred": image_preds})
        sample_df = pd.DataFrame(sample_rows)

        if args.sample_vis_every > 0 and (epoch % args.sample_vis_every == 0):
            vis_fig = build_sample_visualization_figure(val_dataset, pred_df, sample_df, args.sample_vis_count, args.seed + epoch)
            if vis_fig is not None:
                writer.add_figure("val/sample_visualization", vis_fig, global_step=epoch)
                plt.close(vis_fig)

    return val_loss, image_acc, sample_acc, all_logits, all_labels

def plot_learning_curves(history: dict, output_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    
    axes[0].plot(epochs, history['train_loss'], 'b-', label='训练集 Loss')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='验证集 Loss')
    axes[0].set_title('Loss 下降曲线')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    axes[1].plot(epochs, history['val_img_acc'], 'g--', label='Image-level 准确率')
    axes[1].plot(epochs, history['val_sample_acc'], 'm-', linewidth=2, label='Sample-level 准确率')
    axes[1].set_title('验证集准确率上升曲线')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

def generate_final_report(logits: np.ndarray, labels: np.ndarray, output_dir: Path):
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    preds = logits.argmax(axis=1)
    
    report_text = classification_report(labels, preds, target_names=LABELS, digits=4)
    (reports_dir / "evaluation_report.txt").write_text(report_text, encoding="utf-8")
    
    y_bin = label_binarize(labels, classes=range(len(LABELS)))
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
    colors = ['#2ca02c', '#1f77b4', '#ff7f0e', '#d62728']
    for i in range(len(LABELS)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        ax_roc.plot(fpr, tpr, color=colors[i], lw=2, label=f'{LABELS[i]} (AUC = {auc(fpr, tpr):.3f})')
        precision, recall, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
        ax_pr.plot(recall, precision, color=colors[i], lw=2, label=f'{LABELS[i]} (AP = {average_precision_score(y_bin[:, i], probs[:, i]):.3f})')

    ax_roc.plot([0, 1], [0, 1], 'k--', lw=1)
    ax_roc.set(xlim=[0.0, 1.0], ylim=[0.0, 1.05], xlabel='False Positive Rate', ylabel='True Positive Rate', title='ROC 曲线 (One-vs-Rest)')
    ax_roc.legend(loc="lower right")
    fig_roc.savefig(reports_dir / "roc_curve.png", dpi=200)
    plt.close(fig_roc)

    ax_pr.set(xlim=[0.0, 1.0], ylim=[0.0, 1.05], xlabel='Recall', ylabel='Precision', title='PR 曲线 (Precision-Recall)')
    ax_pr.legend(loc="lower left")
    fig_pr.savefig(reports_dir / "pr_curve.png", dpi=200)
    plt.close(fig_pr)
    print(f"\n[评估完成] 报告及可视化已保存至: {reports_dir}")

def main():
    args = parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    
    rank, world_size, local_rank, device = setup_ddp()
    random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed + rank)
    torch.backends.cudnn.benchmark = True

    output_dir = Path(args.output_dir) / args.exp_name
    ckpt_dir = output_dir / "checkpoints"
    if rank == 0: ckpt_dir.mkdir(parents=True, exist_ok=True)
    ddp_barrier(local_rank)
    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard")) if rank == 0 else None

    train_tf, val_tf = build_transforms(args.resize_size, args.crop_size)
    train_dataset = CustomAlfalfaDataset(args.metadata_csv, "train", train_tf)
    val_dataset = CustomAlfalfaDataset(args.metadata_csv, "val", val_tf)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=DistributedSampler(train_dataset), num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.val_batch_size, sampler=DistributedSampler(val_dataset, shuffle=False), num_workers=args.num_workers, pin_memory=True)

    model_name = "swinv2_base_window12to24_192to384.ms_in22k_ft_in1k"

    # ====================================================================
    # 【最安全版】模型初始化与权重下载防爆逻辑
    # 策略: Rank 0 尝试下载，一旦失败立即抛错并关闭进程，严禁 fallback 到 from scratch
    # ====================================================================
    if rank == 0:
        print(f"⏳ [Rank 0] 正在检查/下载预训练权重: {model_name}...")
        try:
            model = timm.create_model(model_name, pretrained=True, num_classes=len(LABELS), img_size=args.crop_size)
            print("✅ [Rank 0] 预训练权重就绪！")
        except Exception as e:
            print("=" * 70)
            print("🚨 [致命错误] 预训练权重下载或读取失败！")
            print(f"错误明细: {e}")
            print("\n❌ 严禁使用 pretrained=False 从零训练 Swin Transformer (必然无法收敛)！")
            print("👉 解决方案: 请确保已设置国内镜像源: export HF_ENDPOINT=https://hf-mirror.com")
            print("👉 或手动离线下载: huggingface-cli download timm/swinv2_base_window12to24_192to384.ms_in22k_ft_in1k model.safetensors")
            print("=" * 70)
            dist.destroy_process_group()
            exit(1)
            
    # 阻塞非 Rank 0 进程，等待 Rank 0 的网络 I/O 完成
    ddp_barrier(local_rank)
    
    if rank != 0:
        try:
            # 此时文件已在缓存中，直接读取
            model = timm.create_model(model_name, pretrained=True, num_classes=len(LABELS), img_size=args.crop_size)
        except Exception as e:
            print(f"🚨 [Rank {rank}] 致命错误: 读取本地缓存权重失败！\n{e}")
            dist.destroy_process_group()
            exit(1)
            
    model.to(device)
    # ====================================================================

    if hasattr(model, "set_grad_checkpointing"): getattr(model, "set_grad_checkpointing")(True)
    model_ddp = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    scaled_lr = args.base_lr * (args.batch_size * world_size * max(1, args.grad_accum_steps) / 256.0)
    optimizer = optim.AdamW(model_ddp.parameters(), lr=scaled_lr, weight_decay=args.weight_decay)
    
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=args.warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[args.warmup_epochs])
    
    criterion = FocalLoss(gamma=args.gamma, label_smoothing=args.label_smoothing)
    scaler = create_grad_scaler("cuda", enabled=True)
    cutmix = v2.CutMix(num_classes=len(LABELS), alpha=1.0)

    history = {'train_loss': [], 'val_loss': [], 'val_img_acc': [], 'val_sample_acc': []}
    best_sample_acc = -1.0

    if rank == 0: print(f"🚀 开始 V3 训练 | 模型: SwinV2 | 输入: {args.crop_size}x{args.crop_size} | Warmup: {args.warmup_epochs} | TTA: FiveCrop")

    for epoch in range(1, args.epochs + 1):
        train_loader.sampler.set_epoch(epoch)
        train_loss = train_one_epoch(model_ddp, train_loader, optimizer, criterion, scaler, device, args, cutmix)
        scheduler.step()
        
        val_loss, image_acc, sample_acc, _, _ = validate(model_ddp, val_loader, val_dataset, criterion, device, epoch, writer, rank, args)

        if rank == 0:
            history['train_loss'].append(train_loss); history['val_loss'].append(val_loss)
            history['val_img_acc'].append(image_acc); history['val_sample_acc'].append(sample_acc)
            
            lr_now = optimizer.param_groups[0]['lr']
            print(f"[Epoch {epoch}/{args.epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_sample_acc={sample_acc:.4f} lr={lr_now:.2e}")
            if writer:
                writer.add_scalar("train/loss", train_loss, epoch); writer.add_scalar("train/lr", lr_now, epoch)
                writer.add_scalar("val/loss", val_loss, epoch); writer.add_scalar("val/image_accuracy", image_acc, epoch)
                writer.add_scalar("val/sample_accuracy", sample_acc, epoch)

            if sample_acc > best_sample_acc:
                best_sample_acc = sample_acc
                torch.save({"epoch": epoch, "model_state_dict": model_ddp.module.state_dict()}, ckpt_dir / "best_by_sample_acc.pth")
                print(f"🌟 新最佳模型! Sample Acc: {best_sample_acc:.4f}")

        ddp_barrier(local_rank)

    if rank == 0:
        if writer: writer.close()
        plot_learning_curves(history, output_dir / "learning_curves.png")
        print("\n📈 学习曲线已保存。正在加载 Best 模型进行全集评估...")

    ddp_barrier(local_rank)
    ckpt = torch.load(ckpt_dir / "best_by_sample_acc.pth", map_location=device, weights_only=True)
    model_ddp.module.load_state_dict(ckpt["model_state_dict"])
    _, _, _, final_logits, final_labels = validate(model_ddp, val_loader, val_dataset, criterion, device, 0, None, rank, args)

    if rank == 0:
        generate_final_report(final_logits, final_labels, output_dir)

    ddp_barrier(local_rank)

    if dist.is_initialized(): dist.destroy_process_group()

if __name__ == "__main__":
    main()
