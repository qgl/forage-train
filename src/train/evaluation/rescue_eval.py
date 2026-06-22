#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 模块名: train.evaluation.rescue_eval

"""
=============================================================================
【使用方法 & 启动命令】
1. 激活你的虚拟环境:
   conda activate balco_env
2. 直接运行评估脚本（确保之前已经训练过，并且最佳权重文件存在）:

评估 V1：
torchrun --nproc_per_node=2 --module train.evaluation.rescue_eval \
  --metadata_csv data/processed/forage-v1/metadata_split.csv \
  --batch_size 32 \
  --val_batch_size 8 \
  --grad_accum_steps 2 \
  --exp_name convnextv2_base_focal_cutmix

评估 V2：
torchrun --nproc_per_node=2 --module train.evaluation.rescue_eval \
  --metadata_csv data/processed/forage-v1/metadata_split.csv \
  --batch_size 32 \
  --val_batch_size 8 \
  --grad_accum_steps 2 \
  --exp_name convnextv2_v2_focal_ls_tta

评估 V3：
torchrun --nproc_per_node=2 --module train.evaluation.rescue_eval \
  --metadata_csv data/processed/forage-v1/metadata_split.csv \
  --batch_size 32 \
  --val_batch_size 8 \
  --grad_accum_steps 2 \
  --exp_name swinv2_v3_focal_ls_tta


============================================================================="""

import os
import torch
import timm
from pathlib import Path
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# 导入 SwinV2 V3 中的核心函数，保持逻辑与环境绝对一致。
from train.training.swinv2_v3 import (
    parse_args, setup_ddp, ddp_barrier, build_transforms, 
    CustomAlfalfaDataset, FocalLoss, validate, generate_final_report, LABELS
)

def build_eval_model(exp_name: str, num_classes: int, crop_size: int, device: torch.device):
    exp_name_lower = exp_name.lower()

    if "swinv2" in exp_name_lower:
        model_name = "swinv2_base_window12to24_192to384.ms_in22k_ft_in1k"
        model = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
            img_size=crop_size,
        )
        return model_name, model.to(device)

    if "convnextv2" in exp_name_lower:
        model_name = "convnextv2_base"
        model = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
        )
        return model_name, model.to(device)

    raise ValueError(
        f"无法从 exp_name={exp_name} 推断模型结构。请将实验目录命名为包含 swinv2 或 convnextv2 的形式。"
    )

def main():
    args = parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    
    # 启动 DDP 环境
    rank, world_size, local_rank, device = setup_ddp()
    
    output_dir = Path(args.output_dir) / args.exp_name
    ckpt_dir = output_dir / "checkpoints"
    ckpt_path = ckpt_dir / "best_by_sample_acc.pth"
    
    # 检查权重是否存在
    if not ckpt_path.exists():
        if rank == 0: print(f"🚨 未找到最佳权重文件: {ckpt_path}")
        ddp_barrier(local_rank)
        if dist.is_initialized(): dist.destroy_process_group()
        return

    # 仅构建验证集的 DataLoader 和 Transforms
    _, val_tf = build_transforms(args.resize_size, args.crop_size)
    val_dataset = CustomAlfalfaDataset(args.metadata_csv, "val", val_tf)
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.val_batch_size, 
        sampler=DistributedSampler(val_dataset, shuffle=False), 
        num_workers=args.num_workers,
        pin_memory=True
    )

    model_name, model = build_eval_model(args.exp_name, len(LABELS), args.crop_size, device)
    
    model_ddp = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    
    if rank == 0:
        print(f"🚀 [Rank 0] 实验: {args.exp_name} | 模型: {model_name}")
        print(f"🚀 [Rank 0] 正在加载本地最佳权重: {ckpt_path}")
        
    # 安全读取并加载权重
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model_ddp.module.load_state_dict(ckpt["model_state_dict"])
    
    criterion = FocalLoss(gamma=args.gamma, label_smoothing=args.label_smoothing)
    
    if rank == 0: print("⏳ 正在进行验证集无偏差推理及 TTA 五切片投票 (这可能需要几分钟)...")
    
    # 所有 Rank 同步执行 validate (严格对齐，防止 NCCL 超时)
    _, _, _, final_logits, final_labels = validate(model_ddp, val_loader, val_dataset, criterion, device, 0, None, rank, args)
    
    if rank == 0:
        print("📊 正在生成终局评估报告...")
        generate_final_report(final_logits, final_labels, output_dir)
        print(f"🎉 拯救完成！评估报告 (ROC/PR/TXT) 已保存至 {output_dir}/reports")
        
    # 安全收尾
    ddp_barrier(local_rank)
    if dist.is_initialized(): 
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
