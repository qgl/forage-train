#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# 苜蓿草分类训练一键启动脚本
# 功能：
# 1) 激活 conda 环境 balco_env
# 2) 设置 HTTP/HTTPS 代理（可选）
# 3) 启动 torchrun DDP 训练
#
# 用法示例：
#   bash run_train.sh
#   bash run_train.sh --epochs 80 --batch_size 24
#   USE_PROXY=0 bash run_train.sh --epochs 10
#   NPROC_PER_NODE=2 bash run_train.sh --num_workers 8
# ============================================================

# 进入脚本所在目录，确保相对路径（train.py / data）稳定
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# -------- 1) 激活 conda 环境 --------
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate balco_env

# -------- 2) 代理配置（默认开启） --------
# 说明：
# - 只设置 http/https 代理，避免走 socks5 导致额外依赖问题
# - 如需关闭代理：USE_PROXY=0 bash run_train.sh
USE_PROXY="${USE_PROXY:-1}"
PROXY_HOST="${PROXY_HOST:-192.168.17.197}"
PROXY_PORT="${PROXY_PORT:-7898}"

if [[ "$USE_PROXY" == "1" ]]; then
  export http_proxy="http://${PROXY_HOST}:${PROXY_PORT}"
  export https_proxy="http://${PROXY_HOST}:${PROXY_PORT}"
  export HTTP_PROXY="$http_proxy"
  export HTTPS_PROXY="$https_proxy"

  # 清理 socks 代理，避免 huggingface/httpx 误走 socks 分支
  unset all_proxy || true
  unset ALL_PROXY || true

  echo "[INFO] 代理已启用: ${http_proxy}"
else
  unset http_proxy || true
  unset https_proxy || true
  unset HTTP_PROXY || true
  unset HTTPS_PROXY || true
  unset all_proxy || true
  unset ALL_PROXY || true
  echo "[INFO] 代理已关闭"
fi

# -------- 3) 训练参数 --------
# 默认值可通过环境变量覆盖，也可通过命令行追加覆盖
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
METADATA_CSV="${METADATA_CSV:-data/metadata_split.csv}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-8}"

CMD=(
  torchrun
  --nproc_per_node="${NPROC_PER_NODE}"
  train.py
  --metadata_csv "${METADATA_CSV}"
  --epochs "${EPOCHS}"
  --batch_size "${BATCH_SIZE}"
  --num_workers "${NUM_WORKERS}"
)

# 支持附加参数透传（例如 --exp_name xxx）
if [[ $# -gt 0 ]]; then
  CMD+=("$@")
fi

echo "[INFO] 当前目录: $(pwd)"
echo "[INFO] 使用环境: $(python -V 2>&1)"
echo "[INFO] 启动命令: ${CMD[*]}"

exec "${CMD[@]}"
