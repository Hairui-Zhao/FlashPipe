#!/bin/bash
#SBATCH --job-name=trace_8gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --qos=gpugpu
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kvs/orion-docker/ourgpipe/logs/trace_8gpu_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kvs/orion-docker/ourgpipe/logs/trace_8gpu_%j.err

# ============================================================================
# 五种调度器 Trace 采集 - 2节点 8 GPU
# 配置: GPT, seq=128, bs=16, 8 stages, 32 layers
# ============================================================================

SCRIPT_DIR="/home/bingxing2/home/scx9kvs/orion-docker/ourgpipe"
cd "$SCRIPT_DIR"

mkdir -p logs

source /home/bingxing2/home/scx9kvs/mxy/env.sh
conda activate pai-megatron

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
GPUS_PER_NODE=4
export WORLD_SIZE=$((SLURM_NNODES * GPUS_PER_NODE))
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2
export NCCL_IB_GID_INDEX=3
export OMP_NUM_THREADS=4

CONFIG="configs/gpt_8gpu_trace.yaml"
SCHEDULERS=("naive" "1f1b" "hanayo" "zerobubble" "zerobubble_ms")

echo "=========================================="
echo "Trace Collection: 5 Schedulers, 2 nodes × 4 GPU"
echo "Job ID:   $SLURM_JOB_ID"
echo "Nodes:    $SLURM_JOB_NODELIST"
echo "GPUs:     $WORLD_SIZE"
echo "Config:   $CONFIG"
echo "=========================================="

for SCHED in "${SCHEDULERS[@]}"; do
    echo ""
    echo ">>> [$SCHED] 开始运行..."

    rm -rf ./profiler_${SCHED}/

    srun --kill-on-bad-exit=1 \
        python -m torch.distributed.run \
        --nnodes=$SLURM_NNODES \
        --nproc_per_node=$GPUS_PER_NODE \
        --rdzv_id=${SLURM_JOB_ID}_${SCHED} \
        --rdzv_backend=c10d \
        --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
        pipeline_runner.py \
        --config $CONFIG \
        --scheduler $SCHED \
        --profile-all-ranks

    echo ">>> [$SCHED] 运行完毕，合并 trace..."

    python -c "
import sys; sys.path.insert(0, '.')
from merge_profile import merge_chrome_traces
merge_chrome_traces('./profiler_${SCHED}', './trace_${SCHED}_merged.json')
"

    echo ">>> [$SCHED] → trace_${SCHED}_merged.json"
done

echo ""
echo "=========================================="
echo "全部完成！"
for SCHED in "${SCHEDULERS[@]}"; do
    ls -lh trace_${SCHED}_merged.json 2>/dev/null || echo "  [缺失] trace_${SCHED}_merged.json"
done
echo "=========================================="
