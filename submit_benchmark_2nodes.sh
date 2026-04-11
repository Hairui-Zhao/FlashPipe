#!/bin/bash
#SBATCH --job-name=benchmark_2node
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --qos=gpugpu
#SBATCH --time=06:00:00
#SBATCH --output=logs/benchmark_2node_%j.out
#SBATCH --error=logs/benchmark_2node_%j.err

# sbatch submit_benchmark_2nodes.sh
# OurPipe Benchmark 提交脚本 - 2节点8GPU配置
# 用于在 Slurm 集群上运行批量实验（多节点配置）

echo "=========================================="
echo "OurPipe Benchmark Job (2 Nodes)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "=========================================="

# 激活环境
source /home/bingxing2/home/scx9kvs/mxy/env.sh
conda activate pai-megatron

# 进入工作目录
cd /home/bingxing2/home/scx9kvs/orion-docker/ourgpipe

# 创建日志目录
mkdir -p logs

# 运行 benchmark - 2节点8GPU配置
# 注意：这个脚本本身运行在单节点上，benchmark_runner.py 会为每个实验生成多节点 Slurm 任务
python benchmark_runner.py \
    --num-gpus 4 \
    --num-nodes 2 \
    --use-slurm \
    --output-dir benchmark_results_2nodes \
    --schedulers naive async_threaded 1f1b zerobubble hanayo \
    --timeout 1200

echo "=========================================="
echo "Benchmark job completed!"
echo "=========================================="
