#!/bin/bash
#SBATCH --job-name=pipeline_bench
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --qos=gpugpu
#SBATCH --time=04:00:00
#SBATCH --output=logs/benchmark_%j.out
#SBATCH --error=logs/benchmark_%j.err

# OurPipe Benchmark 提交脚本
# 用于在 Slurm 集群上运行批量实验

echo "=========================================="
echo "OurPipe Benchmark Job"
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

# 运行 benchmark
# 可以通过修改参数来自定义实验
python benchmark_runner.py \
    --num-gpus 4 \
    --output-dir benchmark_results \
    --timeout 600

echo "=========================================="
echo "Benchmark job completed!"
echo "=========================================="
