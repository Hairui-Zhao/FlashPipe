#!/usr/bin/env python3
"""
OurPipe Benchmark Runner

批量运行流水线并行实验，自动生成 CSV 报告。
使用统一的模型配置，根据节点数量自动调整层数。

用法:
    # 单节点 4 GPU（16 层）
    python benchmark_runner.py --num-gpus 4 --num-nodes 1
    
    # 2 节点 8 GPU（32 层）
    python benchmark_runner.py --num-gpus 4 --num-nodes 2 --use-slurm
    
    # 4 节点 16 GPU（64 层）
    python benchmark_runner.py --num-gpus 4 --num-nodes 4 --use-slurm
    
    # 只跑指定调度器
    python benchmark_runner.py --num-gpus 4 --schedulers naive 1f1b async_threaded
"""

import os
import sys
import argparse
import subprocess
import glob
import json
import csv
from datetime import datetime
from typing import Dict, List, Any


# ===== 统一模型配置 =====

# 基础配置（所有实验共用）
BASE_MODEL_CONFIG = {
    "gpt": {
        "hidden_size": 2048,
        "num_heads": 4,
        "head_size": 512,  # 2048 / 4
        "sequence_length": 128,
        "ff_low_rank": None,
        "dropout": 0.1,
    },
    "llama": {
        "hidden_size": 2048,
        "num_heads": 4,
        "num_kv_heads": 4,
        "sequence_length": 128,
        "intermediate_size": ((2 * 4 * 2048 // 3) + 31) // 32 * 32,  # SwiGLU aligned
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
    }
}

# 根据节点数量计算层数（每 stage 4 层）
def get_num_layers(num_nodes: int, num_gpus: int) -> int:
    """计算总层数：节点数 × 每节点GPU数 × 每stage层数"""
    num_stages = num_nodes * num_gpus
    layers_per_stage = 4
    return num_stages * layers_per_stage

# 训练配置
TRAINING_CONFIG = {
    "batch_size": 32,
    "num_microbatches": 8,  # 与 zerobubble_ms2.py 对齐
    "learning_rate": 0.0001,
    "num_workers": 0,
    "max_iterations": -1,
    "profile_iteration": 20,
    "exit_after_profile": True,
}

# 调度器列表
SCHEDULERS = ["naive", "async_threaded", "1f1b", "zerobubble", "zerobubble_ms", "hanayo"]

# Orion 调度器配置（可选）
ENABLE_ORION_TESTS = False  # 默认关闭


def generate_config(
    model_type: str,
    scheduler: str,
    num_nodes: int,
    num_gpus: int,
    output_dir: str,
    sequence_length: int = 128,
    batch_size: int = 32,
    use_orion: bool = False,
    smoke_test: bool = False
) -> str:
    """动态生成 YAML 配置文件
    
    Args:
        model_type: 模型类型 ('gpt' 或 'llama')
        scheduler: 调度器类型
        num_nodes: 节点数量
        num_gpus: 每节点 GPU 数量
        output_dir: 配置文件输出目录
        sequence_length: 序列长度
        batch_size: 全局批大小
        use_orion: 是否启用 Orion 调度器
        
    Returns:
        生成的配置文件路径
    """
    import yaml
    
    base_config = BASE_MODEL_CONFIG[model_type]
    num_layers = get_num_layers(num_nodes, num_gpus)
    num_stages = num_nodes * num_gpus
    
    num_mb = TRAINING_CONFIG["num_microbatches"]
    # Hanayo 需要 batch_size 能被 2*num_microbatches 整除
    if scheduler == "hanayo":
        while batch_size % (num_mb * 2) != 0:
            batch_size += 1
    
    # 正式模式和 smoke_test 模式均使用相同的模型大小（已在 BASE_MODEL_CONFIG 中统一为 512）
    hidden_size = base_config["hidden_size"]
    num_heads = base_config["num_heads"]
    
    # 构建配置字典
    config = {
        "model": {
            "name": model_type,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "sequence_length": sequence_length,
            "vocab_size": -1,
            "extra": {}
        },
        "dataset": {
            "name": "code_search_net",
            "batch_size": batch_size,
            "num_workers": TRAINING_CONFIG["num_workers"],
            "extra": {}
        },
        "training": {
            "learning_rate": TRAINING_CONFIG["learning_rate"],
            "epochs": 2,
            "num_microbatches": num_mb,
            "gradient_accumulation": 1,
            "max_iterations": 15 if smoke_test else TRAINING_CONFIG["max_iterations"],
            "profile_iteration": TRAINING_CONFIG["profile_iteration"],
            "exit_after_profile": False if smoke_test else TRAINING_CONFIG["exit_after_profile"]
        },
        "parallel": {
            "model_parallel_size": num_stages,
            "data_parallel_size": 1,
            "scheduler": scheduler,
            "use_orion_scheduler": use_orion
        }
    }
    
    # 根据模型类型填充 extra 字段
    if model_type == "gpt":
        head_size = hidden_size // num_heads
        config["model"]["extra"] = {
            "head_size": head_size,
            "ff_low_rank": base_config["ff_low_rank"],
            "dropout": base_config["dropout"],
        }
    elif model_type == "llama":
        config["model"]["extra"] = {
            "num_kv_heads": base_config["num_kv_heads"],
            "intermediate_size": base_config["intermediate_size"],
            "rms_norm_eps": base_config["rms_norm_eps"],
            "rope_theta": base_config["rope_theta"],
        }
    
    # 保存配置文件
    suffix = "_orion" if use_orion else ""
    filename = f"{model_type}_{num_nodes}node_{scheduler}_seq{sequence_length}_bs{batch_size}{suffix}.yaml"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    return filepath


def _check_json_valid(json_output_path: str) -> bool:
    """检查 JSON 结果文件是否存在且包含有效吞吐量数据"""
    if not os.path.exists(json_output_path):
        return False
    try:
        with open(json_output_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get('throughput_tokens_per_second', 0) > 0
    except Exception:
        return False


def run_experiment(
    config_path: str,
    json_output_path: str,
    num_gpus: int = 4,
    num_nodes: int = 1,
    timeout: int = 600,
    use_slurm: bool = False
) -> bool:
    """运行单个实验"""
    if use_slurm or num_nodes > 1:
        return run_experiment_slurm(config_path, json_output_path, num_gpus, num_nodes, timeout)
    else:
        return run_experiment_torchrun(config_path, json_output_path, num_gpus, timeout)


def run_experiment_torchrun(
    config_path: str,
    json_output_path: str,
    num_gpus: int,
    timeout: int
) -> bool:
    """使用 torchrun 运行单节点实验"""
    cmd = [
        "torchrun",
        f"--nproc_per_node={num_gpus}",
        "--master_port=29500",
        "pipeline_runner.py",
        "--config", config_path,
        "--output-json", json_output_path,
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        
        if result.returncode == 0:
            return True
        else:
            # 退出码非零但 JSON 结果有效（torchrun 常见假阴性）
            if _check_json_valid(json_output_path):
                print(f"  Warning: exit code {result.returncode} but JSON result is valid, treating as success")
                return True
            print(f"  Error: {result.stderr[-500:]}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"  Timeout after {timeout}s")
        return False
    except Exception as e:
        print(f"  Exception: {e}")
        return False


def run_experiment_slurm(
    config_path: str,
    json_output_path: str,
    num_gpus: int,
    num_nodes: int,
    timeout: int
) -> bool:
    """使用 Slurm 提交多节点实验"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_script = os.path.join(script_dir, f"_temp_submit_{os.getpid()}.sh")
    
    time_limit_min = (timeout // 60) + 20
    time_limit_hours = time_limit_min // 60
    time_limit_remaining_min = time_limit_min % 60
    
    script_content = f"""#!/bin/bash
#SBATCH --job-name=benchmark
#SBATCH --nodes={num_nodes}
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:{num_gpus}
#SBATCH --gpus-per-node={num_gpus}
#SBATCH --qos=gpugpu
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --time={time_limit_hours:02d}:{time_limit_remaining_min:02d}:00
#SBATCH --output={script_dir}/logs/benchmark_temp_%j.out
#SBATCH --error={script_dir}/logs/benchmark_temp_%j.err
#SBATCH --exclude=paraai-n32-h-01-agent-30,paraai-n32-h-01-agent-31,paraai-n32-h-01-agent-32,paraai-n32-h-01-agent-33,paraai-n32-h-01-agent-74,paraai-n32-h-01-agent-75,paraai-n32-h-01-agent-198,paraai-n32-h-01-agent-199,paraai-n32-h-01-agent-227,paraai-n32-h-01-agent-228

cd {script_dir}
source /home/bingxing2/home/scx9kvs/mxy/env.sh
conda activate pai-megatron

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$((SLURM_NNODES * {num_gpus}))
export PYTHONUNBUFFERED=1

# NCCL 优化设置（已验证可通过 RoCE 通信的配置）
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA=mlx5_0,mlx5_2
export NCCL_IB_GID_INDEX=3
export NCCL_ALGO=Ring
export NCCL_MAX_NCHANNELS=16
export NCCL_MIN_NCHANNELS=16
export NCCL_TOPO_FILE=/home/bingxing2/apps/nccl/conf/dump.xml
export NCCL_NET_GDR_LEVEL=0
export NCCL_P2P_DISABLE=0
export NCCL_P2P_LEVEL=SYS
export NCCL_SOCKET_IFNAME=eth0,bond0
export NCCL_TIMEOUT=3600

srun --kill-on-bad-exit=1 --cpu-bind=none \\
    python -m torch.distributed.run \\
    --nnodes=$SLURM_NNODES \\
    --nproc_per_node={num_gpus} \\
    --rdzv_id=$SLURM_JOB_ID \\
    --rdzv_backend=c10d \\
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \\
    pipeline_runner.py --config {config_path} --output-json {json_output_path}
"""
    
    try:
        with open(temp_script, 'w') as f:
            f.write(script_content)
        os.chmod(temp_script, 0o755)
        
        result = subprocess.run(
            ["sbatch", "--wait", temp_script],
            capture_output=True,
            text=True,
            timeout=timeout + 600
        )
        
        if os.path.exists(temp_script):
            os.remove(temp_script)
        
        if result.returncode == 0:
            return True
        # 退出码非零但 JSON 结果有效（srun/torchrun 常见假阴性）
        if _check_json_valid(json_output_path):
            print(f"  Warning: sbatch exit code {result.returncode} but JSON result is valid, treating as success")
            return True
        return False
        
    except Exception as e:
        print(f"  Slurm submission failed: {e}")
        if os.path.exists(temp_script):
            os.remove(temp_script)
        return False


def collect_results(json_dir: str, csv_output: str):
    """将所有实验的 JSON 结果合并为 CSV"""
    json_files = sorted(glob.glob(os.path.join(json_dir, "*.json")))
    
    if not json_files:
        print("⚠️  No results found!")
        return
    
    all_results = []
    for jf in json_files:
        try:
            with open(jf, 'r', encoding='utf-8') as f:
                all_results.append(json.load(f))
        except Exception as e:
            print(f"⚠️  Failed to read {jf}: {e}")
    
    if not all_results:
        print("⚠️  No valid results!")
        return
    
    fieldnames = all_results[0].keys()
    with open(csv_output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    
    print(f"\n{'='*60}")
    print(f"✅ Results saved to: {csv_output}")
    print(f"📊 Total experiments: {len(all_results)}")
    print(f"💡 Open in Excel: just drag and drop the CSV file")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Pipeline Benchmark Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--num-gpus', type=int, default=4,
                        help='Number of GPUs per node (default: 4)')
    parser.add_argument('--num-nodes', type=int, default=1,
                        help='Number of nodes (default: 1)')
    parser.add_argument('--use-slurm', action='store_true',
                        help='Use Slurm for job submission (required for multi-node)')
    parser.add_argument('--output-dir', type=str, default='benchmark_results',
                        help='Output directory for results (default: benchmark_results)')
    parser.add_argument('--models', nargs='+', default=['gpt', 'llama'],
                        help='Model types to run (default: gpt llama)')
    parser.add_argument('--schedulers', nargs='+', default=None,
                        help='Subset of schedulers (e.g., naive 1f1b zerobubble_ms)')
    parser.add_argument('--seq-lengths', nargs='+', type=int, default=[128],
                        help='Sequence lengths to sweep (default: 128)')
    parser.add_argument('--batch-sizes', nargs='+', type=int, default=[32],
                        help='Global batch sizes to sweep (default: 32)')
    parser.add_argument('--enable-orion', action='store_true',
                        help='Enable Orion scheduler tests (requires special environment)')
    parser.add_argument('--smoke-test', action='store_true',
                        help='Quick correctness check: only 15 iterations per experiment, no profiling')
    parser.add_argument('--timeout', type=int, default=1800,
                        help='Timeout per experiment in seconds (default: 1800)')
    parser.add_argument('--skip-existing', nargs='*', default=None,
                        help='Directories containing previous JSON results to skip (e.g., path/to/json_results)')
    args = parser.parse_args()
    
    # smoke-test 自动降低超时
    if args.smoke_test and args.timeout == 1800:
        args.timeout = 300
    args = parser.parse_args()
    
    # 多节点必须使用 Slurm
    if args.num_nodes > 1 and not args.use_slurm:
        print("⚠️  Multi-node experiments require --use-slurm flag")
        args.use_slurm = True
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    num_layers = get_num_layers(args.num_nodes, args.num_gpus)
    output_dir = os.path.join(args.output_dir, f"{args.num_nodes}node_{num_layers}layer_{timestamp}")
    config_dir = os.path.join(output_dir, "configs")
    json_dir = os.path.join(output_dir, "json_results")
    os.makedirs(config_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)
    
    # 确定要运行的实验
    models = args.models
    schedulers = args.schedulers or SCHEDULERS
    seq_lengths = args.seq_lengths
    batch_sizes = args.batch_sizes
    
    # 验证模型和调度器
    valid_models = ["gpt", "llama"]
    invalid_models = [m for m in models if m not in valid_models]
    if invalid_models:
        print(f"❌ Invalid models: {invalid_models}")
        print(f"   Available: {valid_models}")
        sys.exit(1)
    
    valid_schedulers = ["naive", "async_threaded", "1f1b", "hanayo", "zerobubble", "zerobubble_ms"]
    invalid_schedulers = [s for s in schedulers if s not in valid_schedulers]
    if invalid_schedulers:
        print(f"❌ Invalid schedulers: {invalid_schedulers}")
        print(f"   Available: {valid_schedulers}")
        sys.exit(1)
    
    # 构建实验列表：model × scheduler × seq_len × batch_size
    experiments = []
    for model_type in models:
        for sched in schedulers:
            for seq_len in seq_lengths:
                for bs in batch_sizes:
                    experiments.append((model_type, sched, seq_len, bs, False))
            # Orion 测试（只针对 async_threaded）
            if args.enable_orion and "async_threaded" in schedulers:
                for seq_len in seq_lengths:
                    for bs in batch_sizes:
                        experiments.append((model_type, "async_threaded", seq_len, bs, True))
    
    total = len(experiments)
    num_stages = args.num_nodes * args.num_gpus
    
    print(f"\n{'='*60}")
    print(f"🚀 OurPipe Benchmark Runner")
    print(f"{'='*60}")
    print(f"Configuration:")
    print(f"  Models: {models}")
    print(f"  Schedulers: {schedulers}")
    print(f"  Sequence lengths: {seq_lengths}")
    print(f"  Batch sizes: {batch_sizes}")
    print(f"  Nodes: {args.num_nodes}")
    print(f"  GPUs per node: {args.num_gpus}")
    print(f"  Total stages: {num_stages}")
    print(f"  Layers: {num_layers} ({num_layers // num_stages} per stage)")
    print(f"  Hidden size: {BASE_MODEL_CONFIG['gpt']['hidden_size']}")
    print(f"  Microbatches: {TRAINING_CONFIG['num_microbatches']}")
    print(f"  Orion tests: {'Enabled' if args.enable_orion else 'Disabled'}")
    print(f"  Smoke test: {'YES (15 iter)' if args.smoke_test else 'No'}")
    print(f"  Total experiments: {total}")
    print(f"  Execution mode: {'Slurm' if args.use_slurm else 'Direct torchrun'}")
    print(f"  Output directory: {output_dir}")
    print(f"{'='*60}\n")
    
    # 收集已有结果（用于跳过）
    existing_results = {}  # exp_name -> json_path
    if args.skip_existing:
        for skip_dir in args.skip_existing:
            # 支持直接指 json_results 目录或父目录
            search_patterns = [
                os.path.join(skip_dir, '*.json'),
                os.path.join(skip_dir, 'json_results', '*.json'),
                os.path.join(skip_dir, '**', 'json_results', '*.json'),
            ]
            for pattern in search_patterns:
                for jf in glob.glob(pattern, recursive=True):
                    if _check_json_valid(jf):
                        name = os.path.splitext(os.path.basename(jf))[0]
                        existing_results[name] = jf
        if existing_results:
            print(f"\n📋 Found {len(existing_results)} existing valid results to skip")

    # 运行实验
    success_count = 0
    skipped_count = 0
    failed_experiments = []
    
    for exp_num, (model_type, sched, seq_len, bs, use_orion) in enumerate(experiments, 1):
        orion_tag = "_orion" if use_orion else ""
        exp_name = f"{model_type}_{args.num_nodes}node_{sched}_seq{seq_len}_bs{bs}{orion_tag}"
        
        # 检查是否已有有效结果
        json_path_target = os.path.join(json_dir, f"{exp_name}.json")
        if exp_name in existing_results:
            import shutil
            src = existing_results[exp_name]
            shutil.copy2(src, json_path_target)
            print(f"\n[{exp_num}/{total}] ⏭️  Skipping (exists): {exp_name}")
            success_count += 1
            skipped_count += 1
            continue

        print(f"\n[{exp_num}/{total}] Running: {exp_name}")
        print(f"{'─'*60}")
        
        config_path = generate_config(
            model_type, sched, args.num_nodes, args.num_gpus, config_dir,
            sequence_length=seq_len, batch_size=bs, use_orion=use_orion,
            smoke_test=args.smoke_test
        )
        print(f"  Config: {config_path}")
        print(f"  Layers: {num_layers} | seq_len: {seq_len} | batch_size: {bs}")
        
        json_path = os.path.join(json_dir, f"{exp_name}.json")
        success = run_experiment(
            config_path, json_path,
            args.num_gpus, args.num_nodes,
            args.timeout, args.use_slurm
        )
        
        if success:
            print(f"  ✅ {exp_name} completed")
            success_count += 1
        else:
            print(f"  ❌ {exp_name} FAILED")
            failed_experiments.append(exp_name)
    
    # 合并结果
    print(f"\n{'='*60}")
    print(f"📊 Collecting results...")
    print(f"{'='*60}")
    
    csv_path = os.path.join(output_dir, "benchmark_results.csv")
    collect_results(json_dir, csv_path)
    
    # ===== 构建汇总表 =====
    summary_lines = []
    summary_lines.append(f"{'='*80}")
    summary_lines.append(f"{'EXPERIMENT SUMMARY':^80}")
    summary_lines.append(f"{'='*80}")
    summary_lines.append(f"{'Experiment':<55} {'Status':<10} {'Throughput':>12}")
    summary_lines.append(f"{'─'*80}")
    
    for model_type, sched, seq_len, bs, use_orion in experiments:
        orion_tag = "_orion" if use_orion else ""
        exp_name = f"{model_type}_{args.num_nodes}node_{sched}_seq{seq_len}_bs{bs}{orion_tag}"
        
        json_path = os.path.join(json_dir, f"{exp_name}.json")
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                throughput = data.get('throughput_tokens_per_second', 0)
                status = "PASS"
                tp_str = f"{throughput:,.0f} tok/s"
            except Exception:
                status = "JSON_ERR"
                tp_str = "N/A"
        else:
            status = "FAIL"
            tp_str = "N/A"
        
        summary_lines.append(f"  {exp_name:<53} {status:<10} {tp_str:>12}")
    
    summary_lines.append(f"{'─'*80}")
    summary_lines.append(f"  Total: {total} | Passed: {success_count} (Skipped: {skipped_count}) | Failed: {total - success_count}")
    summary_lines.append(f"{'='*80}")
    
    if failed_experiments:
        summary_lines.append("")
        summary_lines.append("Failed experiments:")
        for name in failed_experiments:
            summary_lines.append(f"  - {name}")
    
    summary_text = "\n".join(summary_lines)
    
    # 打印到终端
    print(f"\n{summary_text}\n")
    
    # 保存到文件
    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text + "\n")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
