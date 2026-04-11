#!/usr/bin/env python3
"""
一键运行 160 组完整实验并汇总为一份 CSV + summary

实验矩阵：
  - 5 调度器: naive(GPipe), 1f1b, hanayo, zerobubble, zerobubble_ms
  - 2 模型: gpt, llama
  - 2 GPU配置: 8卡(2nodes×4gpus), 16卡(4nodes×4gpus)
  - 实验一: 固定 bs=32, seq_len ∈ {128, 256, 512, 1024}
  - 实验二: 固定 seq_len=128, bs ∈ {16, 32, 64, 128}
  Total: 5 × 2 × 4 × 4 × 2 = 160

用法:
    # smoke test（快速验证，每个实验 15 轮）
    python run_full_benchmark.py --smoke-test

    # 正式实验
    python run_full_benchmark.py

    # 只跑 8 卡
    python run_full_benchmark.py --gpu-configs 8

    # 只跑 16 卡
    python run_full_benchmark.py --gpu-configs 16
"""

import os
import sys
import json
import csv
import glob
import argparse
from datetime import datetime


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ===== 实验矩阵定义 =====

SCHEDULERS = ["naive", "1f1b", "hanayo", "zerobubble", "zerobubble_ms"]
MODELS = ["gpt", "llama"]
GPUS_PER_NODE = 4

# GPU 配置: total_gpus -> num_nodes
GPU_CONFIGS = {
    8: 2,    # 2 nodes × 4 GPUs
    16: 4,   # 4 nodes × 4 GPUs
}

# 两组实验
EXPERIMENT_SERIES = [
    {
        "name": "fix_bs32_vary_seqlen",
        "desc": "固定 batch_size=32, 变化 seq_len",
        "seq_lengths": [128, 256, 512, 1024],
        "batch_sizes": [32],
    },
    {
        "name": "fix_seq128_vary_bs",
        "desc": "固定 seq_len=128, 变化 batch_size",
        "seq_lengths": [128],
        "batch_sizes": [16, 32, 64, 128],
    },
]


def run_benchmark_batch(
    num_nodes: int,
    seq_lengths: list,
    batch_sizes: list,
    output_dir: str,
    smoke_test: bool = False,
    timeout: int = 600,
    skip_existing_dirs: list = None,
) -> int:
    """调用 benchmark_runner.py 运行一批实验"""

    cmd_parts = [
        sys.executable, os.path.join(SCRIPT_DIR, "benchmark_runner.py"),
        "--num-gpus", str(GPUS_PER_NODE),
        "--num-nodes", str(num_nodes),
        "--use-slurm",
        "--schedulers", *SCHEDULERS,
        "--models", *MODELS,
        "--seq-lengths", *[str(s) for s in seq_lengths],
        "--batch-sizes", *[str(b) for b in batch_sizes],
        "--output-dir", output_dir,
        "--timeout", str(timeout),
    ]

    if smoke_test:
        cmd_parts.append("--smoke-test")

    if skip_existing_dirs:
        cmd_parts.extend(["--skip-existing", *skip_existing_dirs])

    import subprocess
    print(f"\n{'='*60}")
    print(f"Command: {' '.join(cmd_parts)}")
    print(f"{'='*60}\n")

    result = subprocess.run(cmd_parts, cwd=SCRIPT_DIR)
    return result.returncode


def merge_results(output_base: str):
    """合并所有子目录的 JSON 结果为一份 CSV + summary"""

    # 收集所有 json_results 目录
    json_files = sorted(glob.glob(os.path.join(output_base, "**/json_results/*.json"), recursive=True))

    if not json_files:
        print("⚠️  No JSON results found to merge!")
        return

    all_results = []
    for jf in json_files:
        try:
            with open(jf, 'r', encoding='utf-8') as f:
                data = json.load(f)
            # 从文件名解析实验信息
            basename = os.path.splitext(os.path.basename(jf))[0]
            data['experiment_name'] = basename
            all_results.append(data)
        except Exception as e:
            print(f"⚠️  Failed to read {jf}: {e}")

    if not all_results:
        print("⚠️  No valid results!")
        return

    # 写入统一 CSV
    csv_path = os.path.join(output_base, "all_results.csv")
    fieldnames = list(all_results[0].keys())
    # 把 experiment_name 放到最前面
    if 'experiment_name' in fieldnames:
        fieldnames.remove('experiment_name')
        fieldnames.insert(0, 'experiment_name')

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\n✅ Merged CSV: {csv_path} ({len(all_results)} experiments)")

    # 写入 summary.txt
    summary_lines = []
    summary_lines.append(f"{'='*90}")
    summary_lines.append(f"{'FULL EXPERIMENT SUMMARY':^90}")
    summary_lines.append(f"{'='*90}")
    summary_lines.append(f"{'Experiment':<60} {'Throughput':>14} {'MFU':>8}")
    summary_lines.append(f"{'─'*90}")

    passed = 0
    failed_names = []

    # 构建已完成实验的集合
    completed = {r['experiment_name'] for r in all_results}

    # 遍历完整实验矩阵
    for gpu_total, num_nodes in sorted(GPU_CONFIGS.items()):
        summary_lines.append(f"\n  --- {gpu_total} GPUs ({num_nodes} nodes × {GPUS_PER_NODE} GPUs) ---")
        for series in EXPERIMENT_SERIES:
            summary_lines.append(f"  [{series['desc']}]")
            for model in MODELS:
                for sched in SCHEDULERS:
                    for seq in series['seq_lengths']:
                        for bs in series['batch_sizes']:
                            exp_name = f"{model}_{num_nodes}node_{sched}_seq{seq}_bs{bs}"
                            if exp_name in completed:
                                r = next(x for x in all_results if x['experiment_name'] == exp_name)
                                tp = r.get('throughput_tokens_per_second', 0)
                                mfu = r.get('mfu', 0)
                                tp_str = f"{tp:,.0f} tok/s"
                                mfu_str = f"{mfu*100:.2f}%"
                                passed += 1
                            else:
                                tp_str = "FAIL"
                                mfu_str = ""
                                failed_names.append(exp_name)

                            summary_lines.append(
                                f"    {exp_name:<56} {tp_str:>14} {mfu_str:>8}"
                            )

    total = passed + len(failed_names)
    summary_lines.append(f"\n{'─'*90}")
    summary_lines.append(f"  Total: {total} | Passed: {passed} | Failed: {len(failed_names)}")
    summary_lines.append(f"{'='*90}")

    if failed_names:
        summary_lines.append("\nFailed experiments:")
        for name in failed_names:
            summary_lines.append(f"  - {name}")

    summary_text = "\n".join(summary_lines)

    summary_path = os.path.join(output_base, "summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text + "\n")

    print(summary_text)
    print(f"\n✅ Summary saved to: {summary_path}")
    print(f"✅ CSV saved to: {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Run all 160 experiments in one go',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--smoke-test', action='store_true',
                        help='Quick correctness check (15 iterations per experiment)')
    parser.add_argument('--gpu-configs', nargs='+', type=int, default=[8, 16],
                        help='GPU configurations to test (default: 8 16)')
    parser.add_argument('--timeout', type=int, default=600,
                        help='Timeout per experiment in seconds (default: 600)')
    parser.add_argument('--resume', nargs='+', default=None,
                        help='Resume from previous result directories (skip successful experiments). Accepts multiple dirs.')
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = "smoke" if args.smoke_test else "full"
    output_base = os.path.join(SCRIPT_DIR, "benchmark_results", f"all_160_{mode_tag}_{timestamp}")
    os.makedirs(output_base, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"  Full Benchmark: 160 Experiments")
    print(f"  Mode: {'SMOKE TEST' if args.smoke_test else 'FULL RUN'}")
    print(f"  GPU configs: {args.gpu_configs}")
    print(f"  Output: {output_base}")
    print(f"{'#'*60}\n")

    # 计算总实验数
    total_per_series = len(SCHEDULERS) * len(MODELS) * 4  # 4 变量值
    total = total_per_series * len(EXPERIMENT_SERIES) * len(args.gpu_configs)
    print(f"Total experiments to run: {total}\n")

    # 准备 skip-existing 目录列表
    skip_existing_dirs = []
    if args.resume:
        for resume_path in args.resume:
            resume_dir = os.path.abspath(resume_path)
            if os.path.isdir(resume_dir):
                skip_existing_dirs.append(resume_dir)
                print(f"  Resume from: {resume_dir}")
            else:
                print(f"⚠️  Resume directory not found: {resume_dir}")

    batch_num = 0
    total_batches = len(args.gpu_configs) * len(EXPERIMENT_SERIES)

    for gpu_total in args.gpu_configs:
        if gpu_total not in GPU_CONFIGS:
            print(f"❌ Unsupported GPU config: {gpu_total}. Available: {list(GPU_CONFIGS.keys())}")
            continue

        num_nodes = GPU_CONFIGS[gpu_total]

        for series in EXPERIMENT_SERIES:
            batch_num += 1
            batch_name = f"{gpu_total}gpu_{series['name']}"

            print(f"\n{'='*60}")
            print(f"[{batch_num}/{total_batches}] Batch: {batch_name}")
            print(f"  {series['desc']}")
            print(f"  {gpu_total} GPUs = {num_nodes} nodes × {GPUS_PER_NODE} GPUs/node")
            print(f"  seq_lengths: {series['seq_lengths']}")
            print(f"  batch_sizes: {series['batch_sizes']}")
            print(f"{'='*60}")

            batch_output = os.path.join(output_base, batch_name)

            returncode = run_benchmark_batch(
                num_nodes=num_nodes,
                seq_lengths=series['seq_lengths'],
                batch_sizes=series['batch_sizes'],
                output_dir=batch_output,
                smoke_test=args.smoke_test,
                timeout=args.timeout,
                skip_existing_dirs=skip_existing_dirs,
            )

            if returncode != 0:
                print(f"⚠️  Batch {batch_name} exited with code {returncode}")

    # 合并所有结果
    print(f"\n{'#'*60}")
    print(f"  Merging all results...")
    print(f"{'#'*60}")
    merge_results(output_base)


if __name__ == "__main__":
    main()
