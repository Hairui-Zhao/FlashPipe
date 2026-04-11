#!/bin/bash
# ========================================
# 五种流水线调度器 Trace 采集脚本
# 使用统一配置，依次跑 5 种调度器
# 每种调度器生成全 rank 的 JSON trace 并合并
# ========================================

set -e

CONFIG="configs/gpt_4gpu_trace.yaml"
NGPU=4
MASTER_PORT=29500

SCHEDULERS=("naive" "1f1b" "hanayo" "zerobubble" "zerobubble_ms")

echo "============================================"
echo "开始采集五种调度器的 trace"
echo "配置: $CONFIG, GPU 数: $NGPU"
echo "============================================"

for SCHED in "${SCHEDULERS[@]}"; do
    echo ""
    echo ">>> [$SCHED] 开始运行..."
    
    # 清除旧 trace（如有）
    rm -rf ./profiler_${SCHED}/
    
    torchrun --nproc_per_node=$NGPU --master_port=$MASTER_PORT \
        pipeline_runner.py \
        --config $CONFIG \
        --scheduler $SCHED \
        --profile-all-ranks \
        --output-json results_trace_${SCHED}.json
    
    echo ">>> [$SCHED] 运行完毕，合并 trace..."
    
    # 合并所有 rank 的 trace 到一个文件
    python merge_profile.py_inline <<'PYEOF'
import sys
sys.path.insert(0, '.')
from merge_profile import merge_chrome_traces
PYEOF

    python -c "
import sys; sys.path.insert(0, '.')
from merge_profile import merge_chrome_traces
merge_chrome_traces('./profiler_${SCHED}', './trace_${SCHED}_merged.json')
"
    
    echo ">>> [$SCHED] trace 已合并 → trace_${SCHED}_merged.json"
done

echo ""
echo "============================================"
echo "全部完成！生成的 trace 文件："
for SCHED in "${SCHEDULERS[@]}"; do
    echo "  - trace_${SCHED}_merged.json"
done
echo ""
echo "可在 chrome://tracing 中打开查看"
echo "============================================"
