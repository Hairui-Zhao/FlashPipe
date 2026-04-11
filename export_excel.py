"""将 all_results.csv 转为单 sheet Excel，160 行全保留，附带模型配置列"""

import pandas as pd
import os

CSV_PATH = os.path.join(os.path.dirname(__file__), "all_results.csv")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "benchmark_results.xlsx")

SCHEDULER_NAMES = {
    "naive": "GPipe",
    "1f1b": "1F1B",
    "hanayo": "Hanayo",
    "zerobubble": "ZeroBubble",
    "zerobubble_ms": "ZeroBubble-MS",
}

# ---- 模型配置常量 ----
HIDDEN_SIZE = 2048
NUM_HEADS = 4
LAYERS_PER_STAGE = 4

# 每层参数量（精确计算，不含 embedding）
# GPT:  Attn(4×3×2048×512 + 2048²+2048) + FFN(2048×8192+8192 + 8192×2048+2048) + 2×LN(2×2048)
GPT_PARAMS_PER_LAYER = 50_352_128
# LLaMA: Attn(4×2048² no bias) + SwiGLU(3×2048×5472 no bias) + 2×RMSNorm(2048)
LLAMA_PARAMS_PER_LAYER = 50_401_280


def _num_layers(num_gpus: int) -> int:
    """与 benchmark_runner.get_num_layers 一致：num_gpus × 4"""
    return num_gpus * LAYERS_PER_STAGE


def _params_B(model: str, num_layers: int) -> float:
    """返回参数量（单位：B）"""
    per_layer = GPT_PARAMS_PER_LAYER if model == "gpt" else LLAMA_PARAMS_PER_LAYER
    return round(per_layer * num_layers / 1e9, 2)


def main():
    df = pd.read_csv(CSV_PATH)

    out = df[["model_name", "num_gpus", "sequence_length", "batch_size",
              "scheduler", "throughput_tokens_per_second"]].copy()
    out.columns = ["model", "GPUs", "seq_len", "bs", "scheduler", "throughput"]
    out["scheduler"] = out["scheduler"].map(SCHEDULER_NAMES)
    out["throughput"] = out["throughput"].round(1)

    # 补充模型配置列
    out["hidden_size"] = HIDDEN_SIZE
    out["num_heads"] = NUM_HEADS
    out["num_layers"] = out["GPUs"].apply(_num_layers)
    out["params_B"] = out.apply(lambda r: _params_B(r["model"], r["num_layers"]), axis=1)

    # 重排列顺序，把模型配置紧跟 model 列后面
    out = out[["model", "hidden_size", "num_heads", "num_layers", "params_B",
               "GPUs", "seq_len", "bs", "scheduler", "throughput"]]

    out.sort_values(["model", "GPUs", "seq_len", "bs", "scheduler"], inplace=True)
    out.reset_index(drop=True, inplace=True)

    out.to_excel(OUTPUT_PATH, index=False, sheet_name="throughput")
    print(f"已生成: {OUTPUT_PATH}  ({len(out)} 行, {len(out.columns)} 列)")


if __name__ == "__main__":
    main()
