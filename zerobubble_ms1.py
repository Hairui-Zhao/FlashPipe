"""
    cd orion-docker/ourgpipe
    source /home/bingxing2/home/scx9kvs/mxy/env.sh
    conda activate pai-megatron

torchrun \
    --nnodes=1 \
    --node_rank=0 \
    --nproc_per_node=4 \
    --master_addr="127.0.0.1" \
    --master_port=1231 \
    zerobubble_ms1.py
python -c "from merge_profile import merge_chrome_traces; merge_chrome_traces(input_dir='./profiler_zb1p_ms1', output_file='./profiler_zb1p_ms1/profiler_zb1p_ms1.json')"

    
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import re
import os
import math
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
import datetime
import gc
import queue
import threading
import contextlib
from torch.profiler import record_function
from datasets import load_dataset
from tqdm import tqdm
# 假设 GPT 和 process, char_tokenizer 等工具函数在同目录的 GPT.py 中
from GPT import * # ================= Configuration =================
emb_size = 512
head_size = 128
n_layer = 16
sequence_len = 128
learning_rate = 1e-4
eval_iters = 20
batch_size = 32
epochs = 2
num_microbatches = 8

# 全局 CUDA Stream 定义 (在 Device 确定后初始化)
COMPUTE_STREAM = None           # F + P2P 编排统一流
GLOBAL_B_STREAM = None       # B (Input Gradient) 专属流
GLOBAL_W_STREAM = None       # W (Weight Gradient) 专属流
SYNC_STREAM = None           # 主线程 recv_fwd 同步流
B_SYNC_STREAM = None         # B worker recv_bwd 同步流

def init_model(model_config):
    model = nn.ModuleList()
    for i, j in model_config.items():
        if i == "em_tokn":
            mdl = nn.Embedding(j[0], j[1])
        elif i == "em_pos":
            mdl = nn.Embedding(j[0], j[1])
        elif i == "ln":
            mdl = nn.LayerNorm(j[0])
        elif i == "lm_head":
            mdl = nn.Linear(j[0], j[1])
        elif re.search("decoder", i):
            mdl = Block(j[0], j[1])
        model.append(mdl)
    return model

# ================= WeightGradStore & Multi-Stream Autograd =================

class WeightGradStore:
    """
    存储延迟执行的 W (Weight Gradient) 计算任务。
    采用全局 W-Stream 异步执行，不阻塞主计算流。
    """
    cache = []  
    weight_grad_queue = queue.Queue() 
    split_bw = False

    @classmethod
    def put(cls, compute_func):
        if not cls.split_bw:
            # 退化为 1F1B，直接在当前默认流同步执行
            compute_func()
            return
        cls.cache.append(compute_func)

    @classmethod
    def flush(cls):
        if cls.cache:
            cls.weight_grad_queue.put(list(cls.cache))
            cls.cache = []

    @classmethod
    def pop(cls):
        if cls.weight_grad_queue.qsize() == 0:
            return
        
        # CPU 层面极快返回，任务被发射到 GLOBAL_W_STREAM 上异步执行
        with record_function("ZeroBubble_W_Dispatch"):
            stored_funcs = cls.weight_grad_queue.get()
            for func in stored_funcs:
                func()

    @classmethod
    def pop_all(cls):
        while cls.weight_grad_queue.qsize() > 0:
            cls.pop()

    @classmethod
    def clear(cls):
        cls.cache = []
        cls.weight_grad_queue = queue.Queue()
        cls.split_bw = False

# ================= Manual Backward Infrastructure (Path B) =================
# 完全绕开 autograd.backward()，手动逐层计算梯度。
# B (Input Gradient) 全部在 GLOBAL_B_STREAM 上执行。
# W (Weight Gradient) 通过闭包延迟到 GLOBAL_W_STREAM 上执行。

# ---------- forward_with_cache 独立函数（不修改 GPT.py）----------

def head_forward_with_cache(head, x):
    """MaskedAttention forward, 返回 (output, cache)"""
    B, T, C = x.shape
    q = head.query(x)
    k = head.key(x)
    v = head.value(x)
    d_k = q.shape[-1]
    scale = d_k ** 0.5
    scores = q @ k.transpose(-2, -1) / scale
    mask = head.tril[:T, :T]
    scores = scores.masked_fill(mask == 0, float('-inf'))
    attn_weights = F.softmax(scores, dim=-1)
    if head.training and head.dropout.p > 0:
        drop_mask = torch.bernoulli(torch.full_like(attn_weights, 1 - head.dropout.p))
        attn_dropped = attn_weights * drop_mask / (1 - head.dropout.p)
    else:
        drop_mask = None
        attn_dropped = attn_weights
    out = attn_dropped @ v
    cache = {
        'x': x, 'q': q, 'k': k, 'v': v,
        'scale': scale,
        'attn_weights': attn_weights,
        'drop_mask': drop_mask,
        'drop_p': head.dropout.p,
        'attn_dropped': attn_dropped,
    }
    return out, cache


def mha_forward_with_cache(mha, x):
    """MaskedMultiHeadAttention forward, 返回 (output, cache)"""
    head_outputs = []
    head_caches = []
    for h in mha.heads:
        out, cache = head_forward_with_cache(h, x)
        head_outputs.append(out)
        head_caches.append(cache)
    cat_out = torch.cat(head_outputs, dim=-1)
    proj_out = mha.proj(cat_out)
    if mha.training and mha.dropout.p > 0:
        proj_drop_mask = torch.bernoulli(torch.full_like(proj_out, 1 - mha.dropout.p))
        out = proj_out * proj_drop_mask / (1 - mha.dropout.p)
    else:
        proj_drop_mask = None
        out = proj_out
    cache = {
        'x': x,
        'head_caches': head_caches,
        'cat_out': cat_out,
        'proj_drop_mask': proj_drop_mask,
        'drop_p': mha.dropout.p,
    }
    return out, cache


def ffn_forward_with_cache(ff, x):
    """FeedForward forward, 返回 (output, cache)"""
    l1_out = ff.l1(x)
    gelu_out = F.gelu(l1_out)
    if ff.training and ff.dropout.p > 0:
        drop_mask = torch.bernoulli(torch.full_like(gelu_out, 1 - ff.dropout.p))
        dropped = gelu_out * drop_mask / (1 - ff.dropout.p)
    else:
        drop_mask = None
        dropped = gelu_out
    l2_out = ff.l2(dropped)
    cache = {
        'l1_input': x,
        'l1_out': l1_out,
        'gelu_out': gelu_out,
        'drop_mask': drop_mask,
        'drop_p': ff.dropout.p,
        'l2_input': dropped,
    }
    return l2_out, cache


def block_forward_with_cache(block, x):
    """Block forward, 返回 (output, cache)"""
    ln1_input = x
    ln1_out = block.ln1(x)
    mha_out, mha_cache = mha_forward_with_cache(block.mha, ln1_out)
    r1 = x + mha_out
    ln2_out = block.ln2(r1)
    ffn_out, ffn_cache = ffn_forward_with_cache(block.ff, ln2_out)
    out = r1 + ffn_out
    cache = {
        'ln1_input': ln1_input,
        'ln1_out': ln1_out,
        'mha_cache': mha_cache,
        'r1': r1,
        'ln2_out': ln2_out,
        'ffn_cache': ffn_cache,
    }
    return out, cache

# ---------- backward 工具函数 ----------

def _record_cache_stream(cache, stream):
    """递归地对 cache 中所有 tensor 调用 record_stream"""
    if isinstance(cache, torch.Tensor):
        cache.record_stream(stream)
    elif isinstance(cache, dict):
        for v in cache.values():
            _record_cache_stream(v, stream)
    elif isinstance(cache, (list, tuple)):
        for item in cache:
            _record_cache_stream(item, stream)


def _make_linear_w_closure(grad_output, input_tensor, weight_param, bias_param):
    """创建 Linear 层的 W 闭包"""
    b_done = torch.cuda.Event()
    b_done.record(GLOBAL_B_STREAM)

    def compute():
        GLOBAL_W_STREAM.wait_event(b_done)
        with torch.cuda.stream(GLOBAL_W_STREAM):
            with record_function("Manual_Backward_W"):
                with torch.no_grad():
                    grad_output.record_stream(GLOBAL_W_STREAM)
                    input_tensor.record_stream(GLOBAL_W_STREAM)
                    go = grad_output.reshape(-1, grad_output.shape[-1])
                    inp = input_tensor.reshape(-1, input_tensor.shape[-1])
                    gw = go.t().matmul(inp)
                    if weight_param.grad is None:
                        weight_param.grad = gw
                    else:
                        weight_param.grad += gw
                    if bias_param is not None:
                        gb = go.sum(dim=0)
                        if bias_param.grad is None:
                            bias_param.grad = gb
                        else:
                            bias_param.grad += gb
    return compute


def _make_ln_w_closure(grad_output, x_hat, ln_module):
    """创建 LayerNorm 层的 W 闭包"""
    b_done = torch.cuda.Event()
    b_done.record(GLOBAL_B_STREAM)

    def compute():
        GLOBAL_W_STREAM.wait_event(b_done)
        with torch.cuda.stream(GLOBAL_W_STREAM):
            with record_function("Manual_Backward_W"):
                with torch.no_grad():
                    grad_output.record_stream(GLOBAL_W_STREAM)
                    x_hat.record_stream(GLOBAL_W_STREAM)
                    C = grad_output.shape[-1]
                    d_gamma = (grad_output * x_hat).reshape(-1, C).sum(dim=0)
                    if ln_module.weight.grad is None:
                        ln_module.weight.grad = d_gamma
                    else:
                        ln_module.weight.grad += d_gamma
                    d_beta = grad_output.reshape(-1, C).sum(dim=0)
                    if ln_module.bias.grad is None:
                        ln_module.bias.grad = d_beta
                    else:
                        ln_module.bias.grad += d_beta
    return compute


def manual_layernorm_backward(grad_output, x, ln_module):
    """LayerNorm backward (B on current stream, W deferred)"""
    gamma = ln_module.weight
    eps = ln_module.eps
    dims = tuple(range(-len(ln_module.normalized_shape), 0))

    mean = x.mean(dim=dims, keepdim=True)
    var = x.var(dim=dims, unbiased=False, keepdim=True)
    std = torch.sqrt(var + eps)
    x_hat = (x - mean) / std

    d_x_hat = grad_output * gamma
    d_x = (1.0 / std) * (
        d_x_hat
        - d_x_hat.mean(dim=dims, keepdim=True)
        - x_hat * (d_x_hat * x_hat).mean(dim=dims, keepdim=True)
    )

    WeightGradStore.put(_make_ln_w_closure(grad_output, x_hat, ln_module))
    return d_x


def manual_linear_backward(grad_output, input_tensor, linear_module):
    """Linear backward (B on current stream, W deferred)"""
    d_input = grad_output.matmul(linear_module.weight)
    WeightGradStore.put(_make_linear_w_closure(
        grad_output, input_tensor, linear_module.weight,
        linear_module.bias if linear_module.bias is not None else None
    ))
    return d_input


def manual_gelu_backward(grad_output, x):
    """GELU (tanh approximation) backward"""
    k = math.sqrt(2.0 / math.pi)
    inner = k * (x + 0.044715 * x * x * x)
    tanh_inner = torch.tanh(inner)
    d_gelu = (0.5 * (1.0 + tanh_inner)
              + 0.5 * x * (1.0 - tanh_inner * tanh_inner) * k * (1.0 + 3.0 * 0.044715 * x * x))
    return grad_output * d_gelu


def manual_dropout_backward(grad_output, mask, p):
    """Dropout backward"""
    if mask is None:
        return grad_output
    return grad_output * mask / (1.0 - p)


def manual_softmax_backward(grad_output, softmax_output):
    """Softmax backward (last dim)"""
    s_dot_g = (softmax_output * grad_output).sum(dim=-1, keepdim=True)
    return softmax_output * (grad_output - s_dot_g)


def manual_head_backward(grad_output, cache, head_module):
    """单头 Attention backward (B on current stream, W deferred)"""
    x = cache['x']
    q, k, v = cache['q'], cache['k'], cache['v']
    scale = cache['scale']
    attn_weights = cache['attn_weights']
    drop_mask = cache['drop_mask']
    drop_p = cache['drop_p']
    attn_dropped = cache['attn_dropped']

    # out = attn_dropped @ v
    d_attn_dropped = grad_output @ v.transpose(-2, -1)
    d_v = attn_dropped.transpose(-2, -1) @ grad_output

    # dropout backward
    d_attn = manual_dropout_backward(d_attn_dropped, drop_mask, drop_p)

    # softmax backward
    d_scores = manual_softmax_backward(d_attn, attn_weights) / scale

    # scores = q @ k^T
    d_q = d_scores @ k
    d_k = d_scores.transpose(-2, -1) @ q

    # q = x @ W_q^T, etc. → B part
    d_x = (d_q @ head_module.query.weight
           + d_k @ head_module.key.weight
           + d_v @ head_module.value.weight)

    # W closure for Q, K, V (no bias)
    b_done = torch.cuda.Event()
    b_done.record(GLOBAL_B_STREAM)

    def compute_qkv_w():
        GLOBAL_W_STREAM.wait_event(b_done)
        with torch.cuda.stream(GLOBAL_W_STREAM):
            with record_function("Manual_Backward_W"):
                with torch.no_grad():
                    for t in (d_q, d_k, d_v, x):
                        t.record_stream(GLOBAL_W_STREAM)
                    x_flat = x.reshape(-1, x.shape[-1])

                gw_q = d_q.reshape(-1, d_q.shape[-1]).t().matmul(x_flat)
                if head_module.query.weight.grad is None:
                    head_module.query.weight.grad = gw_q
                else:
                    head_module.query.weight.grad += gw_q

                gw_k = d_k.reshape(-1, d_k.shape[-1]).t().matmul(x_flat)
                if head_module.key.weight.grad is None:
                    head_module.key.weight.grad = gw_k
                else:
                    head_module.key.weight.grad += gw_k

                gw_v = d_v.reshape(-1, d_v.shape[-1]).t().matmul(x_flat)
                if head_module.value.weight.grad is None:
                    head_module.value.weight.grad = gw_v
                else:
                    head_module.value.weight.grad += gw_v

    WeightGradStore.put(compute_qkv_w)
    return d_x


def manual_mha_backward(grad_output, cache, mha_module):
    """Multi-head Attention backward (B on current stream, W deferred)"""
    proj_drop_mask = cache['proj_drop_mask']
    drop_p = cache['drop_p']
    cat_out = cache['cat_out']
    head_caches = cache['head_caches']

    # dropout backward
    d_proj_out = manual_dropout_backward(grad_output, proj_drop_mask, drop_p)

    # proj backward
    d_cat_out = manual_linear_backward(d_proj_out, cat_out, mha_module.proj)

    # split per head
    head_size = head_caches[0]['q'].shape[-1]
    d_head_outs = d_cat_out.split(head_size, dim=-1)

    d_x = torch.zeros_like(head_caches[0]['x'])
    for i, head in enumerate(mha_module.heads):
        d_x += manual_head_backward(d_head_outs[i], head_caches[i], head)

    return d_x


def manual_ffn_backward(grad_output, cache, ff_module):
    """FeedForward backward (B on current stream, W deferred)"""
    l1_input = cache['l1_input']
    l1_out = cache['l1_out']
    drop_mask = cache['drop_mask']
    drop_p = cache['drop_p']
    l2_input = cache['l2_input']

    # l2 backward
    d_l2_input = manual_linear_backward(grad_output, l2_input, ff_module.l2)

    # dropout backward
    d_gelu_out = manual_dropout_backward(d_l2_input, drop_mask, drop_p)

    # gelu backward
    d_l1_out = manual_gelu_backward(d_gelu_out, l1_out)

    # l1 backward
    if isinstance(ff_module.l1, nn.Linear):
        d_x = manual_linear_backward(d_l1_out, l1_input, ff_module.l1)
    else:
        # LowRankLinear: y = x @ A @ B (+ bias)
        A, B = ff_module.l1.A, ff_module.l1.B
        h = l1_input @ A  # recompute intermediate
        d_h = d_l1_out @ B.t()
        d_x = d_h @ A.t()

        b_done = torch.cuda.Event()
        b_done.record(GLOBAL_B_STREAM)

        def compute_lowrank_w():
            GLOBAL_W_STREAM.wait_event(b_done)
            with torch.cuda.stream(GLOBAL_W_STREAM):
                with record_function("Manual_Backward_W"):
                    with torch.no_grad():
                        for t in (l1_input, d_l1_out, d_h, h):
                            t.record_stream(GLOBAL_W_STREAM)
                    gB = h.reshape(-1, h.shape[-1]).t().matmul(
                        d_l1_out.reshape(-1, d_l1_out.shape[-1]))
                    if ff_module.l1.B.grad is None:
                        ff_module.l1.B.grad = gB
                    else:
                        ff_module.l1.B.grad += gB
                    gA = l1_input.reshape(-1, l1_input.shape[-1]).t().matmul(
                        d_h.reshape(-1, d_h.shape[-1]))
                    if ff_module.l1.A.grad is None:
                        ff_module.l1.A.grad = gA
                    else:
                        ff_module.l1.A.grad += gA
                    if ff_module.l1.bias is not None:
                        gb = d_l1_out.reshape(-1, d_l1_out.shape[-1]).sum(dim=0)
                        if ff_module.l1.bias.grad is None:
                            ff_module.l1.bias.grad = gb
                        else:
                            ff_module.l1.bias.grad += gb

        WeightGradStore.put(compute_lowrank_w)

    return d_x


def manual_block_backward(grad_output, cache, block):
    """Block backward (B on current stream, W deferred)"""
    # out = r1 + ffn_out
    d_ffn_out = grad_output

    # FFN backward
    d_ln2_out = manual_ffn_backward(d_ffn_out, cache['ffn_cache'], block.ff)

    # LN2 backward
    d_r1_from_ln2 = manual_layernorm_backward(d_ln2_out, cache['r1'], block.ln2)

    # residual: d_r1 = d_out + d_r1_from_ln2
    d_r1 = grad_output + d_r1_from_ln2

    # MHA backward
    d_ln1_out = manual_mha_backward(d_r1, cache['mha_cache'], block.mha)

    # LN1 backward
    d_x_from_ln1 = manual_layernorm_backward(d_ln1_out, cache['ln1_input'], block.ln1)

    # residual: d_x = d_r1 + d_x_from_ln1
    return d_r1 + d_x_from_ln1


def manual_cross_entropy_backward(logits_transposed, labels):
    """
    Cross-entropy backward.
    logits_transposed: (B, vs, T) — cached_output.transpose(-2, -1)
    labels: (B, T)
    Returns: (loss_tensor, d_cached_output of shape (B, T, vs))
    """
    B_sz, C, T = logits_transposed.shape

    loss = F.cross_entropy(logits_transposed, labels)

    probs = F.softmax(logits_transposed.detach(), dim=1)
    d_logits = probs
    d_logits.scatter_(1, labels.unsqueeze(1),
                      d_logits.gather(1, labels.unsqueeze(1)) - 1.0)
    d_logits /= (B_sz * T)

    return loss, d_logits.transpose(-2, -1)

# ================= Distributed Setup =================
env_dict = {
    key: os.environ[key]
    for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
}
dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=300))
global_rank = int(os.environ["RANK"])

def get_device():
    local_rank = int(os.getenv('LOCAL_RANK', 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return f'cuda:{local_rank}'
    return 'cpu'

DEVICE = get_device()

# 初始化双流计算池 + B/W 专属流
if torch.cuda.is_available():
    COMPUTE_STREAM = torch.cuda.Stream(device=DEVICE)
    GLOBAL_B_STREAM = torch.cuda.Stream(device=DEVICE)
    GLOBAL_W_STREAM = torch.cuda.Stream(device=DEVICE)
    SYNC_STREAM = torch.cuda.Stream(device=DEVICE)  # 用于 recv 同步，避免 legacy default stream
    B_SYNC_STREAM = torch.cuda.Stream(device=DEVICE)  # B worker 的 recv 同步流

world_size = dist.get_world_size()
model_parallel_size = 4
data_parallel_size = world_size // model_parallel_size

model_parallel_groups = [
    dist.new_group(list(range(i * model_parallel_size, (i + 1) * model_parallel_size)))
    for i in range(data_parallel_size)
]
data_parallel_groups = [
    dist.new_group(list(range(i, world_size, model_parallel_size)))
    for i in range(model_parallel_size)
]

model_parallel_group = model_parallel_groups[global_rank // model_parallel_size]
data_parallel_group = data_parallel_groups[global_rank % model_parallel_size]

# 方向分离 P2P 通信组：每对相邻 rank 各建 fwd/bwd 两个独立 communicator
# 保证每个 communicator 内只有单方向操作（全 send 或全 recv），消除 FIFO 环形依赖
_fwd_groups = {}
_bwd_groups = {}
for dp in range(data_parallel_size):
    base = dp * model_parallel_size
    for i in range(model_parallel_size - 1):
        pair = (base + i, base + i + 1)
        _fwd_groups[pair] = dist.new_group(list(pair))
        _bwd_groups[pair] = dist.new_group(list(pair))

# Eager NCCL communicator 初始化：用 P2P 路径触发 comm init（与训练循环完全相同的 batch_isend_irecv 路径）
dist.barrier()
for dp in range(data_parallel_size):
    base = dp * model_parallel_size
    for i in range(model_parallel_size - 1):
        pair = (base + i, base + i + 1)
        _init_dummy = torch.zeros(1, device=DEVICE)
        # Init fwd_group via P2P
        if global_rank == pair[0]:
            _op = dist.P2POp(dist.isend, _init_dummy, pair[1], group=_fwd_groups[pair])
            _reqs = dist.batch_isend_irecv([_op])
            for _r in _reqs: _r.wait()
        elif global_rank == pair[1]:
            _op = dist.P2POp(dist.irecv, _init_dummy, pair[0], group=_fwd_groups[pair])
            _reqs = dist.batch_isend_irecv([_op])
            for _r in _reqs: _r.wait()
        dist.barrier()
        # Init bwd_group via P2P
        if global_rank == pair[1]:
            _op = dist.P2POp(dist.isend, _init_dummy, pair[0], group=_bwd_groups[pair])
            _reqs = dist.batch_isend_irecv([_op])
            for _r in _reqs: _r.wait()
        elif global_rank == pair[0]:
            _op = dist.P2POp(dist.irecv, _init_dummy, pair[1], group=_bwd_groups[pair])
            _reqs = dist.batch_isend_irecv([_op])
            for _r in _reqs: _r.wait()
        dist.barrier()
del _init_dummy

# 为当前 rank 确定各方向使用的 group
_pipeline_base = (global_rank // model_parallel_size) * model_parallel_size
_pipeline_rank = global_rank - _pipeline_base

send_fwd_group = None
recv_fwd_group = None
send_bwd_group = None
recv_bwd_group = None

if _pipeline_rank < model_parallel_size - 1:       # not last
    _next_pair = (global_rank, _pipeline_base + _pipeline_rank + 1)
    send_fwd_group = _fwd_groups[_next_pair]
    recv_bwd_group = _bwd_groups[_next_pair]
if _pipeline_rank > 0:                              # not first
    _prev_pair = (_pipeline_base + _pipeline_rank - 1, global_rank)
    recv_fwd_group = _fwd_groups[_prev_pair]
    send_bwd_group = _bwd_groups[_prev_pair]

# ================= P2P Communication =================
def p2p_send_forward(tensor, mb_idx):
    dst = global_rank + 1
    tag = mb_idx
    send_buf = tensor.detach().clone().contiguous()
    op = dist.P2POp(dist.isend, send_buf, dst, group=send_fwd_group, tag=tag)
    return op, send_buf

def p2p_recv_forward(mb_idx, device):
    src = global_rank - 1
    tag = mb_idx
    buf = torch.zeros(
        batch_size // num_microbatches, sequence_len, emb_size,
        device=device, dtype=torch.float32
    )
    op = dist.P2POp(dist.irecv, buf, src, group=recv_fwd_group, tag=tag)
    return op, buf

def p2p_send_backward(tensor, mb_idx):
    dst = global_rank - 1
    tag = 1000 + mb_idx
    send_buf = tensor.detach().clone().contiguous()
    op = dist.P2POp(dist.isend, send_buf, dst, group=send_bwd_group, tag=tag)
    return op, send_buf

def p2p_recv_backward(mb_idx, device):
    src = global_rank + 1
    tag = 1000 + mb_idx
    buf = torch.zeros(
        batch_size // num_microbatches, sequence_len, emb_size,
        device=device, dtype=torch.float32
    )
    op = dist.P2POp(dist.irecv, buf, src, group=recv_bwd_group, tag=tag)
    return op, buf

def execute_p2p_ops(ops_list):
    if not ops_list:
        return
    reqs = dist.batch_isend_irecv(ops_list)
    for req in reqs:
        req.wait()

# ================= Stage Class =================
class Stage:
    def __init__(self, ID, model, model_idx, learning_rate, device, batch_size):
        self.stage_ID = ID
        self.rank_in_pipeline = ID - 1
        self.device = device
        self.model_idx = model_idx
        self.is_training = True
        self.micro_batch_size = batch_size // num_microbatches

        if self.stage_ID == 1:
            self.token_embedding = nn.Embedding(vs, emb_size)
            self.position_embedding = nn.Embedding(sequence_len, emb_size)
            self.sub_model = nn.Sequential(*[model[i] for i in range(2, len(self.model_idx))])
            self.sub_model_opt = nn.Sequential(*[model[i] for i in model_idx])
            self.optimizer = optim.Adam(self.sub_model_opt.parameters(), lr=learning_rate)
        else:
            self.sub_model = nn.Sequential(*[model[i] for i in model_idx])
            self.optimizer = optim.Adam(self.sub_model.parameters(), lr=learning_rate)

        self.fwd_cache = {}
        self.input_cache = {}
        self._send_bufs = []
        self._fwd_done_events = {}

    def to(self, device):
        if self.stage_ID == 1:
            self.token_embedding.to(device)
            self.position_embedding.to(device)
        self.sub_model.to(device)

    def train(self):
        self.sub_model.train()

    def zero_grad(self):
        self.optimizer.zero_grad()
        self.fwd_cache.clear()
        self.input_cache.clear()
        self._send_bufs.clear()
        self._fwd_done_events.clear()

    def forward_compute(self, mb_idx, micro_input=None):
        if self.stage_ID == 1:
            x = micro_input
            B, T = x.shape
            pos = torch.arange(0, T, dtype=torch.long, device=x.device)
            with torch.no_grad():
                tok_emb = self.token_embedding(x)
                pos_emb = self.position_embedding(pos)
                x_emb = tok_emb + pos_emb
                layer_caches = []
                h = x_emb
                for module in self.sub_model:
                    h, cache = block_forward_with_cache(module, h)
                    layer_caches.append(('block', cache))
            self.fwd_cache[mb_idx] = (h, layer_caches)
            evt = torch.cuda.Event()
            evt.record()
            self._fwd_done_events[mb_idx] = evt
            return h
        return None

    def forward_compute_with_input(self, mb_idx, recv_buf):
        x = recv_buf
        with torch.no_grad():
            layer_caches = []
            h = x
            for module in self.sub_model:
                if isinstance(module, Block):
                    h, cache = block_forward_with_cache(module, h)
                    layer_caches.append(('block', cache))
                elif isinstance(module, nn.LayerNorm):
                    layer_caches.append(('ln', h))
                    h = module(h)
                elif isinstance(module, nn.Linear):
                    layer_caches.append(('linear', h))
                    h = module(h)
        self.input_cache[mb_idx] = x
        self.fwd_cache[mb_idx] = (h, layer_caches)
        evt = torch.cuda.Event()
        evt.record()
        self._fwd_done_events[mb_idx] = evt
        return h

    def backward_compute(self, mb_idx, grad_or_label):
        cached_output, layer_caches = self.fwd_cache.pop(mb_idx)
        loss_val = None

        # Sync: B_STREAM waits for this mb's forward completion + calling stream data
        fwd_evt = self._fwd_done_events.pop(mb_idx, None)
        if fwd_evt is not None:
            GLOBAL_B_STREAM.wait_event(fwd_evt)
        data_ready = torch.cuda.Event()
        data_ready.record()
        GLOBAL_B_STREAM.wait_event(data_ready)

        with torch.cuda.stream(GLOBAL_B_STREAM):
            with record_function("Manual_Backward_B"):
                with torch.no_grad():
                    _record_cache_stream(layer_caches, GLOBAL_B_STREAM)
                    cached_output.record_stream(GLOBAL_B_STREAM)

                    if self.stage_ID == model_parallel_size:
                        logits = cached_output.transpose(-2, -1)
                        loss_val, grad = manual_cross_entropy_backward(logits, grad_or_label)
                    else:
                        grad = grad_or_label
                        grad.record_stream(GLOBAL_B_STREAM)

                    for i in reversed(range(len(layer_caches))):
                        layer_type, layer_cache = layer_caches[i]
                        module = self.sub_model[i]
                        if layer_type == 'block':
                            grad = manual_block_backward(grad, layer_cache, module)
                        elif layer_type == 'ln':
                            grad = manual_layernorm_backward(grad, layer_cache, module)
                        elif layer_type == 'linear':
                            grad = manual_linear_backward(grad, layer_cache, module)

        # Record B done event (不在这里同步 COMPUTE_STREAM，让 F/B 可并发)
        self._b_done_event = torch.cuda.Event()
        self._b_done_event.record(GLOBAL_B_STREAM)

        self.input_cache.pop(mb_idx, None)
        if self.stage_ID == 1:
            return loss_val, None
        else:
            return loss_val, grad

    def all_reduce_gradients(self):
        if data_parallel_size > 1:
            for param in self.optimizer.param_groups[0]['params']:
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=data_parallel_group)
                    param.grad /= data_parallel_size

# ================= ZB-H1 Schedule (2-Stream + B/W Split) =================
def run_zb1p_iteration(stage, micro_inputs, micro_labels):
    pipeline_rank = stage.rank_in_pipeline
    is_first = (stage.stage_ID == 1)
    is_last = (stage.stage_ID == model_parallel_size)

    stage.zero_grad()
    WeightGradStore.clear()

    num_warmup = min(num_microbatches, model_parallel_size - pipeline_rank - 1)
    num_microbatches_remaining = num_microbatches - num_warmup

    recv_fwd_bufs = {}
    recv_bwd_bufs = {}
    pending_send_reqs = []  # 延迟等待的 send 请求

    fwd_step = 0
    bwd_step = 0

    _dbg = lambda msg: None  # debug 打印已关闭，需要时改回: print(f"[R{global_rank}] {msg}", flush=True)
    _dbg(f"run_zb1p_iteration: warmup={num_warmup}, remaining={num_microbatches_remaining}")

    # 同步: 确保 default stream 上的输入数据对所有计算流可见
    data_ready = torch.cuda.Event()
    data_ready.record()
    COMPUTE_STREAM.wait_event(data_ready)

    # === Phase 1: Warmup ===
    for wi in range(num_warmup):
        _dbg(f"WARMUP iter={wi} fwd_step={fwd_step}")
        fwd_stream = COMPUTE_STREAM
        with torch.cuda.stream(fwd_stream):
            if not is_first:
                ops = []
                op, buf = p2p_recv_forward(fwd_step, stage.device)
                ops.append(op)
                _dbg(f"  WARMUP recv_fwd({fwd_step}) WAIT...")
                execute_p2p_ops(ops)
                _dbg(f"  WARMUP recv_fwd({fwd_step}) DONE")
                recv_fwd_bufs[fwd_step] = buf

            if is_first:
                y = stage.forward_compute(fwd_step, micro_inputs[fwd_step])
            else:
                y = stage.forward_compute_with_input(fwd_step, recv_fwd_bufs.pop(fwd_step))
            _dbg(f"  WARMUP F({fwd_step}) DONE")

            if not is_last:
                op, sbuf = p2p_send_forward(y, fwd_step)
                stage._send_bufs.append(sbuf)
                reqs = dist.batch_isend_irecv([op])
                pending_send_reqs.extend(reqs)
                _dbg(f"  WARMUP send_fwd({fwd_step}) POSTED")
        fwd_step += 1

    # === B Worker Thread: 异步处理 recv_bwd wait + B + W + send_bwd ===
    b_task_queue = queue.Queue()
    pending_send_reqs_bwd = []   # B worker 的 send reqs（线程独立）
    send_bufs_bwd = []           # B worker 的 send buffer 引用

    def b_worker():
        while True:
            task = b_task_queue.get()
            if task is None:
                _dbg("B_WORKER: received stop signal")
                break
            bwd_step_t = task['bwd_step']
            recv_reqs = task['recv_reqs']
            b_data = task['data']

            _dbg(f"B_WORKER: B({bwd_step_t}) recv_bwd wait... (reqs={len(recv_reqs)})")
            for req in recv_reqs:
                req.wait()
            _dbg(f"B_WORKER: B({bwd_step_t}) recv_bwd DONE")

            # B + W inline（split_bw=False）
            WeightGradStore.split_bw = False
            _dbg(f"B_WORKER: B({bwd_step_t}) backward START")
            loss_val, input_grad = stage.backward_compute(bwd_step_t, b_data)
            _dbg(f"B_WORKER: B({bwd_step_t}) backward DONE")

            # send_bwd on B_STREAM
            if not is_first and input_grad is not None:
                with torch.cuda.stream(GLOBAL_B_STREAM):
                    op, sbuf = p2p_send_backward(input_grad, bwd_step_t)
                    send_bufs_bwd.append(sbuf)
                    reqs = dist.batch_isend_irecv([op])
                    pending_send_reqs_bwd.extend(reqs)
                    _dbg(f"B_WORKER: send_bwd({bwd_step_t}) POSTED")

    b_thread = threading.Thread(target=b_worker, daemon=True)
    b_thread.start()

    # === Phase 2: Steady (F/B 真正并发: F 在主线程, B 在后台线程) ===
    pending_fwd_recv_reqs = []
    pending_bwd_recv_reqs = []

    # 预发射第一轮 Steady 的 recv
    if num_microbatches_remaining > 0:
        if not is_first:
            op, buf = p2p_recv_forward(fwd_step, stage.device)
            recv_fwd_bufs[fwd_step] = buf
            pending_fwd_recv_reqs = list(dist.batch_isend_irecv([op]))
        if not is_last:
            op, rbuf = p2p_recv_backward(bwd_step, stage.device)
            recv_bwd_bufs[bwd_step] = rbuf
            pending_bwd_recv_reqs = list(dist.batch_isend_irecv([op]))

    for i in range(num_microbatches_remaining):
        last_iteration = (i == num_microbatches_remaining - 1)
        _dbg(f"STEADY[{i}]: start, fwd_step={fwd_step}, bwd_step={bwd_step}")

        # ① 主线程: 等 recv_fwd
        _dbg(f"STEADY[{i}]: wait recv_fwd... (reqs={len(pending_fwd_recv_reqs)})")
        for req in pending_fwd_recv_reqs:
            req.wait()
        pending_fwd_recv_reqs = []
        _dbg(f"STEADY[{i}]: recv_fwd DONE")

        # ② 主线程: F(N) on COMPUTE_STREAM
        _dbg(f"STEADY[{i}]: F({fwd_step}) START")
        with torch.cuda.stream(COMPUTE_STREAM):
            if is_first:
                y = stage.forward_compute(fwd_step, micro_inputs[fwd_step])
            else:
                y = stage.forward_compute_with_input(fwd_step, recv_fwd_bufs.pop(fwd_step))
            if not is_last:
                op, sbuf = p2p_send_forward(y, fwd_step)
                stage._send_bufs.append(sbuf)
                reqs = dist.batch_isend_irecv([op])
                pending_send_reqs.extend(reqs)
        _dbg(f"STEADY[{i}]: F({fwd_step}) DONE")
        fwd_step += 1

        # ③ 保存当前 recv_bwd reqs，预发射下一轮 recv
        pending_bwd_recv_reqs_current = pending_bwd_recv_reqs
        pending_bwd_recv_reqs = []

        _dbg(f"STEADY[{i}]: pre-post recv, last_iter={last_iteration}")
        if not last_iteration:
            if not is_first:
                op, buf = p2p_recv_forward(fwd_step, stage.device)
                recv_fwd_bufs[fwd_step] = buf
                pending_fwd_recv_reqs = list(dist.batch_isend_irecv([op]))
            if not is_last:
                op, rbuf = p2p_recv_backward(bwd_step + 1, stage.device)
                recv_bwd_bufs[bwd_step + 1] = rbuf
                pending_bwd_recv_reqs = list(dist.batch_isend_irecv([op]))
        elif num_warmup > 0:
            if not is_last:
                op, rbuf = p2p_recv_backward(bwd_step + 1, stage.device)
                recv_bwd_bufs[bwd_step + 1] = rbuf
                pending_bwd_recv_reqs = list(dist.batch_isend_irecv([op]))
        _dbg(f"STEADY[{i}]: pre-post DONE")

        # ④ 提交 B 任务到后台线程（异步！主线程立刻 loop 回 F）
        if is_last:
            b_data = micro_labels[bwd_step]
        else:
            b_data = recv_bwd_bufs.pop(bwd_step)
        _dbg(f"STEADY[{i}]: submit B({bwd_step}) to queue")
        b_task_queue.put({
            'bwd_step': bwd_step,
            'recv_reqs': pending_bwd_recv_reqs_current,
            'data': b_data,
        })
        bwd_step += 1
        # 主线程立即 loop → F(N+1)，B(M) 在后台线程中与 F(N+1) GPU 并发！

    # === Phase 3: Cooldown (B only, 全部提交到后台线程) ===
    _dbg("COOLDOWN: start")
    for i in range(num_warmup):
        pending_bwd_recv_reqs_current = pending_bwd_recv_reqs
        pending_bwd_recv_reqs = []

        if i < num_warmup - 1 and not is_last:
            op, rbuf = p2p_recv_backward(bwd_step + 1, stage.device)
            recv_bwd_bufs[bwd_step + 1] = rbuf
            pending_bwd_recv_reqs = list(dist.batch_isend_irecv([op]))

        if is_last:
            b_data = micro_labels[bwd_step]
        else:
            b_data = recv_bwd_bufs.pop(bwd_step)
        _dbg(f"COOLDOWN[{i}]: submit B({bwd_step})")
        b_task_queue.put({
            'bwd_step': bwd_step,
            'recv_reqs': pending_bwd_recv_reqs_current,
            'data': b_data,
        })
        bwd_step += 1

    # === Cleanup ===
    _dbg("CLEANUP: sending stop signal to B worker")
    b_task_queue.put(None)
    _dbg("CLEANUP: waiting for B thread to join...")
    b_thread.join()
    _dbg("CLEANUP: B thread joined")

    # 等待所有 send 请求
    _dbg(f"CLEANUP: wait fwd sends ({len(pending_send_reqs)})")
    for req in pending_send_reqs:
        req.wait()
    _dbg(f"CLEANUP: wait bwd sends ({len(pending_send_reqs_bwd)})")
    for req in pending_send_reqs_bwd:
        req.wait()
    _dbg("CLEANUP: all sends done")

    # 发射剩余的 W 任务
    WeightGradStore.pop_all()

    # ================= 同步屏障 =================
    torch.cuda.current_stream().wait_stream(COMPUTE_STREAM)
    torch.cuda.current_stream().wait_stream(GLOBAL_B_STREAM)
    if GLOBAL_W_STREAM is not None:
        torch.cuda.current_stream().wait_stream(GLOBAL_W_STREAM)


# ================= Data Setup & Execution Loop =================
raw_datasets = load_dataset('code_search_net', 'python')
datasets = raw_datasets['train'].filter(lambda x: 'apache/spark' in x['repository_name'])
tok = char_tokenizer(datasets['whole_func_string'])
vs = len(tok.char2ind)

model_config = {
    "em_tokn": [vs, emb_size],
    "em_pos": [sequence_len, emb_size],
    **{f"decoder{i}": [emb_size, head_size] for i in range(1, n_layer + 1)},
    "ln": [emb_size],
    "lm_head": [emb_size, vs]
}

gpt = init_model(model_config=model_config)

model_idx1 = [0, 1, 2, 3, 4, 5]
model_idx2 = [6, 7, 8, 9]
model_idx3 = [10, 11, 12, 13]
model_idx4 = [14, 15, 16, 17, 18, 19]

rank_to_stage = {
    0: 1, 1: 2, 2: 3, 3: 4,
    4: 1, 5: 2, 6: 3, 7: 4,
}

stage_id = rank_to_stage[global_rank]
if stage_id == 1:
    m_idx = model_idx1
elif stage_id == 2:
    m_idx = model_idx2
elif stage_id == 3:
    m_idx = model_idx3
else:
    m_idx = model_idx4

my_stage = Stage(stage_id, gpt, m_idx, learning_rate, DEVICE, batch_size)
my_stage.to(DEVICE)
del gpt
gc.collect()

if global_rank == 0:
    print(f"ZB-H1 2-Stream + B/W Split initialized: {model_parallel_size} stages")

tokenized = datasets.train_test_split(test_size=0.1, seed=1024, shuffle=True)
if global_rank != 0: dist.barrier()
tokenized = tokenized.map(process, batched=True, remove_columns=datasets.column_names)
if global_rank == 0: dist.barrier()
tokenized.set_format(type='torch', device=DEVICE)

train_sampler = DistributedSampler(
    dataset=tokenized['train'], num_replicas=data_parallel_size, rank=global_rank // model_parallel_size, shuffle=True
) if data_parallel_size > 1 else None

train_loader = DataLoader(dataset=tokenized['train'], batch_size=batch_size, sampler=train_sampler, num_workers=0)

for epoch in range(epochs):
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)

    iterator = enumerate(train_loader, 0)
    
    # 仅在 global_rank == 0 时使用 tqdm 包装，自动计算并打印 it/s
    if global_rank == 0:
        iterator = tqdm(iterator, total=len(train_loader))
    
    for i, data in iterator:
        dist.barrier()
        inputs, labels = data['inputs'].to(DEVICE), data['labels'].to(DEVICE)

        micro_inputs = torch.chunk(inputs, num_microbatches)
        micro_labels = torch.chunk(labels, num_microbatches)

        profiler_context = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
            profile_memory=False,
            on_trace_ready=torch.profiler.tensorboard_trace_handler(f'./profiler_zb1p_ms1/rank{global_rank}')
        ) if i == 30 else contextlib.nullcontext()     

        with profiler_context:
            run_zb1p_iteration(my_stage, micro_inputs, micro_labels)

            if my_stage.is_training:
                my_stage.all_reduce_gradients()
                my_stage.optimizer.step()

        dist.barrier()