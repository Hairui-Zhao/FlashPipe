"""
单线程多流实现
F和B在一个流上面
W在另外一个流上面

    cd orion-docker/ourgpipe
    source /home/bingxing2/home/scx9kvs/mxy/env.sh
    conda activate pai-megatron

torchrun \
    --nnodes=1 \
    --node_rank=0 \
    --nproc_per_node=4 \
    --master_addr="127.0.0.1" \
    --master_port=1231 \
    zerobubble_ms.py
python -c "from merge_profile import merge_chrome_traces; merge_chrome_traces(input_dir='./profiler_zb1p_ms', output_file='./profiler_zb1p_ms/profiler_zb1p_ms.json')"

    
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
GLOBAL_W_STREAM = None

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

class BubbleLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias=None):
        ctx.save_for_backward(input, weight, bias)
        output = input.matmul(weight.t())
        if bias is not None:
            output += bias
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None

        default_stream = torch.cuda.current_stream()
        
        # 1. 计算 B (Input Gradient) - 在默认流上立即计算
        if ctx.needs_input_grad[0]:
            with record_function("Bubble_Backward_B"):
                grad_input = grad_output.matmul(weight)

        # 2. 创建 CUDA Event，确保 B 计算完成后再进行 W 计算
        b_done_event = torch.cuda.Event()
        b_done_event.record(default_stream)

        # 3. 定义 W (Weight Gradient) 的计算闭包
        def compute_w_grad():
            global GLOBAL_W_STREAM
            # W 流必须等待主流的 B 计算和显存操作完成
            GLOBAL_W_STREAM.wait_event(b_done_event)
            
            with torch.cuda.stream(GLOBAL_W_STREAM):
                with record_function("Bubble_Backward_W_Async"):
                    with torch.no_grad():
                        # 【核心防踩坑】：显式接管显存生命周期
                        # 防止由于异步计算，导致外层 PyTorch 显存分配器提前回收 input 和 grad_output
                        input.record_stream(GLOBAL_W_STREAM)
                        grad_output.record_stream(GLOBAL_W_STREAM)

                        input_reshaped = input.reshape(-1, input.shape[-1])
                        grad_output_reshaped = grad_output.reshape(-1, grad_output.shape[-1])

                        if ctx.needs_input_grad[1]:
                            gw = grad_output_reshaped.t().matmul(input_reshaped)
                            if weight.grad is None:
                                weight.grad = gw
                            else:
                                weight.grad += gw
                        
                        if bias is not None and ctx.needs_input_grad[2]:
                            gb = grad_output_reshaped.sum(dim=0)
                            if bias.grad is None:
                                bias.grad = gb
                            else:
                                bias.grad += gb

        WeightGradStore.put(compute_w_grad)
        return grad_input, None, None

class BubbleLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input):
        return BubbleLinearFunction.apply(input, self.weight, self.bias)

def convert_to_bubble_model(module):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            new_layer = BubbleLinear(child.in_features, child.out_features, child.bias is not None)
            new_layer.weight.data = child.weight.data
            if child.bias is not None:
                new_layer.bias.data = child.bias.data
            setattr(module, name, new_layer)
        else:
            convert_to_bubble_model(child)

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

# 初始化 W 专属 CUDA 流
if torch.cuda.is_available():
    GLOBAL_W_STREAM = torch.cuda.Stream(device=DEVICE)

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

# ================= P2P Communication =================
def p2p_send_forward(tensor, mb_idx):
    dst = global_rank + 1
    tag = mb_idx
    send_buf = tensor.detach().clone().contiguous()
    op = dist.P2POp(dist.isend, send_buf, dst, group=model_parallel_group, tag=tag)
    return op, send_buf

def p2p_recv_forward(mb_idx, device):
    src = global_rank - 1
    tag = mb_idx
    buf = torch.zeros(
        batch_size // num_microbatches, sequence_len, emb_size,
        device=device, dtype=torch.float32
    )
    op = dist.P2POp(dist.irecv, buf, src, group=model_parallel_group, tag=tag)
    return op, buf

def p2p_send_backward(tensor, mb_idx):
    dst = global_rank - 1
    tag = 1000 + mb_idx
    send_buf = tensor.detach().clone().contiguous()
    op = dist.P2POp(dist.isend, send_buf, dst, group=model_parallel_group, tag=tag)
    return op, send_buf

def p2p_recv_backward(mb_idx, device):
    src = global_rank + 1
    tag = 1000 + mb_idx
    buf = torch.zeros(
        batch_size // num_microbatches, sequence_len, emb_size,
        device=device, dtype=torch.float32
    )
    op = dist.P2POp(dist.irecv, buf, src, group=model_parallel_group, tag=tag)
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
            
            convert_to_bubble_model(self.sub_model)
            convert_to_bubble_model(self.sub_model_opt)
            self.optimizer = optim.Adam(self.sub_model_opt.parameters(), lr=learning_rate)
        else:
            self.sub_model = nn.Sequential(*[model[i] for i in model_idx])
            convert_to_bubble_model(self.sub_model)
            self.optimizer = optim.Adam(self.sub_model.parameters(), lr=learning_rate)

        self.fwd_cache = {}
        self.input_cache = {}
        self._send_bufs = []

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

    def forward_compute(self, mb_idx, micro_input=None):
        if self.stage_ID == 1:
            x = micro_input
            B, T = x.shape
            pos = torch.arange(0, T, dtype=torch.long, device=x.device)
            tok_emb = self.token_embedding(x)
            pos_emb = self.position_embedding(pos)
            x_emb = tok_emb + pos_emb
            self.input_cache[mb_idx] = x_emb
            y = self.sub_model(x_emb)
            y.retain_grad()
            self.fwd_cache[mb_idx] = y
            return y
        return None

    def forward_compute_with_input(self, mb_idx, recv_buf):
        x = recv_buf.requires_grad_(True)
        self.input_cache[mb_idx] = x
        y = self.sub_model(x)
        y.retain_grad()
        self.fwd_cache[mb_idx] = y
        return y

    def backward_compute(self, mb_idx, grad_or_label):
        cached_output = self.fwd_cache.pop(mb_idx)
        if self.stage_ID == model_parallel_size:
            logits = cached_output.transpose(-2, -1)
            loss = F.cross_entropy(logits, grad_or_label)
            loss.backward()
            cached_input = self.input_cache.pop(mb_idx)
            return loss.item(), cached_input.grad if cached_input.grad is not None else None
        elif self.stage_ID == 1:
            cached_output.backward(grad_or_label)
            self.input_cache.pop(mb_idx, None)
            return None, None
        else:
            cached_output.backward(grad_or_label)
            cached_input = self.input_cache.pop(mb_idx)
            return None, cached_input.grad

    def all_reduce_gradients(self):
        if data_parallel_size > 1:
            for param in self.optimizer.param_groups[0]['params']:
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=data_parallel_group)
                    param.grad /= data_parallel_size

# ================= ZB-H1 Schedule =================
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

    fwd_step = 0
    bwd_step = 0

    # === Phase 1: Warmup ===
    for _ in range(num_warmup):
        if not is_first:
            ops = []
            op, buf = p2p_recv_forward(fwd_step, stage.device)
            ops.append(op)
            execute_p2p_ops(ops)
            recv_fwd_bufs[fwd_step] = buf

        if is_first:
            y = stage.forward_compute(fwd_step, micro_inputs[fwd_step])
        else:
            y = stage.forward_compute_with_input(fwd_step, recv_fwd_bufs.pop(fwd_step))

        if not is_last:
            ops = []
            op, sbuf = p2p_send_forward(y, fwd_step)
            stage._send_bufs.append(sbuf)
            ops.append(op)
            execute_p2p_ops(ops)
        fwd_step += 1

    # === Phase 2: Steady ===
    for i in range(num_microbatches_remaining):
        last_iteration = (i == num_microbatches_remaining - 1)

        # --- Forward ---
        if not is_first:
            ops = []
            op, buf = p2p_recv_forward(fwd_step, stage.device)
            ops.append(op)
            execute_p2p_ops(ops)
            recv_fwd_bufs[fwd_step] = buf

        if is_first:
            y = stage.forward_compute(fwd_step, micro_inputs[fwd_step])
        else:
            y = stage.forward_compute_with_input(fwd_step, recv_fwd_bufs.pop(fwd_step))

        ops = []
        if not is_last:
            op, sbuf = p2p_send_forward(y, fwd_step)
            stage._send_bufs.append(sbuf)
            ops.append(op)
        if not is_last:
            op, rbuf = p2p_recv_backward(bwd_step, stage.device)
            recv_bwd_bufs[bwd_step] = rbuf
            ops.append(op)
        execute_p2p_ops(ops)
        fwd_step += 1

        # --- Backward (B) ---
        WeightGradStore.split_bw = (i < pipeline_rank or last_iteration) and pipeline_rank > 0

        if is_last:
            loss_val, input_grad = stage.backward_compute(bwd_step, micro_labels[bwd_step])
            if loss_val is not None and global_rank == world_size - 1:
                print(f"  MB {bwd_step} Loss: {loss_val:.4f}", flush=True)
        else:
            grad = recv_bwd_bufs.pop(bwd_step)
            loss_val, input_grad = stage.backward_compute(bwd_step, grad)

        if WeightGradStore.split_bw:
            WeightGradStore.flush()

        # --- Communicate B & Execute W Async ---
        if last_iteration:
            if not is_first and input_grad is not None:
                ops = []
                op, sbuf = p2p_send_backward(input_grad, bwd_step)
                stage._send_bufs.append(sbuf)
                ops.append(op)
                execute_p2p_ops(ops)
            # 异步发射 W 计算到 GLOBAL_W_STREAM
            if i >= pipeline_rank > 0:
                WeightGradStore.pop()
        else:
            if not is_first and input_grad is not None:
                ops = []
                op, sbuf = p2p_send_backward(input_grad, bwd_step)
                stage._send_bufs.append(sbuf)
                ops.append(op)
                execute_p2p_ops(ops)

        bwd_step += 1

    # === Phase 3: Cooldown ===
    for i in range(num_warmup):
        if not is_last:
            ops = []
            op, rbuf = p2p_recv_backward(bwd_step, stage.device)
            recv_bwd_bufs[bwd_step] = rbuf
            ops.append(op)
            execute_p2p_ops(ops)

        WeightGradStore.split_bw = pipeline_rank > 0

        if is_last:
            loss_val, input_grad = stage.backward_compute(bwd_step, micro_labels[bwd_step])
            if loss_val is not None and global_rank == world_size - 1:
                print(f"  MB {bwd_step} Loss: {loss_val:.4f}", flush=True)
        else:
            grad = recv_bwd_bufs.pop(bwd_step)
            loss_val, input_grad = stage.backward_compute(bwd_step, grad)

        if not is_first and input_grad is not None:
            ops = []
            op, sbuf = p2p_send_backward(input_grad, bwd_step)
            stage._send_bufs.append(sbuf)
            ops.append(op)
            execute_p2p_ops(ops)

        if WeightGradStore.split_bw:
            WeightGradStore.flush()
            if num_microbatches_remaining + i >= pipeline_rank:
                # 异步发射 W 计算到 GLOBAL_W_STREAM
                WeightGradStore.pop()

        bwd_step += 1

    # 发射剩余的 W 任务
    WeightGradStore.pop_all()

    # ================= 极其重要的同步屏障 =================
    # 在进行 Optimizer Step 前，主干流必须等待 W 流计算完成，否则会更新出纯噪声或 NaN！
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
    print(f"ZB-H1 Multi-Stream initialized: {model_parallel_size} stages")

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
            record_shapes=True,
            with_stack=True,
            profile_memory=True,
            on_trace_ready=torch.profiler.tensorboard_trace_handler(f'./profiler_zb1p_ms/rank{global_rank}')
        ) if i == 30 else contextlib.nullcontext()     

        with profiler_context:
            run_zb1p_iteration(my_stage, micro_inputs, micro_labels)

            if my_stage.is_training:
                my_stage.all_reduce_gradients()
                my_stage.optimizer.step()

        dist.barrier()