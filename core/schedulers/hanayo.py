"""
Hanayo 双向流水线调度器

实现 Hanayo 双向流水线调度策略：
- Wave A: 正向流水线 (stage1 -> stage2 -> ... -> stageN)
- Wave B: 反向流水线 (stageN -> ... -> stage2 -> stage1)
- decoder 层在两个 wave 间共享，有效利用 pipeline bubble

调度模式:
  Phase 1: Wave A warmup forward
  Phase 2: 剩余 Wave A fwd 与 Wave B fwd 交错
  Phase 3: 剩余 Wave B fwd 与 Wave B bwd 交错
  Phase 4: Wave A bwd cooldown + Wave B bwd

通信方式：使用 batch_isend_irecv 批量提交 P2P 操作。
"""

from typing import List, TYPE_CHECKING
import os
import time

import torch
from torch.profiler import record_function

from .base import BaseScheduler, SCHEDULER_REGISTRY
from ..comm import execute_p2p_ops, submit_p2p_ops

if TYPE_CHECKING:
    from ..stage import BaseStage
    from ..config import PipelineConfig


def build_hanayo_schedule(pipeline_rank: int, num_stages: int, num_mb: int):
    """构建 Hanayo 调度表

    Args:
        pipeline_rank: 当前 pipeline rank (0-indexed)
        num_stages: 总阶段数
        num_mb: micro-batch 数量

    Returns:
        调度表列表，每个元素为 (action, mb_idx)
        action: 'fA' (forward A), 'fB' (forward B), 'bA' (backward A), 'bB' (backward B)
    """
    schedule = []
    num_warmup_A = min(num_mb, num_stages - 1 - pipeline_rank)

    fA = fB = bA = bB = 0

    # Phase 1: Wave A warmup
    for _ in range(num_warmup_A):
        schedule.append(('fA', fA))
        fA += 1

    # Phase 2: 剩余 fA 与 fB 交错
    while fA < num_mb:
        schedule.append(('fA', fA))
        fA += 1
        if fB < num_mb:
            schedule.append(('fB', fB))
            fB += 1

    # Phase 3: 剩余 fB 与 bB 交错（fB 必须先于同 idx 的 bB）
    while fB < num_mb:
        schedule.append(('fB', fB))
        fB += 1
        if bB < num_mb:
            schedule.append(('bB', bB))
            bB += 1

    # Phase 4: bA cooldown + 剩余 bB
    while bA < num_mb or bB < num_mb:
        if bA < num_mb:
            schedule.append(('bA', bA))
            bA += 1
        if bB < num_mb:
            schedule.append(('bB', bB))
            bB += 1

    return schedule


def _hanayo_debug_enabled() -> bool:
    """是否启用 Hanayo 调试追踪日志"""
    return os.environ.get("HANAYO_DEBUG_TRACE", "0") == "1"



def _hanayo_debug_iter() -> int:
    """读取要追踪的 iteration（默认 0）"""
    try:
        return int(os.environ.get("HANAYO_DEBUG_ITER", "0"))
    except ValueError:
        return 0



def _trace_hanayo(debug: bool, message: str) -> None:
    """按需打印 Hanayo 追踪日志"""
    if debug:
        print(f"[HANAYO][{time.time():.6f}] {message}", flush=True)



def _get_comm_meta(global_rank: int, action: str, mb_idx: int):
    """返回 (recv_peer, send_peer, tag)"""
    if action == 'fA':
        return global_rank - 1, global_rank + 1, mb_idx
    if action == 'fB':
        return global_rank + 1, global_rank - 1, 2000 + mb_idx
    if action == 'bA':
        return global_rank + 1, global_rank - 1, 1000 + mb_idx
    if action == 'bB':
        return global_rank - 1, global_rank + 1, 3000 + mb_idx
    raise ValueError(f"Unknown hanayo action: {action}")


def _needs_recv(stage: 'BaseStage', action: str) -> bool:
    """判断当前步骤是否需要从 peer 接收 tensor"""
    wave = action[1]
    is_fwd = action[0] == 'f'
    if is_fwd:
        return not stage.is_entry(wave)
    else:
        return not stage.is_exit(wave)


def _needs_send_fwd(stage: 'BaseStage', wave: str) -> bool:
    """判断 forward 步骤是否需要 send"""
    return not stage.is_exit(wave)


def _needs_send_bwd(stage: 'BaseStage', wave: str) -> bool:
    """判断 backward 步骤是否需要 send"""
    return not stage.is_entry(wave)


def _get_recv_op(stage: 'BaseStage', action: str, mb_idx: int):
    """返回 (P2POp, buffer) 用于接收"""
    wave = action[1]
    is_fwd = action[0] == 'f'
    if is_fwd:
        if wave == 'A':
            return stage.p2p_forward_recv(mb_idx)
        else:
            return stage.p2p_forward_recv_B(mb_idx)
    else:
        if wave == 'A':
            return stage.p2p_backward_recv(mb_idx)
        else:
            return stage.p2p_backward_recv_B(mb_idx)


def _get_send_op(stage: 'BaseStage', action: str, tensor, mb_idx: int):
    """返回 (P2POp, send_buffer) 用于发送"""
    wave = action[1]
    is_fwd = action[0] == 'f'
    if is_fwd:
        if wave == 'A':
            return stage.p2p_forward_send(tensor, mb_idx)
        else:
            return stage.p2p_forward_send_B(tensor, mb_idx)
    else:
        if wave == 'A':
            return stage.p2p_backward_send(tensor, mb_idx)
        else:
            return stage.p2p_backward_send_B(tensor, mb_idx)


@SCHEDULER_REGISTRY.register("hanayo")
class HanayoScheduler(BaseScheduler):
    """Hanayo 双向流水线调度器

    特点:
    - 双向流水线，Wave A 和 Wave B 交错执行
    - decoder 层共享，减少参数量
    - 需要配合 GPTHanayoStage 使用
    - batch 会被拆成 2 * num_microbatches 份

    示例:
        scheduler = HanayoScheduler(config)
        scheduler.run_iteration(stage, micro_inputs, micro_labels, iteration, current_stage)
    """

    def __init__(self, config: 'PipelineConfig'):
        super().__init__(config)

    def run_iteration(
        self,
        stage: 'BaseStage',
        micro_inputs: List[torch.Tensor],
        micro_labels: List[torch.Tensor],
        iteration: int,
        current_stage: int
    ) -> None:
        """执行一次完整的 Hanayo 训练迭代（异步预取版）

        与独立 hanayo_naive.py 一致：
        - 当前步的 send 和下一步的 recv 合并为一次 batch_isend_irecv 异步提交
        - 下一步开始时等待上一步的异步 ops 完成
        - 避免同步串行导致的通信延迟

        注意：micro_inputs/micro_labels 应该已经是 2*num_microbatches 份，
        前半为 Wave A，后半为 Wave B。调用方需要负责拆分。
        """
        stage.zero_grad()

        pipeline_rank = current_stage - 1

        # 拆分 A/B 数据
        num_mb = self.num_microbatches
        micro_inputs_A = micro_inputs[:num_mb]
        micro_labels_A = micro_labels[:num_mb]
        micro_inputs_B = micro_inputs[num_mb:]
        micro_labels_B = micro_labels[num_mb:]

        schedule = build_hanayo_schedule(
            pipeline_rank, self.model_parallel_size, num_mb)

        debug_this_iter = (
            _hanayo_debug_enabled() and iteration == _hanayo_debug_iter())

        _trace_hanayo(
            debug_this_iter,
            f"iter={iteration} rank={stage.global_rank} stage={stage.stage_id} "
            f"pipeline_rank={pipeline_rank} schedule={schedule}"
        )

        recv_bufs = {'fA': {}, 'fB': {}, 'bA': {}, 'bB': {}}
        pending_reqs = []
        prefetched_recv = {}  # (action, mb_idx) -> buf
        send_buf_refs = []  # 保持 send buffer 引用，防止 GC

        for step_idx, (action, mb_idx) in enumerate(schedule):
            wave = action[1]  # 'A' or 'B'
            is_fwd = action[0] == 'f'
            is_entry = stage.is_entry(wave)
            is_exit = stage.is_exit(wave)

            recv_peer, send_peer, tag = _get_comm_meta(
                stage.global_rank, action, mb_idx)

            _trace_hanayo(
                debug_this_iter,
                f"iter={iteration} rank={stage.global_rank} stage={stage.stage_id} "
                f"action={action} mb={mb_idx} entry={is_entry} exit={is_exit} "
                f"recv_peer={recv_peer} send_peer={send_peer} tag={tag}"
            )

            # ---- 1. 等待上一步的异步 ops (send + 本步 recv) 完成 ----
            for req in pending_reqs:
                req.wait()
            pending_reqs = []

            # 如果本步的 recv 已被上一步预取，取出 buf
            key = (action, mb_idx)
            if key in prefetched_recv:
                recv_bufs[action][mb_idx] = prefetched_recv.pop(key)

            # ---- 2. 如果本步需要 recv 但还没有（首步或预取未覆盖），同步执行 ----
            if _needs_recv(stage, action) and mb_idx not in recv_bufs.get(action, {}):
                op, buf = _get_recv_op(stage, action, mb_idx)
                _trace_hanayo(
                    debug_this_iter,
                    f"iter={iteration} rank={stage.global_rank} "
                    f"action={action} mb={mb_idx} SYNC_RECV_START peer={recv_peer}"
                )
                execute_p2p_ops([op])
                recv_bufs[action][mb_idx] = buf
                _trace_hanayo(
                    debug_this_iter,
                    f"iter={iteration} rank={stage.global_rank} "
                    f"action={action} mb={mb_idx} SYNC_RECV_DONE"
                )

            # ---- 3. 执行计算 ----
            input_grad = None
            if is_fwd:
                with record_function(f"{action}_{mb_idx}"):
                    inputs = micro_inputs_A if wave == 'A' else micro_inputs_B
                    if is_entry:
                        y = stage.forward_wave(wave, mb_idx,
                                               micro_input=inputs[mb_idx])
                    else:
                        y = stage.forward_wave(wave, mb_idx,
                                       recv_buf=recv_bufs[action].pop(mb_idx))
                    _trace_hanayo(
                        debug_this_iter,
                        f"iter={iteration} rank={stage.global_rank} "
                        f"action={action} mb={mb_idx} FORWARD_DONE shape={tuple(y.shape)}"
                    )
            else:
                with record_function(f"{action}_{mb_idx}"):
                    labels = micro_labels_A if wave == 'A' else micro_labels_B
                    if is_exit:
                        loss_val, input_grad = stage.backward_wave(
                            wave, mb_idx, labels[mb_idx])
                    else:
                        grad = recv_bufs[action].pop(mb_idx)
                        loss_val, input_grad = stage.backward_wave(
                            wave, mb_idx, grad)
                    _trace_hanayo(
                        debug_this_iter,
                        f"iter={iteration} rank={stage.global_rank} "
                        f"action={action} mb={mb_idx} BACKWARD_DONE"
                    )

            # ---- 4. 将本步 send + 下一步 recv 合并为一次异步 batch ----
            batch_ops = []

            # 本步 send
            if is_fwd and _needs_send_fwd(stage, wave):
                op, sbuf = _get_send_op(stage, action, y, mb_idx)
                send_buf_refs.append(sbuf)
                batch_ops.append(op)
                _trace_hanayo(
                    debug_this_iter,
                    f"iter={iteration} rank={stage.global_rank} "
                    f"action={action} mb={mb_idx} SEND_QUEUED peer={send_peer}"
                )
            elif not is_fwd and _needs_send_bwd(stage, wave) and input_grad is not None:
                op, sbuf = _get_send_op(stage, action, input_grad, mb_idx)
                send_buf_refs.append(sbuf)
                batch_ops.append(op)
                _trace_hanayo(
                    debug_this_iter,
                    f"iter={iteration} rank={stage.global_rank} "
                    f"action={action} mb={mb_idx} BWD_SEND_QUEUED peer={send_peer}"
                )

            # 下一步 recv（预取）
            if step_idx + 1 < len(schedule):
                n_action, n_mb = schedule[step_idx + 1]
                if _needs_recv(stage, n_action):
                    op, buf = _get_recv_op(stage, n_action, n_mb)
                    batch_ops.append(op)
                    prefetched_recv[(n_action, n_mb)] = buf
                    _trace_hanayo(
                        debug_this_iter,
                        f"iter={iteration} rank={stage.global_rank} "
                        f"PREFETCH_RECV action={n_action} mb={n_mb}"
                    )

            if batch_ops:
                pending_reqs = submit_p2p_ops(batch_ops)

        # 确保最后一步的异步 send 完成
        for req in pending_reqs:
            req.wait()

        # ======= Update =======
        self.run_update(stage)

    def run_forward(self, stage, micro_inputs, iteration, current_stage):
        """Hanayo 不单独使用此方法，由 run_iteration 统一调度"""
        pass

    def run_backward(self, stage, micro_labels, iteration, current_stage):
        """Hanayo 不单独使用此方法，由 run_iteration 统一调度"""
        pass
