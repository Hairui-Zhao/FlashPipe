"""
ZeroBubble Multi-Stream (ZB-MS) 调度器 — 单线程版

核心特点：
- ZB-H1 流水线调度（Warmup / Steady / Cooldown 三阶段）
- F 和 B 均在 f_stream 上顺序执行（autograd backward 在 forward 的创建流上运行）
- 方向分离 P2P 通信组（fwd_group / bwd_group）防止 NCCL 死锁
- W 与 B 内联执行（split_bw=False）

前置条件：
- BaseStage.__init__ 中 scheduler='zerobubble_ms' 时已调用 _init_p2p_groups()

设计说明：
    PyTorch autograd 的 backward 操作在对应 forward 的创建流（f_stream）上执行，
    而非调用线程的当前流。因此无论是否用 with torch.cuda.stream(b_stream) 包裹，
    backward 实际仍在 f_stream 上。旧版双线程设计无法实现真正的 F-B GPU 并发，
    且跨流数据竞争导致死锁。

    本版本改为单线程顺序执行，与 zerobubble_ms2.py 的 run_zb1p_iteration 行为对齐：
    - Warmup:   recv_fwd → F → send_fwd
    - Steady:   recv_fwd → F → send_fwd → sync → recv_bwd → B → sync → send_bwd
    - Cooldown: sync → recv_bwd → B → sync → send_bwd
"""

from typing import List, TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.profiler import record_function

from .base import BaseScheduler, SCHEDULER_REGISTRY
from ..comm import make_p2p_send
from ..weight_grad_store import WeightGradStore

if TYPE_CHECKING:
    from ..stage import BaseStage
    from ..config import PipelineConfig


@SCHEDULER_REGISTRY.register("zerobubble_ms")
class ZeroBubbleMultiStreamScheduler(BaseScheduler):
    """ZeroBubble Multi-Stream 调度器（单线程顺序版）"""

    def __init__(self, config: 'PipelineConfig'):
        super().__init__(config)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _submit_recv(buf: torch.Tensor, src: int, tag: int, group) -> list:
        """提交 irecv，返回 Work 列表"""
        op = dist.P2POp(dist.irecv, buf, src, group=group, tag=tag)
        return dist.batch_isend_irecv([op])

    @staticmethod
    def _submit_send(tensor: torch.Tensor, dst: int, tag: int, group):
        """clone + isend，返回 (Work列表, send_buf)"""
        op, sbuf = make_p2p_send(tensor, dst, tag=tag, group=group)
        reqs = dist.batch_isend_irecv([op])
        return reqs, sbuf

    @staticmethod
    def _execute_ops(reqs):
        """等待一组 P2P 操作完成"""
        if not reqs:
            return
        for req in reqs:
            req.wait()

    # ------------------------------------------------------------------ main

    def run_iteration(
        self,
        stage: 'BaseStage',
        micro_inputs: List[torch.Tensor],
        micro_labels: List[torch.Tensor],
        iteration: int,
        current_stage: int
    ) -> None:
        stage.reset_cache()
        stage.zero_grad()
        WeightGradStore.clear()
        WeightGradStore.split_bw = False

        pipeline_rank = current_stage - 1
        is_first = (current_stage == 1)
        is_last  = (current_stage == self.model_parallel_size)

        num_warmup    = min(self.num_microbatches,
                            self.model_parallel_size - pipeline_rank - 1)
        num_remaining = self.num_microbatches - num_warmup

        f_stream = stage.comp_streams[0]

        tag_fwd = lambda mb: iteration * self.num_microbatches + mb
        tag_bwd = lambda mb: (iteration * self.num_microbatches
                               + self.num_microbatches * self.model_parallel_size
                               + mb)

        pending_send_reqs_fwd: list = []
        pending_send_reqs_bwd: list = []
        send_bufs: list = []  # 防 GC

        fwd_step = 0
        bwd_step = 0

        # ══════════════════════════════════════════════════════════════
        # Phase 1: Warmup — F only
        # ══════════════════════════════════════════════════════════════
        for mb in range(num_warmup):
            with record_function(f"ZB-MS Warmup F mb_{mb}"):
                # recv_fwd (blocking)
                if not is_first:
                    reqs = self._submit_recv(
                        stage.out_x_buffers[fwd_step],
                        stage.global_rank - 1,
                        tag=tag_fwd(fwd_step),
                        group=stage.recv_fwd_group
                    )
                    self._execute_ops(reqs)
                    x = stage.out_x_buffers[fwd_step]
                else:
                    x = micro_inputs[fwd_step]

                # F on f_stream
                with torch.cuda.stream(f_stream):
                    stage.forward_compute(x, fwd_step)

                    # send_fwd (async)
                    if not is_last:
                        reqs, sbuf = self._submit_send(
                            stage.fwd_cache[fwd_step],
                            stage.global_rank + 1,
                            tag=tag_fwd(fwd_step),
                            group=stage.send_fwd_group
                        )
                        send_bufs.append(sbuf)
                        pending_send_reqs_fwd.extend(reqs)

            fwd_step += 1

        # 等待 warmup 的 fwd sends 完成
        for r in pending_send_reqs_fwd:
            r.wait()
        pending_send_reqs_fwd.clear()

        # ══════════════════════════════════════════════════════════════
        # Phase 2: Steady — 顺序执行 F 然后 B
        # ══════════════════════════════════════════════════════════════
        for i in range(num_remaining):
            # ── Forward ──
            with record_function(f"ZB-MS Steady F mb_{fwd_step}"):
                # ① recv_fwd (blocking)
                if not is_first:
                    reqs = self._submit_recv(
                        stage.out_x_buffers[fwd_step],
                        stage.global_rank - 1,
                        tag=tag_fwd(fwd_step),
                        group=stage.recv_fwd_group
                    )
                    self._execute_ops(reqs)
                    x = stage.out_x_buffers[fwd_step]
                else:
                    x = micro_inputs[fwd_step]

                # ② F on f_stream
                with torch.cuda.stream(f_stream):
                    stage.forward_compute(x, fwd_step)

                    # ③ send_fwd (async)
                    if not is_last:
                        reqs, sbuf = self._submit_send(
                            stage.fwd_cache[fwd_step],
                            stage.global_rank + 1,
                            tag=tag_fwd(fwd_step),
                            group=stage.send_fwd_group
                        )
                        send_bufs.append(sbuf)
                        pending_send_reqs_fwd.extend(reqs)

            fwd_step += 1

            # ── Backward ──
            with record_function(f"ZB-MS Steady B mb_{bwd_step}"):
                # ④ 同步 f_stream，确保前一个 autograd backward 已完成
                f_stream.synchronize()

                # ⑤ recv_bwd (blocking)
                if not is_last:
                    reqs = self._submit_recv(
                        stage.grad_y_buffers[bwd_step],
                        stage.global_rank + 1,
                        tag=tag_bwd(bwd_step),
                        group=stage.recv_bwd_group
                    )
                    self._execute_ops(reqs)
                    grad_or_lbl = stage.grad_y_buffers[bwd_step]
                else:
                    grad_or_lbl = micro_labels[bwd_step]

                # ⑥ B (autograd backward, 实际在 f_stream 上执行)
                _loss_val, input_grad = stage.backward_compute(
                    bwd_step, grad_or_lbl, is_last_stage=is_last)

                # ⑦ 同步 f_stream，确保 grad 数据已写入 GPU
                f_stream.synchronize()

                # ⑧ send_bwd (async)
                if not is_first and input_grad is not None:
                    reqs, sbuf = self._submit_send(
                        input_grad,
                        stage.global_rank - 1,
                        tag=tag_bwd(bwd_step),
                        group=stage.send_bwd_group
                    )
                    send_bufs.append(sbuf)
                    pending_send_reqs_bwd.extend(reqs)

            bwd_step += 1

        # ══════════════════════════════════════════════════════════════
        # Phase 3: Cooldown — B only
        # ══════════════════════════════════════════════════════════════
        for i in range(num_warmup):
            with record_function(f"ZB-MS Cooldown B mb_{bwd_step}"):
                # 同步 f_stream
                f_stream.synchronize()

                # recv_bwd (blocking)
                if not is_last:
                    reqs = self._submit_recv(
                        stage.grad_y_buffers[bwd_step],
                        stage.global_rank + 1,
                        tag=tag_bwd(bwd_step),
                        group=stage.recv_bwd_group
                    )
                    self._execute_ops(reqs)
                    grad_or_lbl = stage.grad_y_buffers[bwd_step]
                else:
                    grad_or_lbl = micro_labels[bwd_step]

                # B
                _loss_val, input_grad = stage.backward_compute(
                    bwd_step, grad_or_lbl, is_last_stage=is_last)

                # 同步后 send
                f_stream.synchronize()

                if not is_first and input_grad is not None:
                    reqs, sbuf = self._submit_send(
                        input_grad,
                        stage.global_rank - 1,
                        tag=tag_bwd(bwd_step),
                        group=stage.send_bwd_group
                    )
                    send_bufs.append(sbuf)
                    pending_send_reqs_bwd.extend(reqs)

            bwd_step += 1

        # ── 清理 ──────────────────────────────────────────────────
        for r in pending_send_reqs_fwd:
            r.wait()
        for r in pending_send_reqs_bwd:
            r.wait()

        # 等待所有 GPU 工作完成
        default = torch.cuda.current_stream()
        default.wait_stream(f_stream)

        self.run_update(stage)

    def run_forward(self, stage, micro_inputs, iteration, current_stage):
        pass

    def run_backward(self, stage, micro_labels, iteration, current_stage):
        pass
