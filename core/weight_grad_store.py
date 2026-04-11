"""
WeightGradStore — ZeroBubble 专用的延迟权重梯度存储

核心思想：将反向传播拆分为 B (input gradient) 和 W (weight gradient)，
B 立即计算（因为下一层的反向传播依赖它），W 延迟执行以填充 pipeline bubble。

用法（单流，向后兼容）：
    WeightGradStore.split_bw = True   # 开启 B/W 分离
    loss.backward()                    # BubbleLinear 会把 W 闭包推入 cache
    WeightGradStore.flush()            # 将 cache 打包推入队列
    ...                                # 在 bubble 时间执行 W
    WeightGradStore.pop()              # 取出并执行一组 W 计算

用法（多流，ZeroBubble-MS）：
    WeightGradStore.split_bw = True
    loss.backward()
    bwd_done = comp_stream.record_event()
    WeightGradStore.flush(event=bwd_done)   # 附带 CUDA event
    ...
    WeightGradStore.pop_on_stream(w_stream) # 在 w_stream 上执行，自动等待 event

线程安全：put() 和 flush() 使用 _lock 保护 cache，
         支持多线程并发调用 backward（如 ZeroBubble-MS 的多线程模式）。
"""

import queue
import threading
import torch
from torch.profiler import record_function


class WeightGradStore:
    """存储延迟执行的 W (Weight Gradient) 计算任务

    多流扩展：
    - flush(event) 可附带 CUDA event，记录 B 完成的时间点
    - pop_on_stream(stream) 在指定 stream 上执行 W，并先等待关联的 event

    线程安全：
    - put() 和 flush() 通过 _lock 保护 cache 列表
    - pop 系列方法只在主线程中调用（所有计算线程 join 之后），无需加锁
    """

    _lock = threading.Lock()
    cache = []
    weight_grad_queue = queue.Queue()
    event_queue = queue.Queue()
    split_bw = False

    @classmethod
    def put(cls, compute_func):
        """存入一个计算闭包。

        如果 split_bw=False，直接执行（退化为标准 1F1B）。
        """
        if not cls.split_bw:
            compute_func()
            return
        with cls._lock:
            cls.cache.append(compute_func)

    @classmethod
    def flush(cls, event=None):
        """将当前 cache 打包推入队列

        Args:
            event: 可选的 CUDA event，标记 B 计算完成的时间点。
                   pop_on_stream 时会让目标 stream 等待此 event。
                   单流模式下传 None 即可。
        """
        with cls._lock:
            if cls.cache:
                cls.weight_grad_queue.put(list(cls.cache))
                cls.event_queue.put(event)
                cls.cache = []

    @classmethod
    def pop(cls):
        """取出并执行一整组 W 计算任务（默认 stream，向后兼容）"""
        if cls.weight_grad_queue.qsize() == 0:
            return
        with record_function("ZeroBubble_W_Step"):
            stored_funcs = cls.weight_grad_queue.get()
            if cls.event_queue.qsize() > 0:
                cls.event_queue.get()
            for func in stored_funcs:
                func()

    @classmethod
    def pop_on_stream(cls, stream):
        """在指定 CUDA stream 上取出并执行一组 W 计算

        如果有关联的 event，会先让 stream 等待该 event 完成，
        确保 B 计算已完成、W 闭包引用的张量安全可用。

        Args:
            stream: 目标 CUDA stream
        
        注意：调用者应该已经在 with torch.cuda.stream(stream) 上下文中，
        这里不再重复设置 stream 上下文，避免嵌套。
        """
        if cls.weight_grad_queue.qsize() == 0:
            return
        stored_funcs = cls.weight_grad_queue.get()
        event = cls.event_queue.get() if cls.event_queue.qsize() > 0 else None
        if event is not None:
            stream.wait_event(event)
        with record_function("ZeroBubble_W_Step"):
            for func in stored_funcs:
                func()

    @classmethod
    def pop_all(cls):
        """执行队列中所有剩余的 W 计算任务（默认 stream）"""
        while cls.weight_grad_queue.qsize() > 0:
            cls.pop()

    @classmethod
    def pop_all_on_stream(cls, stream):
        """在指定 stream 上执行所有剩余 W 计算

        Args:
            stream: 目标 CUDA stream
        """
        while cls.weight_grad_queue.qsize() > 0:
            cls.pop_on_stream(stream)

    @classmethod
    def clear(cls):
        """重置所有状态"""
        with cls._lock:
            cls.cache = []
        cls.weight_grad_queue = queue.Queue()
        cls.event_queue = queue.Queue()
        cls.split_bw = False
