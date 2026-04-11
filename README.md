# FlashPipe

A model-agnostic pipeline parallel training framework with support for multiple scheduling strategies and operator scheduler integration.

## Project Structure

```
flashpipe/
├── core/                       # Core framework modules
│   ├── config.py               # Configuration system (PipelineConfig, ModelConfig, etc.)
│   ├── interfaces.py           # Abstract interface definitions (ModelInterface, StageInterface, DatasetInterface)
│   ├── stage.py                # Stage base class (communication, buffer, CUDA stream management)
│   ├── registry.py             # Registry mechanism (MODEL_REGISTRY, DATASET_REGISTRY, STAGE_REGISTRY)
│   ├── metrics.py              # Performance metric tracking (throughput, MFU)
│   └── schedulers/             # Scheduler modules
│       ├── base.py             # Scheduler base class
│       ├── naive.py            # Synchronous blocking scheduler (simple, for debugging)
│       └── async_threaded.py   # Asynchronous multi-threaded scheduler (high performance)
├── models/                     # Model implementations
│   └── gpt/                    # GPT model
│       ├── model.py            # GPT model adapter (implements ModelInterface)
│       ├── stage.py            # GPT Stage implementation (implements StageInterface)
│       ├── blocks.py           # Transformer components (Block, Attention, FFN)
│       └── dataset.py          # CodeSearchNet dataset adapter
├── configs/                    # YAML configuration files
│   ├── gpt_small.yaml          # Small model config (4 stages)
│   ├── gpt_8stage.yaml         # 8-stage config
│   └── gpt_16stage.yaml        # 16-stage config
├── gpipe_runner.py             # Main entry point
├── submit_gpipe_1node.sh       # Single-node SLURM submission script
├── submit_gpipe_2nodes.sh      # Two-node SLURM submission script
└── submit_gpipe_4nodes.sh      # Four-node SLURM submission script
```

## Core Module Descriptions

### 1. Configuration System (`core/config.py`)
- `ModelConfig`: Model parameters (hidden_size, num_layers, num_heads, etc.)
- `DatasetConfig`: Dataset parameters (batch_size, num_workers)
- `TrainingConfig`: Training parameters (learning_rate, num_microbatches, epochs)
- `ParallelConfig`: Parallelism parameters (model_parallel_size, scheduler type)
- `PipelineConfig`: Complete configuration with YAML load/save support

### 2. Abstract Interfaces (`core/interfaces.py`)
- `ModelInterface`: Models must implement `get_model_config()`, `get_stage_partition()`, `create_layer()`
- `StageInterface`: Stages must implement `prepare_input()`, `compute_loss()`, `create_sub_model()`
- `DatasetInterface`: Datasets must implement `load_dataset()`, `get_tokenizer()`, `process_batch()`

### 3. Stage Base Class (`core/stage.py`)
- Communication buffer management (out_x_buffers, grad_y_buffers)
- CUDA stream management (separate compute stream per micro-batch)
- Distributed communication (forward_isend/irecv, backward_isend/irecv)
- Operator scheduler integration

### 4. Schedulers (`core/schedulers/`)
- **NaiveScheduler**: Synchronous blocking execution of all micro-batches sequentially, suitable for debugging
- **AsyncThreadedScheduler**: Asynchronous multi-threaded execution of micro-batches in parallel, high performance

### 5. Registry (`core/registry.py`)
Register models, datasets, and stages using decorators:
```python
@MODEL_REGISTRY.register("gpt")
class GPTModel(ModelInterface):
    ...
```

## Quick Start

### Environment Setup
```bash
source /home/bingxing2/home/env.sh
conda activate pai-megatron
cd /home/bingxing2/home/flashpipe
```

### Local Execution (4 GPUs)
```bash
# Use asynchronous scheduler (default, high performance)
torchrun --nproc_per_node=4 --master_port=29500 \
    gpipe_runner.py --config configs/gpt_small.yaml

# Use Naive scheduler (for debugging)
torchrun --nproc_per_node=4 --master_port=29500 \
    gpipe_runner.py --config configs/gpt_small.yaml --scheduler naive
```

### Cluster Submission (SLURM)
```bash
mkdir -p logs

# Single node, 4 GPUs
sbatch submit_gpipe_1node.sh

# Two nodes, 8 GPUs
sbatch submit_gpipe_2nodes.sh

# Four nodes, 16 GPUs
sbatch submit_gpipe_4nodes.sh
```

### Enabling Operator Scheduler
```bash
export USE_OPERATOR_SCHEDULER=1
LD_PRELOAD=/home/bingxing2/home/scx9kvs/orion-docker/kernel_intercept/build/libgpu_scheduler.so \
    torchrun --nproc_per_node=4 --master_port=29500 \
    gpipe_runner.py --config configs/gpt_small_operator.yaml
```

## Configuration File Example

```yaml
model:
  name: gpt
  hidden_size: 512
  num_layers: 16
  num_heads: 16
  sequence_length: 128
  vocab_size: -1  # Obtained from dataset

dataset:
  name: code_search_net
  batch_size: 4

training:
  learning_rate: 0.0001
  epochs: 2
  num_microbatches: 4
  profile_iteration: 100
  exit_after_profile: true

parallel:
  model_parallel_size: 4
  scheduler: async_threaded  # or naive
  use_operator_scheduler: false
```

## Extending with a New Model

1. Create a new model directory under `models/`
2. Implement `ModelInterface` and register it with `MODEL_REGISTRY`
3. Implement `StageInterface` and register it with `STAGE_REGISTRY`
4. Implement `DatasetInterface` and register it with `DATASET_REGISTRY`
5. Import the new model in `models/__init__.py`
6. Create a corresponding YAML configuration file

## Performance Analysis

A performance summary is printed after training:
- Throughput (tokens/s)
- MFU (Model FLOPs Utilization)
- Time per iteration

Profiler output is saved in `./profiler_<scheduler>/rank<N>/` and can be viewed with TensorBoard:
```bash
tensorboard --logdir=./profiler_async_threaded
```
