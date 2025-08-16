# Description
- torch.nn.DataParallel
- torch.nn.parallel.data_parallel
- torch.nn.DistributedDataParallel

# Comments
## torch.nn.DataParallel
[Source Code](https://github.com/pytorch/pytorch/blob/main/torch/nn/parallel/data_parallel.py), a wrapper around the model. Performance issues:
- Introduces modest overhead in both memory and compute.
- Requires increasing the overall batch_size proportionally to the number of GPUs. The speedup, then, is typically sub‑linear (i.e. much less than k times faster if k GPU(s) are used).

## torch.nn.data_parallel
[Source Code](https://github.com/pytorch/pytorch/blob/main/torch/nn/parallel/data_parallel.py), a function. On each invocation, the model is replicated across the specified GPUs before executing the same scatter‑replicate‑apply‑gather workflow used by torch.nn.DataParallel. Because it re‑copies the model on every call, it SHOULD BE slower than the DataParallel module.

## torch.nn.DistributedDataParallel
- `import torch.distributed as dist`
- `from torch.utils.data.distributed import DistributedSampler`
- `dist.init_process_group(backend=backend, init_method=init_method)`
- `dist.destroy_process_group()`
- `dist.get_rank()`
- `dist.get_world_size()`
- `model =  nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])`
- `dist.all_reduce(loss, op=dist.ReduceOp.SUM)`
- `sampler = DistributedSampler(train_dataset, num_replicas, rank)`
- Run the script: `CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 script.py`

WAY FASTER