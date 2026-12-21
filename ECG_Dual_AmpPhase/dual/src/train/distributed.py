import os
from datetime import timedelta

import torch
import torch.distributed as dist


def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    distributed = world_size > 1

    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP requires CUDA")

        torch.cuda.set_device(local_rank)

        timeout_minutes = int(os.environ.get("DDP_TIMEOUT_MINUTES", "45"))

        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=timedelta(minutes=timeout_minutes),
        )

        device = torch.device("cuda", local_rank)

    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    return distributed, rank, local_rank, world_size, device


def is_distributed():
    return (
        dist.is_available()
        and dist.is_initialized()
    )


def get_rank():
    return dist.get_rank() if is_distributed() else 0


def get_world_size():
    return dist.get_world_size() if is_distributed() else 1


def is_main_process():
    return get_rank() == 0


def barrier():
    if is_distributed():
        if dist.get_backend() == "nccl" and torch.cuda.is_available():
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()


def reduce_sum(tensor):
    if is_distributed():
        dist.all_reduce(
            tensor,
            op=dist.ReduceOp.SUM,
        )

    return tensor


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def cleanup_distributed():
    if is_distributed():
        dist.destroy_process_group()
