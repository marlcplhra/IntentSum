"""Single-node torchrun support; no-op helpers for ordinary single-process runs."""
from contextlib import contextmanager
from datetime import timedelta
import os

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


def active():
    return dist.is_available() and dist.is_initialized()


def rank():
    return dist.get_rank() if active() else 0


def world_size():
    return dist.get_world_size() if active() else 1


def primary():
    return rank() == 0


def initialize():
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    else:
        device = torch.device('cpu')
    if int(os.environ.get('WORLD_SIZE', 1)) > 1 and not active():
        # Building the full OCR cache can take longer than the default NCCL timeout.
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo',
                                timeout=timedelta(hours=2))
    return device


def barrier():
    if active():
        dist.barrier()


@contextmanager
def primary_first():
    """Populate shared caches once before other ranks read them."""
    if not primary():
        barrier()
    yield
    if primary():
        barrier()


def sum_tensor(value):
    if active():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def gather_objects(value):
    if not active():
        return [value]
    values = [None] * world_size()
    dist.all_gather_object(values, value)
    return values


def token_weighted_loss(loss, labels):
    """DDP averages gradients: weight ranks by valid tokens, not rank count.

    Return a differentiable local loss and the global microbatch token-mean loss.
    Accumulation still averages microbatch losses, as in the single-GPU trainer.
    """
    if not active():
        return loss, loss.detach()
    count = labels.ne(-100).sum().to(device=loss.device, dtype=torch.float64)
    totals = torch.stack((loss.detach().double() * count, count))
    sum_tensor(totals)
    if totals[1] <= 0:
        raise ValueError('Training microbatch has no valid target tokens')
    return loss * (world_size() * count / totals[1]).to(loss.dtype), totals[0] / totals[1]


class EvaluationSampler(Sampler):
    """Shard without padding: every validation/test example is counted exactly once."""
    def __init__(self, dataset):
        self.indices = range(rank(), len(dataset), world_size())

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)
