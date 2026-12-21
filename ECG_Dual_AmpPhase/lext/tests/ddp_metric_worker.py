"""Real two-process gloo reduction test; run with torchrun (CPU)."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from ecg_comparison.train import aggregate_losses

dist.init_process_group('gloo')
rank=dist.get_rank()
loss={'amp':torch.tensor(float(rank+1)), 'weighted_amp':torch.tensor(.05*(rank+1))}
sums,count=aggregate_losses(loss,rank+1,'cpu')
assert count==3
assert abs(sums['amp']/count-5/3)<1e-7
assert abs(sums['weighted_amp']/count-.05*5/3)<1e-7
if rank==0:print('PASS: DDP sample-weighted loss aggregation, unequal local sample counts')
dist.destroy_process_group()
