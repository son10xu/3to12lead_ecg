"""Inference helpers: normalization sees observed leads only."""
import time
import numpy as np
import torch


def lext_inputs(raw):
    from src.transforms import apply_strategy
    x=apply_strategy(raw,'EGV2')
    return ((x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-8)).astype(np.float32)


def make_lext(path,device):
    from scripts.train_ptbxl import build_model
    model=build_model('leXT-netv2')
    state=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    # Factory import enables TF32 globally in the original script; comparison uses FP32.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    return model.to(device).eval()


@torch.inference_mode()
def lext_predict(model,raw,device,batch=16):
    x=lext_inputs(raw)
    return np.concatenate([model(torch.from_numpy(x[i:i+batch]).to(device)).cpu().numpy()
                           for i in range(0,len(x),batch)])


@torch.inference_mode()
def assert_invariant(infer,x,lead_axis=-1,atol=2e-6,rtol=2e-5):
    altered=np.array(x,copy=True)
    missing=[2,3,4,5,6,8,9,10,11]
    index=[slice(None)]*altered.ndim;index[lead_axis]=missing
    rng=np.random.default_rng(2026)
    altered[tuple(index)]=rng.normal(20,10,size=altered[tuple(index)].shape)
    before,after=infer(x),infer(altered)
    np.testing.assert_allclose(before,after,atol=atol,rtol=rtol)
    return float(np.max(np.abs(before-after)))


def benchmark(model,infer,device,records,repeats=3):
    infer()  # warmup
    if device.type=='cuda':
        torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
    times=[]
    for _ in range(repeats):
        start=time.perf_counter();infer()
        if device.type=='cuda':torch.cuda.synchronize(device)
        times.append(time.perf_counter()-start)
    return {'parameters':sum(p.numel() for p in model.parameters()),
        'seconds_per_10s_ecg':float(np.median(times)/records),'timed_records':records,'repeats':repeats,
        'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
        'device':str(device),'scope':'warm forward + input transfer + CPU output; excludes disk/cache build'}
