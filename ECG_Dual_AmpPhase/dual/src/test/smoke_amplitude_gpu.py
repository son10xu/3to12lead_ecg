"""One synthetic AMP optimizer step, no patient data and no checkpoint writes.

Run from repo root: .venv/bin/python -m src.test.smoke_amplitude_gpu
"""
from pathlib import Path
import sys
import json
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.model import ECGFinetune3to12Model
from finetune.loss import ECGFinetuneLoss


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this explicit GPU smoke test')
    torch.manual_seed(42)
    model = ECGFinetune3to12Model()
    model.load_pretrained(Path(__file__).resolve().parents[2] / 'checkpoints/finetune_ptbxl/best.pt')
    model.cuda().train()
    t = torch.arange(2000, device='cuda') / 400
    signals = torch.stack([(.1 + i * .02) * torch.sin(2 * torch.pi * (1 + i / 10) * t)
                           for i in range(12)])[None]
    x = torch.nn.functional.pad(signals, (0, 2096))
    criterion = ECGFinetuneLoss(valid_length=2000).cuda()
    optimizer = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': 1e-6},
                                  {'params': model.decoder.parameters(), 'lr': 5e-6}])
    scaler = torch.amp.GradScaler('cuda', init_scale=128)
    with torch.autocast('cuda', dtype=torch.float16):
        output = model(x)
    losses = criterion(output)
    assert all(torch.isfinite(v).all() for v in losses.values())
    scaler.scale(losses['total']).backward()
    scaler.unscale_(optimizer)
    parameters = [p for p in model.parameters() if p.grad is not None]
    assert all(torch.isfinite(p.grad).all() for p in parameters)
    assert any(p.grad.abs().sum() > 0 for p in model.encoder.parameters() if p.grad is not None)
    assert any(p.grad.abs().sum() > 0 for p in model.decoder.parameters() if p.grad is not None)
    grad = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    print(json.dumps({'status': 'passed', 'synthetic_only': True, 'optimizer_steps': 1,
                      'total': losses['total'].item(), 'loss_keys': list(losses),
                      'grad_norm': grad.item(), 'peak_memory_mib': torch.cuda.max_memory_allocated()/2**20,
                      'checkpoint_written': False}, indent=2))


if __name__ == '__main__':
    main()
