"""Adapters for the inspected ECG Dual source. Architecture and losses are imported intact."""
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
import torch
from .splits import sha256


def import_dual(root):
    root = Path(root).resolve()
    assert (root/'src/finetune/model.py').is_file(), root
    sys.path.insert(0, str(root/'src'))


def make_config(data):
    from finetune.config import FinetuneConfig as BaseConfig

    @dataclass
    class FinetuneConfig(BaseConfig):
        split_protocol: str = 'lext'
        fold: int = 1
        phase: str = 'TUNING'
        train_mode: str = 'pretrained'
        splits_dir: str = 'lext_splits'
        dataset_version: str = 'PTB-XL-1.0.3'
        manifest_hash: str = ''
        pretrained_sha256: str = ''
        pretrained_provenance: str = ''
        max_session_seconds: float = 39000
        save_every_batches: int = 500
        valid_length: int = 4000
        epochs: int = 10
        seed: int = 2026
        batch_size: int = 2
        grad_accum_steps: int = 2
        lambda_peak: float = 1.5
        lambda_mse: float = 3.0
        lambda_amp: float = 0.05
        log_every_steps: int = 50
        aux_amp: float = .10
        aux_mag: float = .05
        aux_phase: float = .05
        pcc_loss: float = .50
        monitor_group: str = 'precordial_5'
        monitor_metric: str = 'pearson'
        monitor_mode: str = 'max'
        skip_final_test: bool = True

        def validate(self):
            super().validate()
            import math
            for w in (self.aux_amp,self.aux_mag,self.aux_phase,self.pcc_loss):
                if not math.isfinite(w) or w < 0: raise ValueError('Invalid auxiliary weight')
            assert self.split_protocol == 'lext' and self.fold in range(1,6)
            assert self.phase in ('TUNING','FINAL_REFIT')
            assert (self.monitor_group,self.monitor_metric,self.monitor_mode) == ('precordial_5','pearson','max')
            assert self.train_mode in ('pretrained','FROM_SCRATCH')
            assert (self.valid_start,self.valid_length,self.sampling_rate,self.signal_length) == (0,4000,400,4096)
            assert tuple(self.observed_leads) == ('I','II','V2') and self.derive_limb_leads
            assert (self.bandpass_low,self.bandpass_high) == (.5,40.)
            assert all(getattr(self,k) == v for k,v in ORIGINAL_LOSSES.items())
            assert self.max_session_seconds > 0 and self.save_every_batches > 0
            assert self.grad_accum_steps > 0 and self.batch_size > 0
            if Path('/kaggle').exists():
                assert self.output_dir.resolve().is_relative_to(Path('/kaggle/working'))
            if self.init_checkpoint:
                assert Path(self.init_checkpoint).resolve() not in [
                    (self.checkpoint_dir/n).resolve() for n in ('best.pt','last.pt')]

    unknown = set(data) - set(FinetuneConfig.__dataclass_fields__)
    if unknown: raise ValueError(f'Unknown config fields: {sorted(unknown)}')
    cfg = FinetuneConfig.from_dict(data)
    cfg.validate()
    return cfg


ORIGINAL_LOSSES = dict(lambda_time=2.0, lambda_peak=1.5, peak_alpha=2.0,
    lambda_freq=25.0, lambda_diff=5.0, lambda_mse=3.0, lambda_phys=.5,
    lambda_amp=.05, amp_eps=1e-6)


def make_loss(cfg):
    from finetune.amp_phase import SupervisedLoss
    weights = {k:getattr(cfg,k) for k in ('aux_amp','aux_mag','aux_phase','pcc_loss')}
    return SupervisedLoss(weights, valid_start=cfg.valid_start, valid_length=cfg.valid_length,
                          derive_limb_leads=cfg.derive_limb_leads,
                          **{k:getattr(cfg,k) for k in ORIGINAL_LOSSES})


def make_model(cfg):
    from finetune.model import ECGFinetune3to12Model
    model = ECGFinetune3to12Model(num_leads=cfg.num_leads, signal_length=cfg.signal_length,
        dim=cfg.dim, observed_leads=cfg.observed_leads, derive_limb_leads=cfg.derive_limb_leads)
    if cfg.aux_amp or cfg.aux_mag or cfg.aux_phase:
        from finetune.amp_phase import BranchHeads
        model.aux = BranchHeads(cfg.dim)
    return model


def inspect_pretrained(path, expected_hash='', provenance=''):
    ck = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if not isinstance(ck.get('model'),dict): raise ValueError('Expected pretraining model dictionary')
    config = ck.get('config',{})
    keys = [k.removeprefix('module.') for k in ck['model']]
    if not any(k.startswith('student.encoder.') for k in keys) or not any(k.startswith('student.decoder.') for k in keys):
        raise ValueError('Not a pretrained Student encoder/decoder checkpoint; fine-tuned weights forbidden')
    if config.get('dataset_name') != 'code15': raise ValueError('CODE-15% dataset metadata required')
    for key, value in [('sampling_rate',400),('signal_length',4096),('num_leads',12),('dim',512)]:
        if config.get(key) != value: raise ValueError(f'Pretraining config mismatch: {key}')
    for key in ('use_cnn1d','use_cnn2d','use_fusion','use_embedding','use_transformer'):
        if config.get(key,True) is not True: raise ValueError(f'Unsupported architecture ablation: {key}')
    digest = sha256(path)
    if expected_hash and digest != expected_hash: raise ValueError('Pretrained SHA-256 mismatch')
    source = str(config.get('experiment_name',''))+' '+str(config.get('data_root',''))
    parts = re.findall(r'part[_ -]?0*(\d+)(?:[_ -]+to[_ -]+(?:part[_ -]?)?0*(\d+))?',source,re.I)
    if parts and any(not (1 <= int(first) <= 17 and int(last or first) == 17) for first,last in parts): raise ValueError(f'Checkpoint explicitly identifies wrong CODE part: {parts}')
    if not parts and not (expected_hash and provenance):
        raise ValueError('Part 17 not identifiable: provide verified SHA-256 AND source provenance; filename alone is insufficient')
    report = {'sha256':digest, 'epoch':ck.get('epoch'), 'global_step':ck.get('global_step'),
              'config':config, 'part17_evidence':source if parts else provenance}
    print(json.dumps(report,indent=2))
    return ck,report


def load_student(model, ck):
    state = {}
    ignored = []
    for key, value in ck['model'].items():
        clean = key.removeprefix('module.')
        if clean.startswith(('student.encoder.','student.decoder.')):
            target = clean.removeprefix('student.')
            if target in state: raise ValueError(f'Duplicate key after prefix removal: {target}')
            state[target] = value
        else:
            ignored.append(clean)
    initial_aux = {k:v for k,v in model.state_dict().items() if k.startswith('aux.')}
    state.update(initial_aux)
    expected = model.state_dict()
    missing, unexpected = sorted(set(expected)-set(state)), sorted(set(state)-set(expected))
    shape_errors = [k for k in set(expected)&set(state) if expected[k].shape != state[k].shape]
    print('Missing keys:',missing,'Unexpected keys:',unexpected,'Shape mismatches:',shape_errors)
    print('Excluded pretraining-only tensor keys:',len(ignored))
    if any(not k.startswith(('teacher.','student.predictor.')) for k in ignored):
        raise ValueError('Unknown pretraining state namespace; inspect checkpoint before loading')
    if missing or unexpected or shape_errors: raise ValueError('Strict Student checkpoint mismatch')
    model.load_state_dict(state, strict=True)
    count = sum(p.numel() for p in model.parameters())
    print('Loaded parameter count:', count, 'Trainable:',sum(p.numel() for p in model.parameters() if p.requires_grad),
          'Frozen:',sum(p.numel() for p in model.parameters() if not p.requires_grad))
    return count
