import torch
from torch import nn

from src.model.encoder.encoder import ECGEncoder
from src.dataset.ptbxl import PTBXLDataset


class ECGClassifier(nn.Module):
    def __init__(self, encoder_config, leads=None, dropout=0.2):
        super().__init__()
        self.encoder_config = encoder_config
        self.leads = leads or PTBXLDataset.LEADS.copy()
        if not self.leads or len(set(self.leads)) != len(self.leads):
            raise ValueError('Select unique observed leads')
        if any(lead not in PTBXLDataset.LEADS for lead in self.leads):
            raise ValueError(f'Valid leads: {PTBXLDataset.LEADS}')
        self.encoder = ECGEncoder(**encoder_config)
        self.head = nn.Sequential(nn.LayerNorm(encoder_config['dim']),
                                  nn.Dropout(dropout), nn.Linear(encoder_config['dim'], 5))
        self.frozen = False

    def freeze_encoder(self, frozen):
        self.frozen = frozen
        self.encoder.requires_grad_(not frozen)
        self.encoder.train(self.training and not frozen)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def forward(self, x):
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        mask[:, [PTBXLDataset.LEADS.index(lead) for lead in self.leads]] = False
        z = self.encoder(x.masked_fill(mask.unsqueeze(-1), 0), mask)
        # Pool only observed leads, over both leads and time.
        visible = (~mask).to(z.dtype)[:, :, None, None]
        pooled = (z * visible).sum(dim=(1, 2)) / (visible.sum(dim=(1, 2)) * z.shape[2])
        return self.head(pooled)


def from_pretrained(path, source='student', leads=None, dropout=0.2):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if config['sampling_rate'] != 400 or config['num_leads'] != 12:
        raise ValueError('This pipeline requires a 400 Hz, 12-lead checkpoint')
    encoder_config = {k: config[k] for k in ('num_leads', 'signal_length', 'dim')}
    model = ECGClassifier(encoder_config, leads, dropout)
    prefix = f'{source}.encoder.'
    state = {k.removeprefix('module.'): v for k, v in checkpoint['model'].items()}
    weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not weights:
        raise ValueError(f'No {prefix} weights found')
    model.encoder.load_state_dict(weights, strict=True)
    return model


def load_classifier(path, device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = ECGClassifier(checkpoint['encoder_config'], checkpoint['leads'],
                          checkpoint['dropout'])
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval(), checkpoint
