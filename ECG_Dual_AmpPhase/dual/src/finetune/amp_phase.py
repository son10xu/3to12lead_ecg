"""Training-only targets for the fixed I, II, V2 protocol."""
import torch
from torch import nn
from torch.nn import functional as F
from model.encoder.torch_stft import ECGSTFT
from .loss import ECGFinetuneLoss


class BranchHeads(nn.Module):
    """Seven visible leads in standard order -> V1,V3,V4,V5,V6."""
    def __init__(self, dim, width=32):
        super().__init__()
        self.time = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width), nn.GELU())
        self.amp = nn.Sequential(nn.Linear(7*3*width,128), nn.GELU(),
                                 nn.Dropout(.1), nn.Linear(128,5*3))
        self.spec = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim,width), nn.GELU())
        self.cross = nn.Sequential(nn.Conv1d(7*width,128,3,padding=1), nn.GELU(),
                                   nn.Conv1d(128,5*2*129,1))

    def forward(self, time, spec, batch):
        # 4000 samples / hop 40. Exclude right padding from pooling.
        t = self.time(time[:,:100]).float()
        pooled = torch.cat((t.mean(1),t.std(1,correction=0),t.amax(1)),dim=-1)
        log_stats = self.amp(pooled.reshape(batch,-1)).reshape(-1,3)
        # Centered STFT includes the last frame at sample 4000.
        f = self.spec(spec[:,:101]).transpose(1,2).reshape(batch,-1,101)
        spectrum = self.cross(f).reshape(-1,2,129,101)
        return dict(log_stats=log_stats, spectrum=spectrum)


def spectral_terms(pred, target):
    # Cartesian cosine avoids phase wrap at +/- pi. Ignore undefined target phase.
    mag = torch.linalg.vector_norm(target,dim=1)
    pred_mag = torch.linalg.vector_norm(pred,dim=1)
    magnitude = F.l1_loss(torch.log1p(pred_mag),torch.log1p(mag))
    cosine = F.cosine_similarity(pred,target,dim=1,eps=1e-5).clamp(-1,1)
    weight = torch.where(mag>1e-5,mag,0.)
    phase = ((weight*(1-cosine)).sum((1,2))/weight.sum((1,2)).clamp_min(1e-6)).mean()
    return magnitude,phase


class SupervisedLoss(ECGFinetuneLoss):
    def __init__(self, weights, **kwargs):
        super().__init__(**kwargs)
        self.weights = weights
        self.analysis = ECGSTFT(n_fft=256,win_length=160,hop_length=40)

    def forward(self, output):
        losses = super().forward(output)
        y = output['waveform_target'][:,self.valid_slice].detach().float()
        p = output['waveform_pred'][:,self.valid_slice].float()
        yc,pc = y-y.mean(1,keepdim=True),p-p.mean(1,keepdim=True)
        valid = yc.norm(dim=1)>1e-6
        corr = F.cosine_similarity(pc,yc,dim=1,eps=1e-5).clamp(-1,1)
        extra = {'pcc_loss': ((1-corr)*valid).sum()/valid.sum().clamp_min(1)}
        if 'spectrum' in output:
            stats = torch.stack([y.std(1,correction=0),y.square().mean(1).sqrt(),
                                 y.amax(1)-y.amin(1)],1)
            err = (output['log_stats'].float()-stats.clamp_min(1e-6).log()).abs()
            extra['aux_amp'] = (err[:,0]+.5*(err[:,1]+err[:,2])).mean()
            # Both spectra use units of 0.01 mV for log1p.
            target = self.analysis(y[:,None])[:,0]*100
            extra['aux_mag'],extra['aux_phase'] = spectral_terms(output['spectrum'].float(),target)
        for name,value in extra.items():
            losses[name] = value
            losses['weighted_'+name] = self.weights[name]*value
            losses['total'] = losses['total']+losses['weighted_'+name]
        return losses
