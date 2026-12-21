"""torchrun --module ecg_comparison.train --dual-root ... --config ...

Uses original model, loss, AdamW groups and scheduler. New manifest/data and
checkpoint orchestration supports tuning, refit and optimizer-boundary resume.
"""
import argparse
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from .dual import import_dual, make_config, make_model, make_loss, inspect_pretrained, load_student
from .data import ManifestDataset, join_windows, reference100
from .metrics import pair_metrics
from .splits import load_manifest, sha256


def aggregate_losses(losses,bsz,device):
    keys=sorted(losses)
    pack=torch.tensor([float(losses[k].detach())*bsz for k in keys]+[bsz],dtype=torch.float64,device=device)
    if dist.is_initialized(): dist.all_reduce(pack)
    return {k:float(pack[i]) for i,k in enumerate(keys)},int(pack[-1])


def evaluate(model,dataset,device,batch_size=2,precision='fp16'):
    model.eval()
    predictions=[]
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0)
    with torch.inference_mode():
        for batch in loader:
            x=batch['ecg'].to(device)
            with torch.autocast(device_type=device.type,dtype=torch.float16 if precision=='fp16' else torch.bfloat16,
                                enabled=device.type=='cuda' and precision!='fp32'):
                pred,_=model.reconstruct(x)
            predictions.append(pred[:,:,:4000].float().cpu().numpy())
    pred=join_windows(np.concatenate(predictions))
    ref=reference100(dataset.cfg.data_root,dataset.records)
    values=pair_metrics(ref,pred,amplitude=True)
    ix=[6,8,9,10,11]
    result={k:float(np.nanmean(v[:,ix])) for k,v in values.items()}
    result['pearson']=result['pcc']
    result['undefined_pairs']={k:int((~np.isfinite(v[:,ix])).sum()) for k,v in values.items()}
    print('VAL 10s @100Hz | PCC={pcc:.6f} MAE(mV)={mae:.6f} RMSE(mV)={rmse:.6f} Amp={amplitude_ratio:.6f} PRD={prd:.3f}'.format(**result),flush=True)
    return result


def atomic_json(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2));os.replace(tmp,path)


def run(cfg):
    from train.distributed import setup_distributed, cleanup_distributed, barrier
    from train.checkpoint import CheckpointManager
    from finetune.trainer import FinetuneTrainer
    distributed,rank,local_rank,world,device=setup_distributed()
    try:
        FinetuneTrainer.set_seed(cfg.seed)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        frames,digest=load_manifest(cfg.splits_dir)
        if digest!=cfg.manifest_hash: raise ValueError('Manifest changed')
        train_split='inner_train' if cfg.phase=='TUNING' else 'train'
        if rank==0:
            cfg.create_directories()
            if not cfg.resume and any((cfg.checkpoint_dir/n).exists() for n in ('best.pt','last.pt')):
                raise FileExistsError('Output contains checkpoints; select resume or a new output directory')
            cfg.save_json()
            frames[f'fold{cfg.fold}/{train_split}.csv'].to_csv(cfg.output_dir/'train_records.csv',index=False)
            if cfg.phase=='TUNING': frames[f'fold{cfg.fold}/val.csv'].to_csv(cfg.output_dir/'val_records.csv',index=False)
            ManifestDataset(cfg,train_split)
            if cfg.phase=='TUNING': ManifestDataset(cfg,'val')
        barrier()
        train_ds=ManifestDataset(cfg,train_split,build=False)
        val_ds=ManifestDataset(cfg,'val',build=False) if cfg.phase=='TUNING' and rank==0 else None
        # One ECG per window. Use a single rank for odd-sized training splits.
        if len(train_ds)%world: raise ValueError('World size must divide training ECG count. Use NUM_GPUS=1 for odd splits.')
        sampler=DistributedSampler(train_ds,num_replicas=world,rank=rank,shuffle=True,seed=cfg.seed,drop_last=False)
        loader_generator=torch.Generator()
        loader=DataLoader(train_ds,batch_size=cfg.batch_size,sampler=sampler,num_workers=cfg.num_workers,
                          pin_memory=cfg.pin_memory,generator=loader_generator)
        model=make_model(cfg)
        provenance=None
        if cfg.train_mode=='pretrained' and not cfg.resume:
            ck,provenance=inspect_pretrained(cfg.init_checkpoint,cfg.pretrained_sha256,cfg.pretrained_provenance)
            load_student(model,ck);del ck
        elif cfg.train_mode=='FROM_SCRATCH' and cfg.init_checkpoint:
            raise ValueError('FROM_SCRATCH requires init_checkpoint=None')
        # Disable parent resume; this entry point restores richer protocol-aware state below.
        resume=cfg.resume;cfg.resume=False
        trainer=FinetuneTrainer(cfg,model,make_loss(cfg),loader)
        cfg.resume=resume
        next_batch=0; epoch_sums={}; epoch_count=0
        saved_rng=None
        if resume:
            ck=torch.load(cfg.checkpoint_path,map_location='cpu',weights_only=True)
            if ck.get('comparison_version')!=1: raise ValueError('Resume requires a new lext-protocol checkpoint')
            mutable={'resume','checkpoint_path','output_root','experiment_name','data_root','cache_dir',
                     'splits_dir','max_session_seconds','init_checkpoint','pretrained_provenance'}
            current=cfg.to_dict()
            mismatch=[k for k in current if k not in mutable and current[k]!=ck['config'].get(k)]
            if mismatch or world!=ck['world_size']: raise ValueError(f'Resume config/world-size mismatch: {mismatch}')
            model.load_state_dict(ck['model'],strict=True)
            trainer.optimizer.load_state_dict(ck['optimizer'])
            if (trainer.scheduler is None)!=(ck['scheduler'] is None): raise ValueError('Scheduler mismatch')
            if trainer.scheduler is not None: trainer.scheduler.load_state_dict(ck['scheduler'])
            if trainer.scaler.is_enabled(): trainer.scaler.load_state_dict(ck['scaler'])
            trainer.epoch=ck['epoch'];trainer.global_step=ck['global_step'];trainer.best_metric=ck['best_metric']
            trainer.history=ck['history'];trainer.skipped_steps=ck['skipped_steps']
            next_batch=ck['next_batch'];epoch_sums=ck['epoch_sums'];epoch_count=ck['epoch_count']
            saved_rng=ck['rank_rng'][rank];provenance=ck['pretrained_provenance']
            del ck
            if rank==0 and cfg.phase=='TUNING' and not (cfg.checkpoint_dir/'best.pt').exists():
                prior_best=Path(cfg.checkpoint_path).parent/'best.pt'
                if prior_best.exists():
                    previous=torch.load(prior_best,map_location='cpu',weights_only=True,mmap=True)
                    if (previous.get('comparison_version')!=1 or
                        previous['config'].get('manifest_hash')!=cfg.manifest_hash or
                        previous['config'].get('fold')!=cfg.fold or
                        previous.get('best_metric')!=trainer.best_metric):
                        raise ValueError('Prior best.pt does not belong to this resume checkpoint')
                    trainer._atomic_save(previous,cfg.checkpoint_dir/'best.pt')
                    del previous
                elif math.isfinite(trainer.best_metric):
                    print('Previous best.pt is unavailable; preserve it from prior Kaggle Output. '
                          'last.pt cannot recover historical best model weights.',flush=True)
        if rank==0:
            source_root=Path(sys.modules['finetune.model'].__file__).parents[1]
            env={'python':sys.version,'platform':platform.platform(),'torch':str(torch.__version__),'cuda':torch.version.cuda,
                 'world_size':world,'effective_batch_size':world*cfg.batch_size*cfg.grad_accum_steps,
                 'manifest_hash':digest,'pretrained':provenance,'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                 'native_source_sha256':{str(p.relative_to(source_root)):sha256(p) for p in source_root.rglob('*.py')},
                 'comparison_source_sha256':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}}
            atomic_json(cfg.output_dir/'environment.json',env)
            shutil.copyfile(train_ds.folder/'exclusions.csv',cfg.output_dir/'exclusions.csv')
            print(json.dumps(cfg.to_dict(),indent=2),flush=True)
        started=time.monotonic()

        def save(improved=False):
            nonlocal saved_rng
            rng=CheckpointManager.get_rng_state()
            ranks=[None]*world
            if distributed: dist.all_gather_object(ranks,rng)
            else: ranks=[rng]
            if rank==0:
                estimated=sum(v.numel()*v.element_size() for v in model.state_dict().values())*4+256*1024**2
                if shutil.disk_usage(cfg.checkpoint_dir).free<estimated: raise OSError('Insufficient disk for atomic checkpoint')
                state={'comparison_version':1,'world_size':world,'rank_rng':ranks,'config':cfg.to_dict(),
                    'epoch':trainer.epoch,'next_batch':next_batch,'epoch_sums':epoch_sums,'epoch_count':epoch_count,
                    'global_step':trainer.global_step,'skipped_steps':trainer.skipped_steps,'best_metric':trainer.best_metric,
                    'model':model.state_dict(),'optimizer':trainer.optimizer.state_dict(),
                    'scheduler':trainer.scheduler.state_dict() if trainer.scheduler is not None else None,
                    'scaler':trainer.scaler.state_dict(),'history':trainer.history,'pretrained_provenance':provenance}
                trainer._atomic_save(state,cfg.checkpoint_dir/'last.pt')
                if improved: trainer._atomic_save(state,cfg.checkpoint_dir/'best.pt')
                atomic_json(cfg.output_dir/'history.json',trainer.history)
                print(f'Atomic checkpoint: epoch={trainer.epoch}, next_batch={next_batch}',flush=True)
            barrier()

        while trainer.epoch<cfg.epochs:
            sampler.set_epoch(trainer.epoch)
            loader_generator.manual_seed(cfg.seed+trainer.epoch)
            iterator=iter(loader)
            frozen=trainer.epoch<cfg.freeze_encoder_epochs
            model.train();model.set_encoder_frozen(frozen)
            trainer.optimizer.param_groups[0]['weight_decay']=0 if frozen else cfg.weight_decay
            if rank==0:
                enc=sum(p.numel() for p in model.encoder.parameters());dec=sum(p.numel() for p in model.parameters())-enc
                print(f'Epoch {trainer.epoch+1}: active={dec if frozen else enc+dec:,}, frozen_by_no_grad={enc if frozen else 0:,}',flush=True)
            trainer.optimizer.zero_grad(set_to_none=True)
            epoch_started=time.monotonic();session_batches=0
            for batch_idx,batch in enumerate(iterator):
                if batch_idx<next_batch: continue
                if saved_rng is not None:
                    CheckpointManager.restore_rng_state(saved_rng);saved_rng=None
                x=batch['ecg'].to(device,non_blocking=True)
                group_start=(batch_idx//cfg.grad_accum_steps)*cfg.grad_accum_steps
                group_end=min(group_start+cfg.grad_accum_steps,len(loader))
                group_samples=min(group_end*cfg.batch_size,len(sampler))-group_start*cfg.batch_size
                with trainer.autocast_context(): output=trainer.forward_model(x)
                with torch.autocast(device_type=device.type,enabled=False): losses=trainer.criterion(output)
                trainer.scaler.scale(losses['total']*len(x)/group_samples).backward()
                sums,count=aggregate_losses(losses,len(x),device)
                for k,v in sums.items(): epoch_sums[k]=epoch_sums.get(k,0.)+v
                epoch_count+=count;session_batches+=1
                boundary=(batch_idx+1)==group_end
                if boundary:
                    trainer.scaler.unscale_(trainer.optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip,error_if_nonfinite=not trainer.scaler.is_enabled())
                    old_scale=trainer.scaler.get_scale()
                    trainer.scaler.step(trainer.optimizer);trainer.scaler.update()
                    if trainer.scaler.get_scale()>=old_scale:
                        if trainer.scheduler is not None: trainer.scheduler.step()
                        trainer.global_step+=1
                    else: trainer.skipped_steps+=1
                    trainer.optimizer.zero_grad(set_to_none=True)
                    next_batch=batch_idx+1
                if rank==0 and ((batch_idx+1)%50==0 or batch_idx+1==len(loader)):
                    elapsed=time.monotonic()-epoch_started; rate=elapsed/max(session_batches,1)
                    terms=' '.join(f'{k}={sums[k]/count:.6g}' for k in sorted(losses))
                    vram=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0
                    print(f'Epoch {trainer.epoch+1}/{cfg.epochs} batch {batch_idx+1}/{len(loader)} ETA={rate*(len(loader)-batch_idx-1):.0f}s LR={[g["lr"] for g in trainer.optimizer.param_groups]} VRAM={vram:.0f}MiB {terms}',flush=True)
                if boundary:
                    stop=torch.tensor(int(time.monotonic()-started>=cfg.max_session_seconds),device=device)
                    if distributed: dist.all_reduce(stop,op=dist.ReduceOp.MAX)
                    if stop.item() or (batch_idx+1)%cfg.save_every_batches==0:
                        save()
                    if stop.item():
                        if rank==0: print('Time budget reached; resume from last.pt, test not evaluated.',flush=True)
                        return
            # Synchronize BN buffers before full validation on rank 0 (no padded eval sampler).
            if distributed:
                for buf in model.buffers(): dist.broadcast(buf,src=0)
            val=evaluate(model,val_ds,device,cfg.batch_size,cfg.precision) if val_ds is not None else None
            if distributed:
                payload=[val];dist.broadcast_object_list(payload,src=0);val=payload[0]
            trainer.history['train'].append(dict(epoch=trainer.epoch+1,**{k:v/epoch_count for k,v in epoch_sums.items()},windows=epoch_count))
            improved=False
            if val is not None:
                val['epoch']=trainer.epoch+1;trainer.history['val'].append(val)
                score=val['pcc'];improved=math.isfinite(score) and score>trainer.best_metric
                if improved: trainer.best_metric=score
            trainer.epoch+=1;next_batch=0;epoch_sums={};epoch_count=0
            save(improved)
        if rank==0: print('Training complete. Notebook cell 10B handles TUNING test.',flush=True)
    finally:
        cleanup_distributed()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dual-root',required=True);p.add_argument('--config',required=True)
    a=p.parse_args();import_dual(a.dual_root)
    cfg=make_config(json.loads(Path(a.config).read_text()))
    run(cfg)

if __name__=='__main__':main()
