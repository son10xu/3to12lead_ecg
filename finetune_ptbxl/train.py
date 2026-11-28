"""Run from repository root: python -m finetune_ptbxl.train --help."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import CLASSES, ClassificationDataset, check_patient_splits
from .metrics import classification_metrics
from .model import from_pretrained, load_classifier


def evaluate(model, loader, device, criterion):
    model.eval()
    targets, probabilities, total = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total += criterion(logits, y).item() * len(y)
            targets.append(y.cpu().numpy())
            probabilities.append(logits.sigmoid().cpu().numpy())
    y, p = np.concatenate(targets), np.concatenate(probabilities)
    metrics = classification_metrics(y, p)
    metrics['loss'] = total / len(y)
    return metrics, y, p


def save_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--pretrained', type=Path, default=Path('checkpoints/code15_full_ddp/best.pt'))
    parser.add_argument('--output', type=Path, default=Path('runs/finetune_ptbxl'))
    parser.add_argument('--source', choices=['student', 'teacher'], default='student')
    parser.add_argument('--leads', nargs='+', type=str.upper, default=None)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--freeze-epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--lr-encoder', type=float, default=1e-5)
    parser.add_argument('--lr-head', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--pos-weight', action='store_true', help='Use class weights from training labels only')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Debug only: limit each split to this many randomly selected ECGs')
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 2:
        parser.error('--max-samples must be at least 2')
    if args.epochs < 1 or args.batch_size < 1 or args.freeze_epochs < 0 or args.workers < 0 or args.patience < 1:
        parser.error('Invalid epoch, batch size, worker or patience value')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = from_pretrained(args.pretrained, args.source, args.leads, args.dropout)
    datasets = [ClassificationDataset(args.data_root, split, model.encoder.signal_length)
                for split in ('train', 'val', 'test')]
    check_patient_splits(datasets)
    if args.max_samples is not None:
        rng = np.random.default_rng(args.seed)
        for dataset in datasets:
            indices = rng.permutation(len(dataset))[:args.max_samples]
            dataset.df = dataset.df.iloc[indices].reset_index(drop=True)
            dataset.targets = dataset.targets[indices]
        print('DEBUG RUN: metrics on small subsets are not benchmark results.', flush=True)
    # Never silently overwrite an existing run.
    args.output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2))
    for split, dataset in zip(('train', 'val', 'test'), datasets):
        dataset.df[['ecg_id', 'patient_id', 'strat_fold']].to_csv(args.output / f'{split}_records.csv', index=False)
    generator = torch.Generator().manual_seed(args.seed)
    loaders = [DataLoader(d, batch_size=args.batch_size, shuffle=(i == 0),
                          num_workers=args.workers, generator=generator if i == 0 else None)
               for i, d in enumerate(datasets)]
    device = torch.device(args.device)
    model.to(device)
    positive = datasets[0].targets.sum(axis=0)
    weight = torch.tensor((len(datasets[0]) - positive) / np.maximum(positive, 1),
                          dtype=torch.float32, device=device) if args.pos_weight else None
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': args.lr_encoder},
        {'params': model.head.parameters(), 'lr': args.lr_head},
    ], weight_decay=args.weight_decay)
    best, stale = -float('inf'), 0
    for epoch in range(args.epochs):
        model.freeze_encoder(epoch < args.freeze_epochs)
        model.train()
        total = 0.0
        for x, y in loaders[0]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(y)
        metrics, _, _ = evaluate(model, loaders[1], device, criterion)
        score = metrics['macro_auroc']
        if score is None or not np.isfinite(score):
            raise ValueError('Validation AUROC is undefined; check validation labels')
        improved = score > best
        best = max(best, score)
        stale = 0 if improved else stale + 1
        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'encoder_config': model.encoder_config, 'leads': model.leads,
                 'dropout': args.dropout, 'classes': CLASSES, 'epoch': epoch + 1,
                 'best_macro_auroc': best, 'config': config, 'threshold': 0.5,
                 'preprocessing': {'sampling_rate': 400, 'bandpass_hz': [0.5, 40], 'units': 'mV'}}
        save_checkpoint(args.output / 'last.pt', state)
        if improved:
            save_checkpoint(args.output / 'best.pt', state)
        row = {'epoch': epoch + 1, 'train_loss': total / len(datasets[0]), 'val': metrics}
        with (args.output / 'history.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        print(json.dumps(row), flush=True)
        if stale >= args.patience and epoch >= args.freeze_epochs:
            break
    model, _ = load_classifier(args.output / 'best.pt', device)
    metrics, targets, probabilities = evaluate(model, loaders[2], device, criterion)
    (args.output / 'test_metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    np.savez_compressed(args.output / 'test_predictions.npz', targets=targets,
                        probabilities=probabilities, ecg_ids=datasets[2].df.ecg_id.to_numpy(), classes=CLASSES)
    print('Test:', json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
