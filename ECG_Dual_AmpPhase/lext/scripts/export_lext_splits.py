#!/usr/bin/env python3
"""Export all five folds using actual valid IDs from the original records100 loader."""
import argparse
import json
import re
import sys
import warnings
import zipfile
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import load_ptbxl
from ecg_comparison.splits import create_frames, sha256, load_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records100', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('lext_splits'))
    p.add_argument('--dataset-version', default='PTB-XL-1.0.3')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(f'{a.output}: use a new directory to preserve provenance')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        signals, valid_ids, metadata = load_ptbxl(a.records100, normalize=True)
    del signals
    frames = create_frames(metadata, valid_ids)
    a.output.mkdir(parents=True)
    for rel, f in frames.items():
        path = a.output/rel
        path.parent.mkdir(exist_ok=True)
        f.to_csv(path, index=False)
    full = pd.read_csv(a.records100.parent/'ptbxl_database.csv')
    excluded = full[~full.ecg_id.isin(list(map(int,valid_ids)))][['ecg_id','patient_id','filename_lr','filename_hr']].copy()
    messages = [str(w.message) for w in caught]
    excluded['reason'] = [next((m for m in messages if re.search(rf'(?:record |Record ){rid}(?:\D|$)',m)),
                              'Excluded by original loader; inspect loader_warnings.json') for rid in excluded.ecg_id]
    excluded.to_csv(a.output/'excluded_records.csv', index=False)
    (a.output/'loader_warnings.json').write_text(json.dumps(messages, indent=2))
    summary = {'dataset_version': a.dataset_version, 'valid_records':len(valid_ids),
        'patients':int(metadata.patient_id.nunique()), 'excluded_records':len(excluded),
        'protocol':'original load_ptbxl + sequential_patient_folds, n_folds=5',
        'validation':'ceil(10% train patients), numpy default_rng(2026), selected without replacement',
        'author_checkpoint_manifest_verified':False,
        'metadata_sha256':sha256(a.records100.parent/'ptbxl_database.csv'),
        'source_sha256':{s:sha256(Path(__file__).resolve().parents[1]/s) for s in ['src/datasets.py','src/crossval.py','scripts/train_ptbxl.py']},
        'splits':{rel:{'ecgs':len(f),'patients':int(f.patient_id.nunique()),'expected_windows':len(f)} for rel,f in frames.items()}}
    (a.output/'split_summary.json').write_text(json.dumps(summary,indent=2))
    hashes = {str(f.relative_to(a.output)):sha256(f) for f in sorted(a.output.rglob('*')) if f.is_file()}
    (a.output/'manifest_sha256.json').write_text(json.dumps({'files':hashes},indent=2))
    load_manifest(a.output)
    with zipfile.ZipFile(a.output.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.output.rglob('*')):
            if f.is_file(): z.write(f, str(Path('lext_splits')/f.relative_to(a.output)))
    print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()
