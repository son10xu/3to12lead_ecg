"""Exact repository fold assignment, with an additional patient-wise tuning split."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

COLUMNS = ['ecg_id', 'patient_id', 'filename_lr', 'filename_hr', 'fold', 'split']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def create_frames(metadata, valid_ids):
    from src.crossval import sequential_patient_folds
    ids = [int(x) for x in valid_ids]
    assert len(ids) == len(set(ids)) and ids == sorted(ids)
    m = metadata.loc[ids].copy()
    assert m.patient_id.notna().all(), 'patient_id required; record-wise fallback forbidden'
    assert (m.patient_id.astype(float) % 1 == 0).all()
    m['patient_id'] = m.patient_id.astype('int64')
    m = m.reset_index()
    patients = m.patient_id.astype(str).tolist()
    frames = {}
    for k, (tr, te) in enumerate(sequential_patient_folds(list(map(str, ids)), patients, 5), 1):
        train, test = m.iloc[tr].copy(), m.iloc[te].copy()
        pats = train.patient_id.drop_duplicates().to_numpy()
        nval = max(1, math.ceil(.1 * len(pats)))
        assert nval < len(pats)
        selected = np.random.default_rng(2026).choice(pats, nval, replace=False)
        val_mask = train.patient_id.isin(selected)
        for name, frame in [('train', train), ('test', test),
                            ('inner_train', train[~val_mask].copy()), ('val', train[val_mask].copy())]:
            frame['fold'], frame['split'] = k, name
            frames[f'fold{k}/{name}.csv'] = frame[COLUMNS].reset_index(drop=True)
    validate_frames(frames)
    return frames


def validate_frames(frames):
    universe, tests = None, []
    for k in range(1, 6):
        parts = {s: frames[f'fold{k}/{s}.csv'] for s in ('train','inner_train','val','test')}
        for s, f in parts.items():
            assert list(f.columns) == COLUMNS
            assert len(f) and not f.ecg_id.duplicated().any() and f.patient_id.notna().all()
            assert (f.fold == k).all() and (f.split == s).all()
        for a,b in [('train','test'), ('inner_train','val')]:
            for col in ('ecg_id','patient_id'):
                assert not set(parts[a][col]) & set(parts[b][col]), f'{k}: {a}/{b} {col} overlap'
        train, test = set(parts['train'].ecg_id), set(parts['test'].ecg_id)
        assert train == set(parts['inner_train'].ecg_id) | set(parts['val'].ecg_id)
        u = train | test
        universe = u if universe is None else universe
        assert universe == u
        tests.extend(test)
        # All subset rows must have identical metadata, not merely identical IDs.
        joined = pd.concat([parts['train'],parts['test']]).set_index('ecg_id')
        for s in ('inner_train','val'):
            p = parts[s].set_index('ecg_id')
            pd.testing.assert_frame_equal(p[['patient_id','filename_lr','filename_hr']],
                joined.loc[p.index, ['patient_id','filename_lr','filename_hr']])
    assert len(tests) == len(set(tests)) and set(tests) == universe
    base = pd.concat([frames['fold1/train.csv'], frames['fold1/test.csv']]).sort_values('ecg_id')
    # Compare every row/order to the original implementation, also on loaded CSVs.
    from src.crossval import sequential_patient_folds
    original = sequential_patient_folds(base.ecg_id.astype(str).tolist(), base.patient_id.astype(str).tolist(), 5)
    for k,(tr,te) in enumerate(original,1):
        for s,ix in [('train',tr),('test',te)]:
            assert frames[f'fold{k}/{s}.csv'].ecg_id.tolist() == base.iloc[ix].ecg_id.tolist()
            cols = ['ecg_id','patient_id','filename_lr','filename_hr']
            pd.testing.assert_frame_equal(frames[f'fold{k}/{s}.csv'][cols].reset_index(drop=True),
                                          base.iloc[ix][cols].reset_index(drop=True))


def load_manifest(folder):
    folder = Path(folder)
    hashes = json.loads((folder/'manifest_sha256.json').read_text())
    required = {f'fold{k}/{s}.csv' for k in range(1,6) for s in ('train','inner_train','val','test')}
    assert required <= set(hashes['files'])
    for rel, expected in hashes['files'].items():
        path = (folder/rel).resolve()
        assert path.is_relative_to(folder.resolve())
        assert sha256(path) == expected, f'Manifest hash mismatch: {rel}'
    frames = {rel: pd.read_csv(folder/rel) for rel in sorted(required)}
    validate_frames(frames)
    return frames, sha256(folder/'manifest_sha256.json')
