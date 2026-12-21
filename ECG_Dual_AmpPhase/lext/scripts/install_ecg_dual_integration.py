#!/usr/bin/env python3
"""Copy only new integration files into the adjacent ECG Dual repository."""
import argparse
import shutil
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dual-root',type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    assert (a.dual_root/'src/finetune/model.py').is_file()
    mapping={root/'integration/ecg_dual/src/finetune/run_lext.py':a.dual_root/'src/finetune/run_lext.py',
        root/'ecg_dual_lext_fold1_finetune.ipynb':a.dual_root/'notebooks/ecg_dual_lext_fold1_finetune.ipynb',
        root/'LEXT_COMPARISON_AUDIT.md':a.dual_root/'LEXT_COMPARISON_AUDIT.md'}
    for source,dest in mapping.items():
        assert source.is_file(),source
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,dest)
        print(dest)

if __name__=='__main__':main()
