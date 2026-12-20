"""ECG Dual entry point for the audited LeXT split protocol.

PYTHONPATH=src python -m finetune.run_lext --lext-root ../LeXT_Net --config config.json
DDP: PYTHONPATH=src torchrun --standalone --nproc_per_node=2 --module finetune.run_lext ...
The shared implementation lives in LeXT_Net/ecg_comparison to use its original
loader/fold implementation without ambiguous `src` package imports.
"""
import argparse
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lext-root',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    args=p.parse_args()
    lext=args.lext_root.resolve()
    if not (lext/'ecg_comparison/train.py').is_file():raise FileNotFoundError(lext/'ecg_comparison/train.py')
    # ECG Dual imports `model`, `dataset`, `finetune`; LeXT uses `src`.
    sys.path.insert(0,str(lext))
    from ecg_comparison.dual import import_dual,make_config
    from ecg_comparison.train import run
    import json
    import_dual(Path(__file__).resolve().parents[2])
    cfg=make_config(json.loads(args.config.read_text()))
    run(cfg)

if __name__=='__main__':main()
