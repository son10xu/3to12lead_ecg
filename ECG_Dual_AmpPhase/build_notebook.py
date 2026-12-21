"""Refresh the Kaggle notebook's embedded source from this directory."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
output = ROOT/'ECG_Dual_AmpPhase_10s_B4.ipynb'
source = output
nb = json.loads(source.read_text())
cells = nb['cells']
drive = [line for line in cells[1]['source'] if 'DRIVE_' in line]
files = {}
for folder in ('dual/src','lext/ecg_comparison','lext/scripts','lext/configs','lext/src','lext/tests'):
    for path in sorted((ROOT/folder).rglob('*.py')):
        data = path.read_bytes()
        compile(data,str(path),'exec')
        files[path.relative_to(ROOT).as_posix()] = data
buffer = io.BytesIO()
with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
    for name,data in files.items():
        z.writestr(name,data)
hashes = {name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
for i,cell in enumerate(cells):
    if i == 0:
        cell['source'] = ['# ECG Dual · AmpPhase · PTB-XL 10s · Fold 1\n',
          'Kaggle T4 ×2, Internet On. Chạy phiên mới từ Part 17. Cell 1 điều chỉnh trọng số. '
          'Hai epoch đầu chỉ cập nhật decoder và hai head. Cell 10B tự đánh giá best.pt trên test khi TUNING hoàn tất. '
          'Đặt AUTO_TEST=False khi thử nhiều cấu hình. Điền PTBXL_DRIVE_ID, SPLITS_DRIVE_ID và PART17_DRIVE_ID ở cell 1 hoặc sử dụng Kaggle Inputs.\n']
        continue
    lines = cell['source']
    if i == 2:
        for j,line in enumerate(lines):
            if line.startswith('SOURCE_HASHES ='):
                lines[j] = f'SOURCE_HASHES = {hashes!r}\n'
            if line.startswith('SOURCE_ZIP_BASE64 ='):
                lines[j] = f'SOURCE_ZIP_BASE64 = {base64.b64encode(buffer.getvalue()).decode()!r}\n'
    text = ''.join(lines)
    if i == 1 and 'AUX_WEIGHTS =' not in text:
        text += """
# Loss phụ. Đặt cả bốn bằng 0 để dùng baseline.
AUX_WEIGHTS = dict(aux_amp=0.10, aux_mag=0.05, aux_phase=0.05, pcc_loss=0.50)
AUTO_TEST = True
"""
    text = text.replace('dual_10s_b4','dual_amp_phase_b4').replace('_10s_b4_{PHASE','_amp_phase_b4_{PHASE')
    text = text.replace('_10s_best_test','_amp_phase_best_test')
    text = text.replace('native model/loss unchanged','AmpPhase training heads enabled by config')
    text = text.replace('**ORIGINAL_LOSSES))','**ORIGINAL_LOSSES, **AUX_WEIGHTS))')
    text = text.replace('if PHASE != "TUNING":','if not AUTO_TEST or PHASE != "TUNING":')
    if i == 8 and 'unit_env["ECG_SPLITS"]' not in text:
        text = text.replace('unit_env = env.copy()', 'unit_env = env.copy()\nunit_env["ECG_SPLITS"] = str(SPLITS)')
    if i == 11:
        text = text.replace('"pretrained_sha256","epochs")','"pretrained_sha256","epochs",*AUX_WEIGHTS)')
    compile(text,f'cell{i}','exec')
    cell.update(source=text.splitlines(True),outputs=[],execution_count=None)
assert drive and drive == [l for l in cells[1]['source'] if 'DRIVE_' in l]
assert any('**AUX_WEIGHTS' in l for l in cells[7]['source'])
assert any('not AUTO_TEST' in l for l in cells[11]['source'])
payload = ast.literal_eval(next(l for l in cells[2]['source'] if l.startswith('SOURCE_ZIP_BASE64')).split(' = ')[1])
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
    assert {k:z.read(k) for k in z.namelist()}==files
output.write_text(json.dumps(nb,indent=1,ensure_ascii=False))
print(len(files),'embedded files;',len(drive),'Drive config lines preserved')
