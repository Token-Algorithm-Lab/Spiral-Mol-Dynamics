"""Check final native integration receipts, source identity, and benchmark scope."""
import hashlib
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
gate=json.loads((root/'results-v5/report.json').read_text())
bench=json.loads((root/'benchmark-v2/report.json').read_text())
assert gate['memcheck_passed'] and len(gate['guards'])==2 and all(x['passed'] for x in gate['guards'])
assert len(gate['runs'])==3
for row in gate['runs']:
    assert row['max_force']<2e-5 and row['max_energy']<2e-5
    counts=row['force_path_counts']
    assert counts['device_force_steps']+counts['host_force_steps']==row['frames']
    if row['frames']==21:assert counts['device_force_steps']>0
    if 'gpu-update' in row['name']:
        assert 'will update and constrain coordinates on the GPU' in (root/'results-v5'/row['name']/'stdout.log').read_text()
assert len(bench['rows'])==6
memcheck=(root/'memcheck-20/stdout.log').read_text()
assert 'ERROR SUMMARY: 0 errors' in memcheck and 'calls=21 limit=21 status=0' in memcheck
assert json.loads((root/'memcheck-20/native-21.json').read_text())['device_force_steps']>0
for row in bench['rows']:
    if row['kind']=='esp':
        c=row['force_path_counts']
        assert c['device_force_steps']>0 and c['device_force_steps']+c['host_force_steps']==201
for path,digest in bench['sha256'].items():
    if Path(path).name in ('libgromacs.so.11','libspiralesp.so'):assert gate['sha256'][path]==digest
verified=0
for path,digest in gate['sha256'].items():
    local=root/Path(path).name
    if local.is_file():
        assert hashlib.sha256(local.read_bytes()).hexdigest()==digest,str(local)
        verified+=1
print(json.dumps({'verified':True,'local_source_hashes':verified,'medians':bench['medians'],
    'gpu_force_steps_20':gate['runs'][-1]['force_path_counts'],'scope':'bounded diagnostic integration, not production'},indent=2))
