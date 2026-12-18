"""Repeat the archived FcRn 50k run on its original SXM2 host, without tuning."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
ORIGINAL=Path('/home/ubuntu/Spiral-Mol-Dynamics-smoke/artifacts/fcrn_gromacs/native_6c97_ab_gmx')
GMX=Path('/home/ubuntu/opt/gromacs-2026.3-cuda/bin/gmx')
TPR=ORIGINAL/'nvt_50k.tpr'
OLD=ORIGINAL/'nvt_50k.log'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(OLD)=='00c6689b4472aa24af5028b643d4883849941e84aa8e209a80277ffc2944ad19'
env={k:v for k,v in os.environ.items() if not k.startswith(('GMX_','SPIRAL_','OMP_'))}
env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='8',
           LD_LIBRARY_PATH='/home/ubuntu/envs/gromacs-2026-cuda/lib')
rows=[]
for i in range(3):
    case=HERE/f'repeat-{i+1}';case.mkdir(exist_ok=False)
    shutil.copy2(TPR,case/'nvt_50k.tpr')
    assert sha(case/'nvt_50k.tpr')==sha(TPR)
    preflight=subprocess.check_output(['nvidia-smi'],text=True)
    (case/'preflight.log').write_text(preflight)
    command=[str(GMX),'mdrun','-deffnm','nvt_50k','-ntmpi','1','-ntomp','8',
             '-nb','gpu','-pme','gpu','-bonded','gpu','-update','gpu','-pin','on']
    start=time.monotonic()
    with (case/'stdout.log').open('w') as output:
        subprocess.run(command,cwd=case,env=env,stdout=output,stderr=subprocess.STDOUT,check=True,timeout=240)
    elapsed=time.monotonic()-start
    log=(case/'nvt_50k.log').read_text()
    if 'Finished mdrun' not in log or 'LINCS WARNING' in log:raise RuntimeError('Incomplete or unstable run')
    perf=re.search(r'Performance:\s+([\d.]+)',log)
    assert perf and re.search(r'nsteps\s+= 50000',log)
    assert 'PP task will update and constrain coordinates on the GPU' in log
    row={'repeat':i+1,'ns_day':float(perf[1]),'outer_seconds':elapsed,
         'percent_vs_179_235':(float(perf[1])/179.235-1)*100,'log_sha256':sha(case/'nvt_50k.log')}
    rows.append(row)
    (case/'receipt.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row),flush=True)
result={'scope':'historical baseline reproduction, original FcRn TPR/host/CLI; no optimization applied',
        'completed_utc':datetime.now(timezone.utc).isoformat(),'historical_ns_day':179.235,
        'rows':rows,'median_ns_day':statistics.median(r['ns_day'] for r in rows),
        'input_sha256':sha(TPR),'historical_log_sha256':sha(OLD),'gmx_sha256':sha(GMX),
        'script_sha256':sha(Path(__file__)),'environment':{k:env[k] for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','LD_LIBRARY_PATH')},
        'limitation':'historical executable hash and full environment not recorded; current identity frozen, same recorded executable path/version'}
result['median_percent_change']=(result['median_ns_day']/179.235-1)*100
(HERE/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
