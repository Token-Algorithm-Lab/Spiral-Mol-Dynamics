"""Run our GPU ESP library on the archived FcRn TPR, on the original SXM2 host."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE=Path(__file__).resolve().parent
TPR=Path('/home/ubuntu/Spiral-Mol-Dynamics-smoke/artifacts/fcrn_gromacs/native_6c97_ab_gmx/nvt_50k.tpr')
STOCK=Path('/home/ubuntu/opt/gromacs-2026.3-cuda/bin/gmx')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(TPR)=='3cffbbea0a294f44dc86437705868ad080ab087ebdfa81a4cd167d49d8c09936'
base={k:v for k,v in os.environ.items() if not k.startswith(('GMX_','SPIRAL_','OMP_'))}
base.update(CUDA_VISIBLE_DEVICES='0',LD_LIBRARY_PATH='/home/ubuntu/envs/gromacs-2026-cuda/lib')
candidate_env=dict(base,LD_LIBRARY_PATH=str(HERE)+':'+base['LD_LIBRARY_PATH'],
                   GMXLIB='/home/ubuntu/opt/gromacs-2026.3-cuda/share/gromacs/top')
source=TPR.parent
mdp_text,count=re.subn(r'(?m)^(pme_order\s*=\s*)4\s*$',r'\g<1>6',(source/'nvt_50k.mdp').read_text())
assert count==1
(HERE/'candidate-p6.mdp').write_text(mdp_text)
with (HERE/'grompp.log').open('w') as output:
    subprocess.run([str(HERE/'gmx'),'grompp','-f',str(HERE/'candidate-p6.mdp'),'-c',str(source/'em.gro'),
                    '-p',str(source/'topol.top'),'-o',str(HERE/'candidate.tpr'),'-po',str(HERE/'resolved.mdp')],
                   cwd=source,env=candidate_env,stdout=output,stderr=subprocess.STDOUT,check=True,timeout=120)
states={}
for name,exe,tpr,environment in [('original',STOCK,TPR,base),('candidate',HERE/'gmx',HERE/'candidate.tpr',candidate_env)]:
    dump=subprocess.check_output([str(exe),'dump','-s',str(tpr)],env=environment,text=True,stderr=subprocess.DEVNULL)
    states[name]={key:[tuple(map(float,m.split(','))) for m in re.findall(r'^\s*'+key+r'\[\s*\d+\]\s*=\s*\{([^}]+)\}',dump,re.M)]
                  for key in ('x','v','box')}
    (HERE/f'{name}-dump.txt').write_text(dump)
assert len(states['original']['x'])==116766 and len(states['candidate']['x'])==116766
assert len(states['original']['v'])==116766 and len(states['candidate']['v'])==116766
assert states['original']==states['candidate'],'Initial states differ at gmx dump precision'
rows=[]
for name,steps,threads in [('shadow',20,1),('candidate',200,1),('stock',200,8)]:
    case=HERE/(name+'-p6');case.mkdir(exist_ok=False)
    env=dict(base,OMP_NUM_THREADS=str(threads))
    ours=name!='stock'
    exe=HERE/'gmx' if ours else STOCK
    if ours:
        env.update(LD_LIBRARY_PATH=str(HERE)+':'+base['LD_LIBRARY_PATH'],SPIRAL_GPU_AUDIT_DIR=str(case),
                   SPIRAL_GPU_FCRN_EXPERIMENT='1',SPIRAL_GPU_MD_EXPERIMENT='1',SPIRAL_GPU_VIRIAL_DERIVATIVE='author')
        if name=='candidate':env['SPIRAL_GPU_SKIP_CPU_RECIPROCAL']='1'
    args=[str(exe),'mdrun','-s',str(HERE/'candidate.tpr' if ours else TPR),'-deffnm',str(case/'md'),'-nsteps',str(steps),'-ntmpi','1',
          '-ntomp',str(threads),'-nb','cpu' if ours else 'gpu','-pme','cpu' if ours else 'gpu',
          '-bonded','cpu' if ours else 'gpu','-update','cpu' if ours else 'gpu','-pin','on']
    if steps==200:args+=['-resetstep','20']
    start=time.monotonic()
    with (case/'stdout.log').open('w') as output:
        subprocess.run(args,env=env,cwd=case,stdout=output,stderr=subprocess.STDOUT,timeout=180,check=True)
    outer=time.monotonic()-start
    log=(case/'md.log').read_text();stdout=(case/'stdout.log').read_text()
    assert 'Finished mdrun' in log and 'LINCS WARNING' not in log+stdout
    perf=re.search(r'Performance:\s+([\d.]+)',log)
    assert perf
    row={'name':name,'steps':steps,'threads':threads,'ns_day':float(perf[1]),'outer_seconds':outer}
    if ours:
        receipt=json.loads((case/f'audit-frame-{steps+1}.json').read_text())
        assert receipt['context_calls']==steps+1 and receipt['context_created']==1
        assert 'context reset status 0' in stdout
        row['audit']=receipt
    rows.append(row)
    (case/'receipt.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row),flush=True)
result={'scope':'actual GPU ESP candidate on rebuilt compatible FcRn TPR and original SXM2 GPU0; short feasibility, not 50k benchmark',
        'initial_coordinates_velocities_box_equal_at_dump_precision':True,
        'rows':rows,'candidate_is_optimized_release':False,
        'limitations':['candidate CPU short-range and single thread versus native GPU short-range and eight threads',
                      'candidate uses sixth-order ESP; original fourth-order attempt failed force audit',
                      'ESP versus PME accuracy not matched','200 steps too short for stable throughput'],
        'sha256':{str(p):sha(p) for p in (TPR,HERE/'candidate.tpr',source/'nvt_50k.mdp',source/'em.gro',source/'topol.top',HERE/'gmx',HERE/'libgromacs.so.11',HERE/'libspiralesp.so',STOCK,Path(__file__))}}
(HERE/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
