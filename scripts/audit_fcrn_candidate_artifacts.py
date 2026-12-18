"""Summarize a failed candidate honestly without rerunning simulation."""
import hashlib
import json
from pathlib import Path
import re

root=Path(__file__).resolve().parent
states={}
for name in ('original','candidate'):
    text=(root/f'{name}-dump.txt').read_text()
    states[name]={key:[tuple(map(float,v.split(','))) for v in re.findall(
        r'^\s*'+key+r'\[\s*\d+\]\s*=\s*\{([^}]+)\}',text,re.M)] for key in ('x','v','box')}
assert len(states['original']['x'])==len(states['original']['v'])==116766
assert states['original']==states['candidate']
failures={}
for name in ('shadow-v2','shadow-p6'):
    text=(root/name/'stdout.log').read_text()
    failures[name]={'force_audit_failed':'GPU integration force audit failed' in text,
                    'energy_virial_audit_failed':'GPU integration energy/virial audit failed' in text,
                    'completed': 'Finished mdrun' in text}
paths=[root/p for p in ('runtime.tgz','candidate.tpr','candidate-p4-failed.tpr','candidate-p6.mdp',
                        'libmuparser.so.2','gmx','libgromacs.so.11','libspiralesp.so',
                        'original-dump.txt','candidate-dump.txt')]
result={'status':'blocked_by_numerical_audit','performance_available':False,
        'atoms':116766,'same_initial_state_at_dump_precision':True,'state_counts':
            {k:len(v) for k,v in states['original'].items()},'failures':failures,
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
(root/'failure-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
