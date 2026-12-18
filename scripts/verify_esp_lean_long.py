"""Verify downloaded same-binary lean-host benchmark evidence."""
import hashlib
import json
from pathlib import Path
import sys


def main():
    root=Path(sys.argv[1])
    out=root/'lean-long'
    report=json.loads((out/'report.json').read_text())
    previous=json.loads((root/'results/report.json').read_text())
    assert report['lean_pair'] and len(report['guards'])==3
    assert all(g['passed'] for g in report['guards'])
    assert len(report['runs'])==3
    shadow,off,on=report['runs']
    assert shadow['shadow'] and shadow['lean'] and shadow['steps']==200
    for key in ('max_shadow_force_relative','max_shadow_energy_relative','max_shadow_virial_relative'):
        assert shadow['receipt'][key]<2e-5
    commands=[]
    for row,enabled in ((off,False),(on,True)):
        assert row['steps']==50000 and row['lean']==enabled and row['trim'] and not row['shadow']
        assert row['receipt']['context_calls']==50001 and row['receipt']['frame']==50001
        assert not row['receipt']['cpu_shadow_retained']
        folder=out/row['name']
        logs=(folder/'stdout.log').read_text()+(folder/'run.log').read_text()
        assert 'context reset status 0' in logs and 'LINCS WARNING' not in logs
        command=json.loads((folder/'command.json').read_text())
        env=command['environment']
        assert env.pop('SPIRAL_GPU_LEAN_HOST',None)==('1' if enabled else None)
        env.pop('SPIRAL_GPU_AUDIT_DIR')
        args=command['argv']
        args[args.index('-deffnm')+1]='NORMALIZED_OUTPUT'
        assert args[args.index('-resetstep')+1]=='5000'
        commands.append((args,env))
    assert commands[0]==commands[1]
    verified=[]
    for path,digest in report['sha256'].items():
        name=Path(path).name
        if name in ('libgromacs.so.11','libspiralesp.so','spiral_gpu_audit.h'):
            assert previous['sha256'][path]==digest
        local=root/name
        if local.is_file():
            assert hashlib.sha256(local.read_bytes()).hexdigest()==digest
            verified.append(name)
    assert abs(report['throughput_ratio']-on['ns_day']/off['ns_day'])<1e-12
    print(json.dumps({'verified':True,'local_hashes':verified,'off_ns_day':off['ns_day'],
                      'on_ns_day':on['ns_day'],'ratio':report['throughput_ratio'],
                      'limitation':'one pair; endpoint thermodynamics only'},indent=2))


if __name__=='__main__':
    main()
