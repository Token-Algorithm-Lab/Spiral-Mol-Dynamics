"""Replay the accepted 20-step device-update command under CUDA memcheck."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from validate_fcrn_native_p6 import run
from validate_fcrn_esp_force_gate import sha


def main(source,out):
    original=json.loads(source.read_text())
    command=original['command']
    if command[command.index('-nsteps')+1]!='20' or '-rerun' in command:
        raise ValueError('Expected accepted 20-step dynamics command')
    tpr=Path(command[command.index('-s')+1])
    if sha(tpr)!=original['tpr_sha256']:raise ValueError('TPR changed')
    if command[command.index('-update')+1]!='gpu':raise ValueError('GPU update required')
    idle=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
    if int(idle.strip())!=0:raise RuntimeError('GPU is occupied')
    out.mkdir(parents=True,exist_ok=False)
    command[command.index('-deffnm')+1]=str(out/'run')
    command=['/usr/local/cuda-12.3/bin/compute-sanitizer','--tool','memcheck','--error-exitcode','99',*command]
    env={k:v for k,v in os.environ.items() if not k.startswith(('GMX_','SPIRAL_'))}
    env.update(original['environment'],SPIRAL_GPU_NATIVE_DIR=str(out),SPIRAL_GPU_AUDIT_DIR=str(out))
    log=run(command,env,out,'memcheck')
    if 'ERROR SUMMARY: 0 errors' not in log or 'SPIRAL native destroy: calls=21 limit=21 status=0' not in log:
        raise ValueError('Memcheck or lifecycle failed')
    receipt=json.loads((out/'native-21.json').read_text())
    if receipt['order']!=6 or receipt['mesh']!=[72]*3 or receipt['device_force_steps']!=19 or receipt['host_force_steps']!=2:
        raise ValueError('Wrong device force coverage')
    report={'passed':True,'receipt':receipt,'command':command,'source_command_sha256':sha(source),
            'script_sha256':sha(Path(__file__)),'tpr_sha256':sha(tpr),'log_sha256':sha(out/'memcheck.log')}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--command',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();main(args.command.resolve(),args.output.resolve())
