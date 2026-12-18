"""Bounded native GPU p6/72 reruns against frozen double-precision references."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess

from audit_fcrn_esp_energy import read_energy, electrostatic_energy
from audit_fcrn_esp_virial import read_virial, tensor_difference
from validate_fcrn_esp_force_gate import sha, atoms_from_topology, groups_for, compare
from analyze_fcrn_force_gate import cavity_mapping
from scan_fcrn_esp_accuracy import forces, electrostatic


ROOT=Path('/home/ubuntu/spiral-esp-audit')
BASE=ROOT/'esp-native-short-20260924'


def run(command,env,folder,name,stdin=None,expected_failure=None):
    with (folder/(name+'.log')).open('w') as log:
        result=subprocess.run([str(x) for x in command],env=env,cwd=folder,input=stdin,text=True,
                              stdout=log,stderr=subprocess.STDOUT,timeout=300)
    text=(folder/(name+'.log')).read_text()
    if expected_failure:
        if result.returncode==0 or expected_failure not in ' '.join(text.split()):
            raise RuntimeError('Expected rejection absent: '+text[-5000:])
    elif result.returncode!=0:
        raise RuntimeError(text[-5000:])
    return text


def environment(build,folder,gpu,stage_timing=False,fast_wrap=False,real_fft=False,
                full_list=False):
    env={k:v for k,v in os.environ.items() if not k.startswith(('GMX_','SPIRAL_'))}
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               LD_LIBRARY_PATH=f'{build}:{BASE}/build/lib',GMXLIB=str(BASE/'source/share/top'),
               GMX_PRINT_LONGFORMAT='1')
    env.update(SPIRAL_GPU_NATIVE='1',SPIRAL_GPU_SHORT_RANGE='1',SPIRAL_GPU_NATIVE_DIR=str(folder),
               SPIRAL_GPU_MD_EXPERIMENT='1',SPIRAL_GPU_FCRN_EXPERIMENT='1',SPIRAL_GPU_AUDIT_DIR=str(folder))
    if stage_timing:
        env['SPIRAL_GPU_STAGE_TIMING']='1'
    if fast_wrap:
        env['SPIRAL_GPU_FAST_WRAP']='1'
    if real_fft:
        env['SPIRAL_GPU_REAL_FFT']='1'
    if full_list:
        env['SPIRAL_MD_GPU_FULL_LIST']='1'
    return env


def main(args):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    inputs=args.inputs.resolve();build=args.build.resolve()
    manifest=json.loads((inputs/'manifest.json').read_text())
    for name,record in manifest['files'].items():
        if sha(inputs/name)!=record['sha256']:raise ValueError('Input hash mismatch: '+name)
    status=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),
        '--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    if int(status.strip().split(',')[2])!=0:raise RuntimeError('GPU is occupied: '+status)
    atoms=atoms_from_topology(inputs/'pme-expanded.top');groups=groups_for(atoms)
    cavity,mapping=cavity_mapping(atoms,inputs/'6C97.cif',inputs/'ucb_cavity_residues.json')
    groups['ucb_cavity']=cavity
    groups['ucb_cavity_heavy']=[i for i in cavity if not atoms[i]['atom_name'].lstrip('0123456789').startswith('H')]
    gmx=BASE/'build/bin/gmx'
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'gpu_preflight':status.strip(),
        'scope':'Native GPU short-range and resident ESP p6/72; frozen-coordinate reruns, not throughput',
        'gate':{'force_group_relative_l2':1e-4,'energy_relative':1e-4,'virial_relative_frobenius':1e-4},
        'input_manifest_sha256':sha(inputs/'manifest.json'),'script_sha256':sha(Path(__file__)),
        'stage_timing':args.stage_timing,
        'fast_wrap':args.fast_wrap,
        'real_fft':args.real_fft,'full_list':args.full_list,
        'cavity_mapping':mapping,'frames':{},'sha256':{str(p):sha(p) for p in
            (gmx,build/'libgromacs.so.11',build/'libspiralesp.so',build/'libmuparser.so.2')
            + ((build/'libspiralpairlist.so',) if args.full_list else ())}}
    env=environment(build,out,args.gpu,args.stage_timing,args.fast_wrap,args.real_fft,
                    args.full_list)
    run([gmx,'--version'],env,out,'version')
    loaded=run(['ldd',gmx],env,out,'ldd')
    for name in ('libgromacs.so.11','libspiralesp.so','libmuparser.so.2') + (
        ('libspiralpairlist.so',) if args.full_list else ()):
        if str(build/name) not in loaded:raise ValueError('Unexpected library resolution: '+name)
    for frame in args.frames:
        folder=out/frame;folder.mkdir()
        states={};vectors={}
        for state in ('charged','neutral'):
            work=folder/state;work.mkdir();env=environment(build,work,args.gpu,args.stage_timing,args.fast_wrap,args.real_fft,args.full_list)
            tpr=inputs/(state+'.tpr');prefix=work/'run'
            command=[gmx,'mdrun','-s',tpr,'-rerun',inputs/'frames'/(frame+'.gro'),'-deffnm',prefix,
                     '-ntmpi','1','-ntomp','1','-nb','gpu','-pme','gpu','-bonded','cpu','-update','cpu',
                     '-pin','off','-notunepme','-debug','1']
            log=run(command,env,work,'mdrun')
            native=json.loads((work/'native-1.json').read_text())
            if native['order']!=6 or native['mesh']!=[72]*3 or not native['compute_energy_virial']:
                raise ValueError('Wrong native resident path')
            if ('SPIRAL native fast-wrap enabled' in log)!=args.fast_wrap:
                raise ValueError('Resident wrap mode marker did not match the requested mode')
            if ('SPIRAL native real-FFT enabled' in log)!=args.real_fft:
                raise ValueError('Resident FFT mode marker did not match the requested mode')
            if ('Spiral-MD GPU full list active' in log)!=args.full_list:
                raise ValueError('GPU final-list marker did not match the requested mode')
            if 'SPIRAL CUDA short-range ESP' not in log or 'SPIRAL native destroy: calls=1 limit=2 status=0' not in log:
                raise ValueError('Missing short-range path or successful lifecycle')
            if 'Finished mdrun' not in prefix.with_suffix('.log').read_text():raise ValueError('Incomplete rerun')
            debug=list(work.glob('*.debug'))
            if len(debug)!=1:raise ValueError('Missing debug virial')
            tensor=read_virial(debug[0].read_text())
            xvg=work/'energy.xvg'
            run([gmx,'energy','-f',prefix.with_suffix('.edr'),'-o',xvg,'-dp'],env,work,'energy',
                ' '.join(map(str,range(1,12)))+'\n0\n')
            fx=work/'forces.xvg'
            run([gmx,'traj','-s',tpr,'-f',prefix.with_suffix('.trr'),'-of',fx,'-fp'],env,work,'forces','System\n')
            vectors[state]=forces(fx)
            states[state]=dict(read_energy(xvg.read_text()),virial_kj_mol=tensor,native_receipt=native,
                force_sha256=sha(fx),debug_sha256=sha(debug[0]),edr_sha256=sha(prefix.with_suffix('.edr')),
                command=list(map(str,command)),environment={k:v for k,v in env.items()
                    if k.startswith(('GMX_','SPIRAL_','CUDA_','OMP_','OPENBLAS_')) or k=='LD_LIBRARY_PATH'})
        vector=electrostatic(vectors['charged'],vectors['neutral'])
        ref=electrostatic(*(forces(inputs/'reference'/frame/(state+'-forces.xvg')) for state in ('charged','neutral')))
        force=compare(vector,ref,atoms,groups)
        scalar=electrostatic_energy(**states)
        reference=manifest['references'][frame]
        delta=scalar['electrostatic_kj_mol']-reference['electrostatic_energy_kj_mol']
        scalar.update(difference_kj_mol=delta,relative_difference=abs(delta/reference['electrostatic_energy_kj_mol']))
        tensor=[[c-n for c,n in zip(cr,nr)] for cr,nr in zip(states['charged']['virial_kj_mol'],states['neutral']['virial_kj_mol'])]
        virial=tensor_difference(tensor,reference['electrostatic_virial_kj_mol'])
        passed=all(item['relative_l2']<=1e-4 for item in force['groups'].values()) and scalar['relative_difference']<=1e-4 and virial['relative_frobenius']<=1e-4
        report['frames'][frame]={'states':states,'force':force,'energy':scalar,'virial':virial,'passed':passed}
        (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'frame':frame,'force':{g:force['groups'][g]['relative_l2'] for g in ('all','protein','ucb_cavity','ions')},
                          'energy':scalar['relative_difference'],'virial':virial['relative_frobenius'],'passed':passed}),flush=True)
        if not passed:raise RuntimeError('Frozen-frame gate failed; no benchmark permitted')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--stage-timing',action='store_true')
    parser.add_argument('--fast-wrap',action='store_true')
    parser.add_argument('--real-fft',action='store_true')
    parser.add_argument('--full-list',action='store_true')
    parser.add_argument('--frames',nargs='+',choices=('em','nvt_5k','nvt_50k'),default=['em','nvt_5k','nvt_50k'])
    main(parser.parse_args())
