"""Remote GPU p6 lifecycle, p4 regression, explicit rejections, and CUDA memcheck."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import numpy as np

from validate_fcrn_native_p6 import BASE, ROOT, environment, run
from validate_fcrn_esp_force_gate import sha
from repair_fcrn_chargeoff_gate import differences


def xvg(path):
    with path.open() as source:
        result=np.loadtxt((line for line in source if line.strip() and not line.lstrip().startswith(('#','@'))),ndmin=2)
    if not np.isfinite(result).all():raise ValueError('Nonfinite output')
    return result


def main(args):
    build=args.build.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    inputs=build/'inputs';gmx=BASE/'build/bin/gmx'
    old=ROOT/'esp-native-resident-lazy-scalars-20260924'
    preflight=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
    if int(preflight.strip())!=0:raise RuntimeError('GPU 0 is occupied')
    report={'scope':'p4 same-frame regression; 20-step p6 GPU update with CPU same-trajectory rerun; memcheck',
            'stage_timing':args.stage_timing,
            'fast_wrap':args.fast_wrap,
            'runs':{},'guards':{},'script_sha256':sha(Path(__file__)),
            'prior_frozen_frame_gate_sha256':sha(build/'validation/report.json')}
    prior=json.loads((build/'validation/report.json').read_text())
    if set(prior['frames'])!={'em','nvt_5k','nvt_50k'} or not all(v['passed'] for v in prior['frames'].values()):
        raise ValueError('Three-frame gate required before dynamics smoke')
    def save():(out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    def md(name,tpr,steps=1,rerun=None,library=build,cpu=False,reject=None,sanitize=False):
        folder=out/name;folder.mkdir();env=environment(library,folder,0,args.stage_timing,args.fast_wrap)
        if cpu:
            env={k:v for k,v in env.items() if not k.startswith('SPIRAL_')}
            env['CUDA_VISIBLE_DEVICES']=''
        if name=='reject-no-optin':
            env={k:v for k,v in env.items() if not k.startswith('SPIRAL_')}
        command=[gmx,'mdrun','-s',tpr,'-deffnm',folder/'run','-ntmpi','1','-ntomp','1',
                 '-nb','cpu' if cpu else 'gpu','-pme','cpu' if cpu else 'gpu',
                 '-bonded','cpu' if cpu or rerun else 'gpu','-update','cpu' if cpu or rerun else 'gpu',
                 '-pin','off','-notunepme']
        command+=['-nsteps',str(steps)]
        if rerun:command+=['-rerun',rerun]
        if sanitize:command=['/usr/local/cuda-12.3/bin/compute-sanitizer','--tool','memcheck','--error-exitcode','99',*command]
        loaded=run(['ldd',gmx],env,folder,'ldd')
        if str(library/'libgromacs.so.11') not in loaded:raise ValueError('Wrong runtime')
        (folder/'command.json').write_text(json.dumps({'command':list(map(str,command)),
            'environment':{k:v for k,v in env.items() if k.startswith(('GMX_','SPIRAL_','CUDA_','OMP_','OPENBLAS_')) or k=='LD_LIBRARY_PATH'},
            'tpr_sha256':sha(tpr)},indent=2)+'\n')
        text=run(command,env,folder,'mdrun',expected_failure=reject)
        if reject:
            report['guards'][name]=True;save();return folder,None
        log=(folder/'run.log').read_text()
        if 'Finished mdrun' not in log or 'LINCS WARNING' in text+log:raise RuntimeError('MD smoke incomplete or LINCS warning')
        receipt=None
        if not cpu:
            count=1 if rerun else steps+1
            receipt=json.loads((folder/f'native-{count}.json').read_text())
            if f'SPIRAL native destroy: calls={count} limit={steps+1} status=0' not in text:raise ValueError('Lifecycle not closed')
            if name.startswith('p6') and (name!='p6-cpu-rerun'):
                if ('SPIRAL native fast-wrap enabled' in text)!=args.fast_wrap:
                    raise ValueError('Resident wrap mode marker did not match the requested mode')
        if sanitize:
            if 'ERROR SUMMARY: 0 errors' not in text:raise ValueError('Memcheck failed')
            report['memcheck_passed']=True
        return folder,receipt
    def extract(folder,tpr):
        env=environment(build,folder,0)
        run([gmx,'traj','-s',tpr,'-f',folder/'run.trr','-of',folder/'forces.xvg','-fp'],env,folder,'forces','System\n')
        run([gmx,'energy','-f',folder/'run.edr','-o',folder/'energy.xvg','-dp'],env,folder,'energy',
            'Potential\nCoulomb-(SR)\nCoul.-recip.\n\n')
        return xvg(folder/'forces.xvg'),xvg(folder/'energy.xvg')
    def comparison(name,left,right,tpr):
        a,ae=extract(left,tpr);b,be=extract(right,tpr)
        if a.shape!=b.shape or a.shape[1]!=116766*3+1 or not np.allclose(a[:,0],b[:,0],rtol=0,atol=1e-7):
            raise ValueError('Force frame mismatch')
        indices=[]
        for time in ae[:,0]:
            matching=np.flatnonzero(np.isclose(be[:,0],time,rtol=0,atol=1e-7))
            if len(matching)!=1:raise ValueError('Energy time mismatch')
            indices.append(int(matching[0]))
        be=be[indices]
        force=np.linalg.norm(a[:,1:]-b[:,1:],axis=1)/np.linalg.norm(b[:,1:],axis=1)
        energy=np.abs(ae[:,1:]-be[:,1:])/np.maximum(1,np.abs(be[:,1:]))
        report['runs'][name]={'force_frames':len(a),'energy_frames':len(ae),
            'force_relative':force.tolist(),'max_force_relative':float(force.max()),
            'max_energy_relative':float(energy.max()),'energy_relative':energy.tolist()}
        save();print(json.dumps({name:report['runs'][name]}),flush=True)
        if force.max()>2e-5 or energy.max()>2e-5:raise ValueError('Implementation agreement gate failed')
    # Compile the existing native TPR I/O helper; only six output fields may change.
    flags={}
    for line in (BASE/'build/src/gromacs/CMakeFiles/libgromacs.dir/flags.make').read_text().splitlines():
        if ' = ' in line:
            key,value=line.split(' = ',1);flags[key]=shlex.split(value)
    env=environment(build,out,0)
    run(['g++','-std=c++17',*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],build/'fcrn_force_output.cpp',
         '-L'+str(BASE/'build/lib'),'-Wl,-rpath,'+str(build),'-lgromacs','-o',out/'force_input'],env,out,'build-input-helper')
    run([out/'force_input',inputs/'charged.tpr',out/'resident-p6.tpr','resident'],env,out,'prepare-input')
    with (out/'tpr-check.txt').open('w') as stdout, (out/'tpr-check-stderr.txt').open('w') as stderr:
        subprocess.run([str(gmx),'check','-s1',str(inputs/'charged.tpr'),'-s2',str(out/'resident-p6.tpr'),
                        '-tol','0','-abstol','0'],env=env,stdout=stdout,stderr=stderr,check=True,timeout=120)
    allowed=('inputrec->nstxout','inputrec->nstvout','inputrec->nstfout','inputrec->nstenergy','inputrec->nstcalcenergy','inputrec->nstlog')
    diff=differences(out/'tpr-check.txt')
    if not diff or any(not line.startswith(allowed) for line in diff):raise ValueError('Unexpected TPR mutation: '+str(diff[:10]))
    report['tpr_changes']=diff
    md('reject-no-optin',inputs/'charged.tpr',reject='Interpolation orders other than 4.')
    md('reject-p6-grid96',ROOT/'esp-gpu-fcrn/candidate-p6.tpr',reject='Native ESP supports only p4/96 cubed or p6/72 cubed.')
    md('reject-201',out/'resident-p6.tpr',steps=201,reject='Unsupported bounded native ESP configuration')
    p4=old/'resident-forces-p4.tpr'
    a,_=md('p4-new',p4,rerun=inputs/'frames/em.gro')
    b,_=md('p4-old',p4,rerun=inputs/'frames/em.gro',library=old)
    comparison('p4_new_vs_old',a,b,p4)
    a,receipt=md('p6-gpu-update-20',out/'resident-p6.tpr',steps=20)
    if receipt['order']!=6 or receipt['mesh']!=[72]*3 or receipt['device_force_steps']<1 or receipt['force_only_steps']<1:
        raise ValueError('No p6 resident device force-only path exercised')
    report['p6_native_receipt']=receipt;save()
    b,_=md('p6-cpu-rerun',out/'resident-p6.tpr',steps=20,rerun=a/'run.trr',cpu=True)
    comparison('p6_gpu_vs_corrected_cpu',a,b,out/'resident-p6.tpr')
    md('p6-memcheck',inputs/'charged.tpr',rerun=inputs/'frames/em.gro',sanitize=True)
    report['sha256']={str(path):sha(path) for path in (build/'libgromacs.so.11',build/'libspiralesp.so',old/'libgromacs.so.11',old/'libspiralesp.so',out/'resident-p6.tpr',p4)}
    save();print('Lifecycle, regression, rejection and memcheck checks complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage-timing',action='store_true')
    parser.add_argument('--fast-wrap',action='store_true')
    main(parser.parse_args())
