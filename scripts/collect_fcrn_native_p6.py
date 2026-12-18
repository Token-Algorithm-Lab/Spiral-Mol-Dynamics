"""Freeze native p6 GPU validation receipts and compact evidence."""
import argparse
import json
from pathlib import Path
import subprocess
import tarfile

from validate_fcrn_native_p6 import run
from validate_fcrn_esp_force_gate import sha


def main(build,out):
    out.mkdir(parents=True,exist_ok=False)
    validation=json.loads((build/'validation/report.json').read_text())
    lifecycle=json.loads((build/'lifecycle-v2/report.json').read_text())
    memory=json.loads((build/'memory-20/report.json').read_text())
    if not all(v['passed'] for v in validation['frames'].values()) or len(validation['frames'])!=3:
        raise ValueError('Incomplete frozen-frame acceptance')
    if not lifecycle['memcheck_passed'] or not memory['passed'] or len(lifecycle['guards'])!=3:
        raise ValueError('Incomplete lifecycle acceptance')
    for path,digest in validation['sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Validated engine changed')
    for name in ('libgromacs.so.11','libspiralesp.so'):
        path=str(build/name)
        if lifecycle['sha256'][path]!=validation['sha256'][path]:raise ValueError('Lifecycle engine mismatch')
    run(['g++','-std=c++17','-O2',build/'test_native_resident_config.cpp','-o',out/'test_config'],None,out,'compile-config-test')
    unit=run([out/'test_config'],None,out,'config-test')
    force_groups=next(iter(validation['frames'].values()))['force']['groups']
    report={'scope':'p6/72 native GPU ESP implementation gate, not a throughput or production certification',
        'frozen_frames_passed':3,'maximum_force_relative_l2':{
            group:max(v['force']['groups'][group]['relative_l2'] for v in validation['frames'].values()) for group in force_groups},
        'maximum_energy_relative':max(v['energy']['relative_difference'] for v in validation['frames'].values()),
        'maximum_virial_relative_frobenius':max(v['virial']['relative_frobenius'] for v in validation['frames'].values()),
        'lifecycle_runs':lifecycle['runs'],'device_path_counts':lifecycle['p6_native_receipt'],
        'negative_tests':lifecycle['guards'],'memcheck_20_passed':memory['passed'],'config_test':unit.strip(),
        'sha256':validation['sha256'],'report_sha256':{str(p):sha(p) for p in
            (build/'validation/report.json',build/'lifecycle-v2/report.json',build/'memory-20/report.json',build/'inputs/manifest.json')},
        'remaining':['Matched-error stock GPU PME configuration selection and paired whole-step timing',
                     'Energy-strain finite differences and longer dynamical validation',
                     'No NPT, FEP, multi-rank, triclinic box or GPU graph support claimed']}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    old=build.parent/'esp-native-resident-p6-20260925'
    files=[p for p in build.rglob('*') if p.is_file() and out not in p.parents and '__pycache__' not in p.parts]
    files += [p for p in old.rglob('*') if p.is_file() and p.suffix in ('.json','.log','.patch','.py','.h','.cuh')
              and 'inputs' not in p.parts and '__pycache__' not in p.parts]
    manifest={str(p):{'sha256':sha(p),'bytes':p.stat().st_size} for p in files}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=out/'compact.tar.gz'
    with tarfile.open(archive,'x:gz') as tar:
        for p in [out/'report.json',out/'manifest.json',out/'config-test.log',out/'compile-config-test.log',*files]:
            if p.suffix in ('.json','.log','.txt','.patch','.h','.cuh','.cu','.cpp','.py','.rsp','.debug') or p.name=='energy.xvg':
                tar.add(p,arcname=str(p.relative_to(build.parent)))
    print(json.dumps({'force_max':report['maximum_force_relative_l2'],
        'energy_max':report['maximum_energy_relative'],'virial_max':report['maximum_virial_relative_frobenius'],
        'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();main(args.build.resolve(),args.output.resolve())
