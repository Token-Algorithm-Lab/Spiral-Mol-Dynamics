"""Re-run ESP reciprocal trace on the exact frozen FcRn input frame."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from scan_fcrn_esp_accuracy import parse_mdp, write_mdp


def call(command, env, log, input_text=None):
    with log.open('w') as stream:
        subprocess.run([str(item) for item in command], env=env, input=input_text,
                       text=True, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=1800)


def main(args):
    source = args.source.resolve()
    neutral = args.neutral_top.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', GMX_MAXBACKUP='-1',
               LD_LIBRARY_PATH=str(args.trace_lib) + ':' + str(args.gmx_libs) + ':' +
                   os.environ.get('LD_LIBRARY_PATH', ''),
               GMXLIB=str(args.gmx_top))
    base = parse_mdp(source / 'nvt_50k.mdp')
    for state, topology in (('charged', source / 'topol.top'), ('neutral', neutral)):
        folder = output / state
        folder.mkdir()
        trace_dir = folder / 'trace'
        trace_dir.mkdir()
        mdp = folder / 'input.mdp'
        write_mdp(mdp, base, 6, 0.12, 1e-5)
        with mdp.open('a') as stream:
            stream.write('fourier-nx = 96\nfourier-ny = 96\nfourier-nz = 96\n')
        tpr = folder / 'input.tpr'
        command = [args.gmx, 'grompp', '-f', mdp, '-c', source / 'em.gro', '-p', topology,
                   '-o', tpr, '-po', folder / 'resolved.mdp']
        command += ['-pp', folder / 'expanded.top'] if state == 'charged' else ['-maxwarn', '1']
        call(command, env, folder / 'grompp.log')
        if state == 'neutral':
            log = (folder / 'grompp.log').read_text()
            if ('System has non-zero total charge' in log or log.count('WARNING ') != 1
                    or 'system without' not in log.lower() or 'charges.' not in log):
                raise RuntimeError('Neutral ESP topology failed zero-charge gate')
        env_trace = dict(env, SPIRAL_PME_TRACE_DIR=str(trace_dir))
        prefix = folder / 'run'
        call([args.gmx, 'mdrun', '-s', tpr, '-deffnm', prefix, '-rerun', source / 'em.gro',
              '-ntmpi', '1', '-ntomp', '1', '-nb', 'cpu', '-pme', 'cpu',
              '-bonded', 'cpu', '-update', 'cpu', '-pin', 'off', '-notunepme'],
             env_trace, folder / 'mdrun.log')
        call([args.gmx, 'traj', '-s', tpr, '-f', prefix.with_suffix('.trr'),
              '-of', folder / 'total-forces.xvg', '-fp'], env, folder / 'traj.log', 'System\n')
        for name in ('atoms.txt', 'forces-after.txt', 'rho.txt', 'phi.txt'):
            if not (trace_dir / name).is_file():
                raise RuntimeError(f'Missing ESP trace output: {state}/{name}')
        print(f'COMPLETE {state}', flush=True)
    report = {
        'scope': 'ESP CPU reciprocal trace on corrected frozen FcRn input; p6, 96^3',
        'input_sha256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                         for name in ('em.gro', 'topol.top', 'nvt_50k.mdp')},
        'parameters': {'pme_order': 6, 'grid': [96, 96, 96], 'ewald_rtol': 1e-5,
                       'rcoulomb_nm': 1.0},
    }
    (output / 'run-metadata.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--neutral-top', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trace-lib', type=Path, required=True)
    parser.add_argument('--gmx', type=Path, required=True)
    parser.add_argument('--gmx-libs', type=Path, required=True)
    parser.add_argument('--gmx-top', type=Path, required=True)
    main(parser.parse_args())
