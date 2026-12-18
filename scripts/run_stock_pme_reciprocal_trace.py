"""Trace stock GROMACS PME reciprocal force on the frozen FcRn frame."""
import argparse
import hashlib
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
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    trace_lib = args.trace_lib.resolve()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', GMX_MAXBACKUP='-1',
               LD_LIBRARY_PATH=str(trace_lib) + ':' + str(args.gmx_libs) + ':' +
                   os.environ.get('LD_LIBRARY_PATH', ''),
               GMXLIB=str(args.gmx_top))
    base = parse_mdp(source / 'nvt_50k.mdp')
    for state, topology in (('charged', source / 'topol.top'), ('neutral', neutral)):
        folder = out / state
        folder.mkdir()
        trace = folder / 'trace'
        trace.mkdir()
        env_state = dict(env, SPIRAL_PME_TRACE_DIR=str(trace))
        mdp = folder / 'input.mdp'
        write_mdp(mdp, base, 6, 0.12, 1e-5)
        with mdp.open('a') as stream:
            stream.write('fourier-nx = 96\nfourier-ny = 96\nfourier-nz = 96\n')
        tpr = folder / 'input.tpr'
        call([args.gmx, 'grompp', '-f', mdp, '-c', source / 'em.gro', '-p', topology,
              '-o', tpr, '-po', folder / 'resolved.mdp'] +
             (['-pp', folder / 'expanded.top'] if state == 'charged' else ['-maxwarn', '1']),
             env, folder / 'grompp.log')
        if state == 'neutral':
            log = (folder / 'grompp.log').read_text()
            if ('System has non-zero total charge' in log or log.count('WARNING ') != 1
                    or 'system without' not in log.lower() or 'charges.' not in log):
                raise RuntimeError('Neutral PME topology failed the zero-charge gate')
        prefix = folder / 'run'
        call([args.gmx, 'mdrun', '-s', tpr, '-deffnm', prefix, '-rerun', source / 'em.gro',
              '-ntmpi', '1', '-ntomp', '1', '-nb', 'cpu', '-pme', 'cpu',
              '-bonded', 'cpu', '-update', 'cpu', '-pin', 'off', '-notunepme'],
             env_state, folder / 'mdrun.log')
        call([args.gmx, 'traj', '-s', tpr, '-f', prefix.with_suffix('.trr'),
              '-of', folder / 'total-forces.xvg', '-fp'], env, folder / 'traj.log', 'System\n')
        required = ('atoms.txt', 'forces-after.txt', 'rho.txt', 'phi.txt')
        if any(not (trace / filename).is_file() for filename in required):
            raise RuntimeError(f'Missing trace output for {state}')
        print(f'COMPLETE {state}', flush=True)

    report = {
        'scope': 'stock GROMACS 2026.3 CPU PME; p6, 96^3; frozen FcRn frame',
        'source_sha256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                          for name in ('nvt_50k.mdp', 'em.gro', 'topol.top')},
        'trace_library_sha256': hashlib.sha256((trace_lib / 'libgromacs.so.11').read_bytes()).hexdigest(),
        'parameters': {'pme_order': 6, 'grid': [96, 96, 96], 'ewald_rtol': 1e-5,
                       'rcoulomb_nm': 1.0},
        'cuda_visible_devices': '',
    }
    (out / 'run-metadata.json').write_text(__import__('json').dumps(report, indent=2) + '\n')
    print(__import__('json').dumps(report, indent=2))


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
