"""One-coordinate total-force check against progressively tighter PME references."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path('/home/ubuntu/spiral-esp-audit')
ESP = ROOT / 'build-cpu/bin/gmx'
PME_ROOT = Path('/home/ubuntu/spiral-fcrn-profile-20260923')
PME = PME_ROOT / 'opt/gromacs-2026.3-cuda/bin/gmx'


def run(args, log, env, stdin=None):
    with log.open('w') as output:
        subprocess.run([str(a) for a in args], input=stdin, text=True, env=env,
                       stdout=output, stderr=subprocess.STDOUT, check=True)


def force(path):
    rows = [line for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith(('#', '@'))]
    if len(rows) != 1:
        raise ValueError('Expected a single rerun frame')
    values = [float(x) for x in rows[0].split()[1:]]
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError('Invalid force output')
    return values


def relative(a, b):
    if len(a) != len(b):
        raise ValueError('Force dimension mismatch')
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)) / sum(y*y for y in b))


def main(directory):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4')
    env['LD_LIBRARY_PATH'] = str(PME_ROOT/'envs/gromacs-2026-cuda/lib') + ':' + env.get('LD_LIBRARY_PATH', '')
    env['GMXLIB'] = str(ROOT/'author-filtered/share/top')
    settings = {}
    for line in (directory/'water.mdp').read_text().splitlines():
        if '=' in line:
            key, value = line.split('=',1)
            settings[key.strip()] = value.strip()
    settings['nsteps'] = '0'
    settings['gen-vel'] = 'no'
    settings['nstfout'] = '1'
    for name, binary, extra in (
        ('esp_static', ESP, {}),
        ('esp_strict', ESP, {'ewald-rtol':'1e-5', 'pme-order':'6'}),
        ('pme_ref', PME, {'ewald-rtol':'1e-8', 'pme-order':'6', 'fourierspacing':'0.06'}),
        ('pme_tighter', PME, {'ewald-rtol':'1e-10', 'pme-order':'6', 'fourierspacing':'0.04'}),
        ('pme_finest', PME, {'ewald-rtol':'1e-10', 'pme-order':'8', 'fourierspacing':'0.025'}),
    ):
        prefix = directory/name
        params = dict(settings, **extra)
        prefix.with_suffix('.mdp').write_text(''.join(f'{k} = {v}\n' for k,v in params.items()))
        run([binary,'grompp','-f',prefix.with_suffix('.mdp'),'-c',directory/'water.gro',
             '-p',directory/'water.top','-o',prefix.with_suffix('.tpr')],
            directory/f'{name}-grompp.log',env)
        run([binary,'mdrun','-s',prefix.with_suffix('.tpr'),'-deffnm',prefix,
             '-rerun',directory/'water.gro','-ntmpi','1','-ntomp','4','-nb','cpu','-pme','cpu',
             '-bonded','cpu','-pin','off','-notunepme'],directory/f'{name}.stdout',env)
        run([binary,'traj','-s',prefix.with_suffix('.tpr'),'-f',prefix.with_suffix('.trr'),
             '-of',directory/f'{name}-forces.xvg','-fp'], directory/f'{name}-forces.log',env,'System\n')
    esp = force(directory/'esp_static-forces.xvg')
    ref = force(directory/'pme_ref-forces.xvg')
    tight = force(directory/'pme_tighter-forces.xvg')
    finest = force(directory/'pme_finest-forces.xvg')
    strict = force(directory/'esp_strict-forces.xvg')
    result = {'scope':'single water configuration; TOTAL forces, not isolated electrostatics',
              'pme_reference_relative_difference':relative(ref,tight),
              'esp_total_force_relative_difference':relative(esp,tight),
              'pme_tighter_to_finest_relative_difference':relative(tight,finest),
              'esp_to_finest_total_force_relative_difference':relative(esp,finest),
              'esp_strict_to_finest_total_force_relative_difference':relative(strict,finest),
              'full_force_accuracy_validated':False}
    (directory/'static-force-check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    main(parser.parse_args().directory.resolve())
