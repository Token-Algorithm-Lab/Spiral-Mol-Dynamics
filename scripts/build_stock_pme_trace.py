"""Build an isolated GROMACS stock-PME trace library from existing Ninja objects."""
from pathlib import Path
import shlex
import subprocess


ROOT = Path('/home/ubuntu')
SOURCE = ROOT / 'src/gromacs-2026.3'
BUILD = ROOT / 'build/gromacs-2026.3-cuda'
NINJA = ROOT / 'envs/gromacs-2026-cuda/bin/ninja'
OUT = ROOT / 'pme-stock-trace-20260925-v3'
TRACE_HEADER = ROOT / 'spiral_pme_trace.h'


def replace_once(text, old, new):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f'Expected one source anchor, found {count}: {old!r}')
    return text.replace(old, new, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    source_file = SOURCE / 'src/gromacs/ewald/pme.cpp'
    text = source_file.read_text()
    text = replace_once(text, '#include "pme_spread.h"',
                        '#include "pme_spread.h"\n#include "spiral_pme_trace.h"')
    text = replace_once(text,
        'spread_on_grid(pme, &atc, &gridsRef.grids, bFirst, true, bDoSplines);',
        'spread_on_grid(pme, &atc, &gridsRef.grids, bFirst, true, bDoSplines);\n'
        '        if (gridsRef.isCoulomb) spiralAtoms(pme, atc);')
    spread_stop = 'wallcycle_stop(wcycle, WallCycleCounter::PmeSpread);'
    if spread_stop not in text:
        raise RuntimeError('PME spread timing anchor missing')
    text = text.replace(spread_stop, spread_stop + '\n'
        '        if (gridsRef.isCoulomb) spiralGrid(pme, gridsRef.grids, "rho.txt");', 1)
    fft_forward = ('gmx_parallel_3dfft_execute(pfft_setup, GMX_FFT_REAL_TO_COMPLEX, '
                    'thread, wcycle);')
    if text.count(fft_forward) < 1:
        raise RuntimeError('PME forward FFT anchor missing')
    text = text.replace(fft_forward, fft_forward + '\n'
        '                if (gridsRef.isCoulomb && thread == 0 && spiralTraceEnabled(pme)) {\n'
        '                    auto trace = spiralFile("dc-before-solve.txt");\n'
        '                    trace << cfftgrid[0].re << \' \' << cfftgrid[0].im << \'\\n\';\n'
        '                }', 1)
    fft_inverse = ('gmx_parallel_3dfft_execute(pfft_setup, GMX_FFT_COMPLEX_TO_REAL, '
                    'thread, wcycle);')
    if text.count(fft_inverse) < 1:
        raise RuntimeError('PME inverse FFT anchor missing')
    text = text.replace(fft_inverse, fft_inverse + '\n'
        '                if (gridsRef.isCoulomb && thread == 0) '
        'spiralGrid(pme, gridsRef.grids, "phi.txt");', 1)
    gather_count = 'inc_nrnb(nrnb, eNR_GATHERFBSP, pme->pme_order * pme->pme_order * pme->pme_order * atc.numAtoms());'
    if text.count(gather_count) < 1:
        raise RuntimeError('PME gather accounting anchor missing')
    text = text.replace(gather_count,
        'if (gridsRef.isCoulomb) spiralForces(pme, atc);\n            ' + gather_count, 1)
    traced_source = OUT / 'pme.cpp'
    traced_source.write_text(text)
    (OUT / 'spiral_pme_trace.h').write_bytes(TRACE_HEADER.read_bytes())

    commands = subprocess.check_output([str(NINJA), '-C', str(BUILD), '-t', 'commands'], text=True)
    lines = commands.splitlines()
    source_suffix = 'src/gromacs/ewald/pme.cpp'
    compile_line = next(line for line in lines if source_suffix in line and ' -c ' in line)
    compile_args = shlex.split(compile_line)
    obj = OUT / 'pme.cpp.o'
    for flag, value in (('-o', str(obj)), ('-MF', str(OUT / 'pme.cpp.o.d')),
                        ('-MT', str(obj))):
        compile_args[compile_args.index(flag) + 1] = value
    compile_args[compile_args.index('-c') + 1] = str(traced_source)
    compile_args.extend([f'-I{OUT}', f'-I{source_file.parent}'])
    subprocess.run(compile_args, cwd=BUILD, check=True, timeout=300)

    link_line = next(line for line in lines if '-Wl,-soname,libgromacs.so.11' in line)
    link_args = shlex.split(link_line)
    link_args = link_args[link_args.index('/usr/bin/g++'):]
    if '&&' in link_args:
        link_args = link_args[:link_args.index('&&')]
    link_args[link_args.index('-o') + 1] = str(OUT / 'libgromacs.so.11')
    target_obj = 'src/gromacs/CMakeFiles/libgromacs.dir/ewald/pme.cpp.o'
    count = link_args.count(target_obj)
    if count != 1:
        raise RuntimeError(f'Expected one stock PME object in link line, found {count}')
    link_args[link_args.index(target_obj)] = str(obj)
    subprocess.run(link_args, cwd=BUILD, check=True, timeout=300)
    print(f'Built isolated diagnostic library: {OUT / "libgromacs.so.11"}')


if __name__ == '__main__':
    main()
