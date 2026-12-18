"""Build isolated ESP reciprocal solve with h normalization set to unity."""
import hashlib
from pathlib import Path
import shlex
import subprocess


ROOT = Path('/home/ubuntu/spiral-esp-audit')
SOURCE = ROOT / 'author-filtered/src/gromacs/ewald/pme_solve.cpp'
BUILD = ROOT / 'build-cpu'
TRACE_BUILD = ROOT / 'fcrn-grid-diagnostics-20260924/cpu-corrected'
OUT = ROOT / 'fcrn-reciprocal-scale-h1-20260925'


def main():
    original_text = SOURCE.read_text()
    anchor = 'hx = hy = hz = pme.pme_order/2.0;'
    if original_text.count(anchor) != 1:
        raise RuntimeError('Expected one ESP h-scale assignment')
    OUT.mkdir(parents=True, exist_ok=False)
    variant = OUT / 'pme_solve.cpp'
    variant.write_text(original_text.replace(anchor, 'hx = hy = hz = 1.0;', 1))

    values = {}
    flags_file = BUILD / 'src/gromacs/CMakeFiles/libgromacs.dir/flags.make'
    for line in flags_file.read_text().splitlines():
        for key in ('CXX_DEFINES', 'CXX_INCLUDES', 'CXX_FLAGS'):
            if line.startswith(key + ' = '):
                values[key] = shlex.split(line.split(' = ', 1)[1])
    if len(values) != 3:
        raise RuntimeError('Could not parse compiler flags')
    obj = OUT / 'pme_solve.cpp.o'
    cmd = ['/usr/bin/c++', *values['CXX_DEFINES'], *values['CXX_INCLUDES'],
           *values['CXX_FLAGS'], f'-I{SOURCE.parent}', '-MD', '-MT', str(obj),
           '-MF', str(OUT / 'pme_solve.cpp.o.d'), '-o', str(obj), '-c', str(variant)]
    subprocess.run(cmd, cwd=BUILD / 'src/gromacs', check=True, timeout=600)

    original_object = str(TRACE_BUILD / 'pme_solve.cpp.o')
    response_text = (TRACE_BUILD / 'trace-objects.rsp').read_text()
    if response_text.count(original_object) != 1:
        raise RuntimeError('Expected one trace-library PME solve object')
    (OUT / 'objects.rsp').write_text(response_text.replace(original_object, str(obj), 1))
    link = shlex.split((BUILD / 'src/gromacs/CMakeFiles/libgromacs.dir/link.txt').read_text())
    response_arg = '@CMakeFiles/libgromacs.dir/objects1.rsp'
    if response_arg not in link:
        raise RuntimeError('Library response-file link anchor changed')
    link[link.index(response_arg)] = '@' + str(OUT / 'objects.rsp')
    link[link.index('-o') + 1] = str(OUT / 'libgromacs.so.11.0.0')
    subprocess.run(link, cwd=BUILD / 'src/gromacs', check=True, timeout=600)
    (OUT / 'libgromacs.so.11').symlink_to('libgromacs.so.11.0.0')
    (OUT / 'variant-metadata.txt').write_text(
        f'source_sha256={hashlib.sha256(SOURCE.read_bytes()).hexdigest()}\n'
        f'variant_sha256={hashlib.sha256(variant.read_bytes()).hexdigest()}\n'
        'change=hx=hy=hz=1 instead of pme_order/2; all other PME solve source unchanged\n')
    print(f'Built isolated h=1 scale variant: {OUT / "libgromacs.so.11"}')


if __name__ == '__main__':
    main()
