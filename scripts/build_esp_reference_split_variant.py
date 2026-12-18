"""Build an isolated scalar ESP PME solve using the analytic split evaluator."""
import hashlib
from pathlib import Path
import shlex
import subprocess


ROOT = Path('/home/ubuntu/spiral-esp-audit')
SOURCE = ROOT / 'author-filtered'
BUILD = ROOT / 'build-cpu'
OUT = ROOT / 'fcrn-reciprocal-reference-20260925-v5'
TRACE_BUILD = ROOT / 'fcrn-grid-diagnostics-20260924/cpu-corrected'


def make_variant():
    source = SOURCE / 'src/gromacs/ewald/pme_solve.cpp'
    text = source.read_text()
    if text.count('#if GMX_SIMD_HAVE_REAL') != 1:
        raise RuntimeError('SIMD guard anchor changed')
    text = text.replace('#if GMX_SIMD_HAVE_REAL', '#if 0', 1)
    branch = 'else if (true){\n            calc_exponentials_pswf_with_der('
    if text.count(branch) != 1:
        raise RuntimeError('Coulomb polynomial evaluator anchor changed')
    text = text.replace(branch,
        'else if (false){\n            calc_exponentials_pswf_q_with_der_ref(', 1)
    scalar_eval = ('else r[kx] = 0.5 * cheb_eval(pme.pswf_split_fun_fourier.size(), '
                   'pme.pswf_split_fun_fourier.data(), arg);')
    if text.count(scalar_eval) != 1:
        raise RuntimeError('Scalar fallback evaluator anchor changed')
    text = text.replace(scalar_eval,
        'else {\n'
        '            std::vector<double> coeff(pme.pswf_split_fun_fourier.begin(), '
        'pme.pswf_split_fun_fourier.end());\n'
        '            r[kx] = 0.5 * cheb_eval(coeff.size(), coeff.data(), arg);\n'
        '        }', 1)
    text = text.replace('#include <cmath>', '#include <cmath>\n#include <vector>', 1)
    if 'calc_exponentials_pswf_q_with_der_ref(' not in text:
        raise RuntimeError('Analytic reference evaluator missing')
    OUT.mkdir(parents=True, exist_ok=False)
    variant = OUT / 'pme_solve.cpp'
    variant.write_text(text)
    return source, variant, hashlib.sha256(source.read_bytes()).hexdigest(), hashlib.sha256(variant.read_bytes()).hexdigest()


def make_flags():
    flags_file = BUILD / 'src/gromacs/CMakeFiles/libgromacs.dir/flags.make'
    values = {}
    for line in flags_file.read_text().splitlines():
        for key in ('CXX_DEFINES', 'CXX_INCLUDES', 'CXX_FLAGS'):
            if line.startswith(key + ' = '):
                values[key] = shlex.split(line.split(' = ', 1)[1])
    if len(values) != 3:
        raise RuntimeError('Could not parse compile flags')
    return values['CXX_DEFINES'] + values['CXX_INCLUDES'] + values['CXX_FLAGS']


def main():
    source, variant, source_sha, variant_sha = make_variant()
    obj = OUT / 'pme_solve.cpp.o'
    dep = OUT / 'pme_solve.cpp.o.d'
    cmd = ['/usr/bin/c++', *make_flags(), f'-I{source.parent}', '-MD', '-MT', str(obj), '-MF', str(dep),
           '-o', str(obj), '-c', str(variant)]
    subprocess.run(cmd, cwd=BUILD / 'src/gromacs', check=True, timeout=600)

    link_file = BUILD / 'src/gromacs/CMakeFiles/libgromacs.dir/link.txt'
    link = shlex.split(link_file.read_text())
    original = str(TRACE_BUILD / 'pme_solve.cpp.o')
    response = TRACE_BUILD / 'trace-objects.rsp'
    response_text = response.read_text()
    if response_text.count(original) != 1:
        raise RuntimeError('Expected exactly one PME solve object in library link')
    (OUT / 'objects.rsp').write_text(response_text.replace(original, str(obj), 1))
    link[link.index('-o') + 1] = str(OUT / 'libgromacs.so.11.0.0')
    response_arg = '@CMakeFiles/libgromacs.dir/objects1.rsp'
    if response_arg not in link:
        raise RuntimeError('Library response-file link anchor changed')
    link[link.index(response_arg)] = '@' + str(OUT / 'objects.rsp')
    subprocess.run(link, cwd=BUILD / 'src/gromacs', check=True, timeout=600)
    (OUT / 'libgromacs.so.11').symlink_to('libgromacs.so.11.0.0')
    (OUT / 'variant-metadata.txt').write_text(
        f'source={source}\nsource_sha256={source_sha}\nvariant_sha256={variant_sha}\n'
        'change=scalar Coulomb solve; analytic PSWF Fourier split evaluator; other source unchanged\n')
    print(f'Built isolated reference-split library: {OUT / "libgromacs.so.11"}')


if __name__ == '__main__':
    main()
