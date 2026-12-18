"""Package compact evidence for the demand-driven native ESP experiment."""
from pathlib import Path
import tarfile

ROOT = Path('/home/ubuntu/spiral-esp-audit/esp-native-resident-lazy-scalars-20260924')
files = [
    'results-lazy-v2/report.json',
    'benchmark-lazy-scalars/report.json',
    'benchmark-matched-pme/report.json',
    'reciprocal.cu', 'resident_solver_impl.cuh', 'resident_solver.h',
    'native_resident_hooks.h', 'build_native_resident.py',
    'benchmark_native_resident_lazy.py', 'benchmark_native_pme_matched.py',
    'test_native_resident.py', 'pme_gpu.cpp.patch', 'pme.cpp.patch',
]
for run in ('native-cpu-update-1', 'native-gpu-update-1', 'native-gpu-update-20',
            'native-memcheck', 'reject-201', 'reject-order6'):
    for name in ('run.log', 'stdout.log', 'native-2.json', 'native-21.json'):
        files.append(f'results-lazy-v2/{run}/{name}')
for group, variants in (('benchmark-lazy-scalars', ('old', 'new')),
                        ('benchmark-matched-pme', ('pme', 'esp'))):
    for variant in variants:
        for pair in range(5):
            for name in ('stdout.log', 'run.log', 'native-201.json', 'ldd.log', 'command.json'):
                files.append(f'{group}/{variant}-{pair}/{name}')

with tarfile.open(ROOT / 'lazy-scalar-evidence.tar.gz', 'w:gz') as archive:
    for relative in files:
        path = ROOT / relative
        if path.is_file():
            archive.add(path, arcname=relative)
