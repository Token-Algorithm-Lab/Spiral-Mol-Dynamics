"""Package the GPU ESP implementation and compact evidence without remote mutation."""
import hashlib
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = set(ROOT.glob('docs/ESP_*.md'))
    files.update(ROOT.glob('patches/esp*.patch'))
    files.update(p for p in (ROOT / 'experiments/esp_cuda').iterdir()
                 if p.is_file() and p.suffix in {'.py', '.cu', '.cuh', '.h', '.cpp'})
    for folder in ('esp_gpu_virial', 'esp_gpu_context', 'esp_gpu_multiframe', 'esp_gpu_md',
                   'esp_gpu_fcrn', 'esp_gpu_native_short', 'esp_gpu_compact_bridge',
                   'esp_gpu_warp_gather', 'esp_gpu_warp_spread', 'esp_gpu_host_timing',
                   'esp_gpu_skip_host_weights_v2', 'esp_gpu_long_benchmark', 'esp_gpu_lean_host',
                   'esp_gpu_resident', 'esp_gpu_resident_solver', 'esp_gpu_native_resident'):
        files.update(p for p in (ROOT / 'evidence' / folder).rglob('*')
                     if p.is_file() and p.suffix in {'.json', '.log', '.stdout', '.py', '.cpp', '.cu', '.cuh', '.h', '.patch', '.gro', '.mdp', '.xvg', '.csv'})
    files.add(Path(__file__).resolve())
    files.add(ROOT / 'scripts/verify_esp_handoff.py')
    files.add(ROOT / 'scripts/verify_esp_lean_long.py')
    files.add(ROOT / 'scripts/inspect_esp_resident_trace.py')
    files.add(ROOT / 'scripts/verify_esp_native_resident.py')
    files.add(ROOT / 'scripts/run_fcrn_gpu_esp_candidate.py')
    files.add(ROOT / 'scripts/audit_fcrn_candidate_artifacts.py')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = ROOT / 'handoff'
    output.mkdir(exist_ok=True)
    archive = output / f'AI-6-ESP-GPU-{stamp}.tar.gz'
    entries = []
    with archive.open('xb') as stream, tarfile.open(fileobj=stream, mode='w:gz') as tar:
        for path in sorted(files):
            data = path.read_bytes()
            name = path.relative_to(ROOT).as_posix()
            entries.append({'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
        data = json.dumps({'created_utc': stamp, 'scope': 'implementation and evidence, not runnable environment',
                           'files': entries}, indent=2).encode() + b'\n'
        info = tarfile.TarInfo('MANIFEST.json')
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with tarfile.open(archive) as tar:
        for entry in entries:
            assert hashlib.sha256(tar.extractfile(entry['path']).read()).hexdigest() == entry['sha256']
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(archive.suffix + '.sha256').write_bytes(f'{digest}  {archive.name}\n'.encode('ascii'))
    print(json.dumps({'archive': str(archive), 'sha256': digest, 'file_count': len(entries),
                      'bytes': archive.stat().st_size, 'verified': True}, indent=2))


if __name__ == '__main__':
    main()
