"""Verify every manifest member in an extracted ESP handoff."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
manifest = json.loads((root / 'MANIFEST.json').read_text())
for entry in manifest['files']:
    path = (root / entry['path']).resolve()
    if root not in path.parents:
        raise RuntimeError('Manifest path outside bundle')
    data = path.read_bytes()
    if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
        raise RuntimeError('Hash mismatch: ' + entry['path'])
print(json.dumps({'verified': True, 'files': len(manifest['files']), 'directory': str(root)}))
