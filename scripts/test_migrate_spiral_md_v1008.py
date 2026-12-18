import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('migration', Path(__file__).with_name('migrate_spiral_md_v1008.py'))
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)


class MigrationTests(unittest.TestCase):
    def test_wrapper_preserves_supported_native_limit(self):
        import sys
        module = types.SimpleNamespace(write=lambda path, value: value,
                                       load=lambda name, path: None,
                                       runtime_check=lambda *args: None)
        with patch.dict(sys.modules, {'mature_config': module}), patch.object(sys, 'path', sys.path.copy()), \
                patch.dict(subject.os.environ, {}, clear=False):
            configured, _ = subject.configure_host()
            for steps, limit in (('1', None), ('10000', '50000')):
                env = {'SPIRAL_GPU_SHORT_HERMITE': '1'}
                if limit:
                    env['SPIRAL_GPU_BENCHMARK_STEPS'] = limit
                result = configured.write(None, {'schema': 'spiral.stable-eval-run/v1',
                    'environment': env, 'command': ['taskset', '-c', '20', 'gmx', '-nsteps', steps]})
                self.assertEqual(result['command'][2], '0')
                self.assertEqual(result['environment'].get('SPIRAL_GPU_BENCHMARK_STEPS'), limit)

    def test_different_existing_file_is_not_modified(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            incoming = home / 'migration/incoming'
            incoming.mkdir(parents=True)
            payload = incoming / 'payload.tgz'
            payload.write_bytes(b'placeholder, rejected before extraction')
            collision = home / 'existing.bin'
            collision.write_bytes(b'keep this existing content')
            manifest = {'existing.bin': {'type': 'file', 'sha256': '0' * 64, 'bytes': 8}}
            (incoming / 'manifest.json').write_text(json.dumps(manifest))
            (incoming / 'package.json').write_text(json.dumps({
                'archive_sha256': subject.sha(payload),
                'manifest_sha256': subject.sha(incoming / 'manifest.json')}))
            with patch.object(subject, 'HOME', home), patch.object(subject, 'MIGRATION', home / 'migration'):
                with self.assertRaisesRegex(RuntimeError, 'Existing host file differs'):
                    subject.install()
            self.assertEqual(collision.read_bytes(), b'keep this existing content')

    def test_hash_matches_only_expected_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'payload'
            path.write_bytes(b'original')
            info = {'type': 'file', 'sha256': subject.sha(path)}
            self.assertTrue(subject.matches(path, info))
            path.write_bytes(b'changed')
            self.assertFalse(subject.matches(path, info))


if __name__ == '__main__':
    unittest.main()
