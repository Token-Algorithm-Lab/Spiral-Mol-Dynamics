"""Create a curated, path-redacted Spiral-MD research-preview source archive."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
VERSION = "v0.1.0-rc1"
SUMMARY_NAMES = (
    "gmx2026p3-five-target-deferred-summary.json",
    "gmx2026p3-five-target-long50k-summary.json",
    "release-rebuild-summary.json",
)
BUILD_SUMMARY_NAMES = ("release-package-rebuild-20261011.json",)
FORBIDDEN = re.compile(
    rb"/home/|ubuntu@|C:\\Users\\|222\.92\.|ghp_[A-Za-z0-9]{20,}|"
    rb"github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def redact(value):
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()
                if key not in {"path", "report_path"}}
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory for the public release candidate")
    args = parser.parse_args()
    subprocess.run([sys.executable, str(ROOT / "tools/check_release.py")], check=True)

    output = args.output.resolve()
    archive = output.parent / f"{output.name}.zip"
    if output.exists() or archive.exists():
        raise FileExistsError("Release directory or zip already exists; choose a new output")
    output.mkdir(parents=True)

    for folder in ("source", "patches", "licenses"):
        shutil.copytree(ROOT / folder, output / folder)
    copy_file(ROOT / "licenses/GROMACS-ESP-COPYING", output / "COPYING")
    for name in ("build.py", "build_2026p3.py", "verify_release.py"):
        copy_file(ROOT / "tools" / name, output / "tools" / name)
    for path in (ROOT / "public").glob("*.md"):
        copy_file(path, output / path.name)
    for name in SUMMARY_NAMES:
        original = ROOT / "evidence/throughput" / name
        record = redact(json.loads(original.read_text(encoding="utf-8")))
        record["public_redaction"] = {
            "removed_fields": ["path", "report_path"],
            "original_summary_sha256": sha256(original),
        }
        destination = output / "evidence/throughput" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
    for name in BUILD_SUMMARY_NAMES:
        copy_file(ROOT / "evidence/build" / name, output / "evidence/build" / name)

    files = sorted(path for path in output.rglob("*") if path.is_file())
    for path in files:
        if FORBIDDEN.search(path.read_bytes()):
            raise RuntimeError(f"Private endpoint or credential-like text in {path}")
    manifest = {
        "asset": "Spiral-MD GROMACS-derived research preview",
        "version": VERSION,
        "upstream_repository": "https://github.com/lu1and10/Ewald-Splitting-with-Prolates",
        "upstream_commit": "3a14fbb441cf06d7af50e03a6d9eb424915b7aff",
        "files": {path.relative_to(output).as_posix(): sha256(path) for path in files},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    subprocess.run([sys.executable, str(output / "tools/verify_release.py")], check=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(path for path in output.rglob("*") if path.is_file()):
            bundle.write(path, arcname=f"spiral-md-{VERSION}/{path.relative_to(output).as_posix()}")
    print(json.dumps({"directory": str(output), "archive": str(archive),
                      "archive_sha256": sha256(archive), "files": len(files) + 1}, indent=2))


if __name__ == "__main__":
    main()
