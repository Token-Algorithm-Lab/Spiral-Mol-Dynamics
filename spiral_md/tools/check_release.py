"""Freeze or verify SHA-256 hashes for the portable Spiral-MD source asset."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
INCLUDED = ("source", "patches", "licenses", "tools", "evidence", "public")
DOCUMENTS = ("README.md", "MANUAL_ZH.md", "PROVENANCE_ZH.md", "RESEARCH_ROADMAP_ZH.md")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory():
    files = {
        path.relative_to(ROOT).as_posix(): digest(path)
        for folder in INCLUDED
        for path in sorted((ROOT / folder).rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }
    files.update({name: digest(ROOT / name) for name in DOCUMENTS})
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Create a new frozen manifest")
    mode.add_argument("--update", action="store_true", help="Explicitly refresh an existing manifest")
    args = parser.parse_args()
    path = ROOT / "manifest.json"
    current = inventory()
    if args.write or args.update:
        if args.write and path.exists():
            parser.error("manifest.json already exists; do not silently replace a release")
        if args.update and not path.exists():
            parser.error("manifest.json is missing; use --write for a new release")
        manifest = {
            "asset": "Spiral-MD accuracy-first GROMACS-ESP research prototype",
            "upstream_repository": "https://github.com/lu1and10/Ewald-Splitting-with-Prolates",
            "upstream_commit": "3a14fbb441cf06d7af50e03a6d9eb424915b7aff",
            "files": current,
        }
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Frozen {len(current)} files in {path}")
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = manifest["files"]
    missing = sorted(set(expected) - set(current))
    added = sorted(set(current) - set(expected))
    changed = sorted(name for name in expected.keys() & current.keys()
                     if expected[name] != current[name])
    if missing or added or changed:
        print(json.dumps({"missing": missing, "added": added, "changed": changed}, indent=2))
        sys.exit(1)
    print(f"OK: {len(current)} release files match manifest")


if __name__ == "__main__":
    main()
