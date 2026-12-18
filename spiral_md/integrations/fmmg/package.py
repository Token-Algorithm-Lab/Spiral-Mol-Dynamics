"""Build a reproducible-layout Skill and gateway-extension archive."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for directory in (root / "integrations/fmmg", root / "skills/spiral-md"):
            for path in sorted(directory.rglob("*")):
                if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                    continue
                name = path.relative_to(root).as_posix()
                data = path.read_bytes()
                archive.writestr(name, data)
                records.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        archive.writestr("package-manifest.json", json.dumps({
            "schema": "spiral.md.mcp-package.v1", "files": records,
            "scope": "Skill and gateway adapter; no engine binary or automatic production deployment"
        }, indent=2) + "\n")
    print(json.dumps({"archive": str(output), "files": len(records),
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
