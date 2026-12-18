#!/usr/bin/env python3
"""Run the first physical gate for the general GPU-pairlist candidate."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import migrate_spiral_md_v1008 as migration


PORT = Path("/home/ubuntu/spiral-esp-audit/spiral-md-gpu-pairlist-port-20261015-v1008-a")
CANDIDATE = PORT / "candidate-build-g"
ROOT = PORT / "canary-9nwy-seed2-a"
TARGET = "9nwy"
SEED = 2


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if ROOT.exists():
        raise RuntimeError(f"canary root already exists: {ROOT}")
    ROOT.mkdir()
    (ROOT / "build").symlink_to(CANDIDATE / "build", target_is_directory=True)
    (ROOT / "gromacs-source").symlink_to(
        migration.RELEASE / "gromacs-source", target_is_directory=True
    )

    mature, raw_write = migration.configure_host()
    host_write = mature.write
    script = Path(__file__).resolve()
    plugin = CANDIDATE / "plugin/libspiralpairlist-general.so"

    def canary_write(path: Path, value: dict):
        if value.get("schema") == "spiral.stable-eval-run/v1":
            value["environment"]["SPIRAL_MD_GPU_FULL_LIST"] = "1"
            value["inputs"].extend(
                [
                    {"path": str(script), "sha256": sha(script)},
                    {"path": str(plugin), "sha256": sha(plugin)},
                ]
            )
        return host_write(path, value)

    mature.write = canary_write
    state = {
        "schema": "spiral.md.general-gpu-pairlist-canary/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": "V100-8",
        "target": TARGET,
        "seed": SEED,
        "production_modified": False,
        "candidate_core_sha256": sha(CANDIDATE / "build/lib/libgromacs.so.11.0.0"),
        "candidate_plugin_sha256": sha(plugin),
    }
    raw_write(ROOT / "contract.json", state)
    try:
        mature.admission()
        result = mature.run_static(ROOT, TARGET, SEED)
        folder = Path(result["report_path"]).parent
        markers = {}
        for arm in ("charged", "zeroq"):
            stderr_path = folder / f"{arm}.stderr"
            text = stderr_path.read_text(errors="replace")
            markers[arm] = {
                "active_count": text.count("Spiral-MD general GPU full list active:"),
                "fallback_count": text.count(
                    "Spiral-MD GPU full list fell back to GROMACS:"
                ),
                "stderr_sha256": sha(stderr_path),
            }
            if markers[arm]["active_count"] != 1 or markers[arm]["fallback_count"] != 0:
                raise RuntimeError(f"GPU full-list marker gate failed for {arm}")
        state["static"] = result
        state["markers"] = markers
        state["status"] = "CANARY_PASS"
        state["completed_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        state["status"] = "FAILED"
        state["error"] = repr(error)
        raise
    finally:
        raw_write(ROOT / "result.json", state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
