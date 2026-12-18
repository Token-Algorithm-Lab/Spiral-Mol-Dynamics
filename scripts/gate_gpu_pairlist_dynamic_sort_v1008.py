#!/usr/bin/env python3
"""Run the five-target physical gate for the dynamic-width sort candidate."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import migrate_spiral_md_v1008 as migration


PORT = Path("/home/ubuntu/spiral-esp-audit/spiral-md-pairlist-dynamic-sort-release-20261015-v1008-a")
CANDIDATE = PORT / "candidate-build-dynamic-sort-release-a"
ROOT = PORT / "five-target-static-b"
TARGETS = ("3ptb", "1s3v", "1of6", "1hsg", "9nwy")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if ROOT.exists():
        raise RuntimeError(f"gate root already exists: {ROOT}")
    ROOT.mkdir()
    (ROOT / "build").symlink_to(CANDIDATE / "build", target_is_directory=True)
    (ROOT / "gromacs-source").symlink_to(
        migration.RELEASE / "gromacs-source", target_is_directory=True
    )

    mature, raw_write = migration.configure_host()
    host_write = mature.write
    script = Path(__file__).resolve()
    plugin = CANDIDATE / "plugin/libspiralpairlist-general.so"

    def gate_write(path: Path, value: dict):
        if value.get("schema") == "spiral.stable-eval-run/v1":
            value["environment"]["SPIRAL_MD_GPU_FULL_LIST"] = "1"
            value["inputs"].extend(
                [
                    {"path": str(script), "sha256": sha(script)},
                    {"path": str(plugin), "sha256": sha(plugin)},
                ]
            )
        return host_write(path, value)

    mature.write = gate_write
    state = {
        "schema": "spiral.md.general-gpu-pairlist-five-target/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": "V100-8",
        "targets": list(TARGETS),
        "seeds": [1, 2, 3],
        "production_modified": False,
        "candidate_core_sha256": sha(CANDIDATE / "build/lib/libgromacs.so.11.0.0"),
        "candidate_plugin_sha256": sha(plugin),
        "static": [],
    }
    raw_write(ROOT / "contract.json", state)
    try:
        for target in TARGETS:
            for seed in (1, 2, 3):
                mature.admission()
                result = mature.run_static(ROOT, target, seed)
                folder = Path(result["report_path"]).parent
                markers = {}
                for arm in ("charged", "zeroq"):
                    stderr_path = folder / f"{arm}.stderr"
                    text = stderr_path.read_text(errors="replace")
                    markers[arm] = {
                        "active_count": text.count(
                            "Spiral-MD general GPU full list active:"
                        ),
                        "fallback_count": text.count(
                            "Spiral-MD GPU full list fell back to GROMACS:"
                        ),
                        "stderr_sha256": sha(stderr_path),
                    }
                    if (
                        markers[arm]["active_count"] != 1
                        or markers[arm]["fallback_count"] != 0
                    ):
                        raise RuntimeError(
                            f"GPU full-list marker gate failed for {target} seed{seed} {arm}"
                        )
                result["markers"] = markers
                state["static"].append(result)
                raw_write(ROOT / "result-running.json", state)
        state["nominal_passes"] = sum(
            all(row["nominal"].values()) for row in state["static"]
        )
        state["engineering_passes"] = sum(
            all(row["effective"].values()) for row in state["static"]
        )
        state["status"] = (
            "FIVE_TARGET_STATIC_PASS"
            if state["engineering_passes"] == len(state["static"])
            else "FAILED_ENGINEERING_GATE"
        )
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
