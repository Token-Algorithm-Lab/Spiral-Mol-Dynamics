#!/usr/bin/env python3
"""ABBA benchmark the general GPU pairlist against its same-core fallback."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

import migrate_spiral_md_v1008 as migration


PORT = Path("/home/ubuntu/spiral-esp-audit/spiral-md-gpu-pairlist-port-20261015-v1008-a")
CANDIDATE = PORT / "candidate-build-g"
ROOT = PORT / "performance-abba-a"
STEPS = 50000
RESET = 5000
SEQUENCE = (
    "hermite-pairlist-off-a",
    "hermite-pairlist-on-a",
    "hermite-pairlist-on-b",
    "hermite-pairlist-off-b",
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if ROOT.exists():
        raise RuntimeError(f"benchmark root already exists: {ROOT}")
    ROOT.mkdir()
    (ROOT / "build").symlink_to(CANDIDATE / "build", target_is_directory=True)
    (ROOT / "gromacs-source").symlink_to(
        migration.RELEASE / "gromacs-source", target_is_directory=True
    )

    mature, raw_write = migration.configure_host()
    host_write = mature.write
    script = Path(__file__).resolve()
    plugin = CANDIDATE / "plugin/libspiralpairlist-general.so"

    def benchmark_write(path: Path, value: dict):
        if value.get("schema") == "spiral.stable-eval-run/v1":
            task = value["task_id"]
            if "pairlist-on" in task:
                value["environment"]["SPIRAL_MD_GPU_FULL_LIST"] = "1"
            elif "pairlist-off" not in task:
                raise RuntimeError(f"unexpected benchmark task: {task}")
            value["inputs"].extend(
                [
                    {"path": str(script), "sha256": sha(script)},
                    {"path": str(plugin), "sha256": sha(plugin)},
                ]
            )
        return host_write(path, value)

    mature.write = benchmark_write
    state = {
        "schema": "spiral.md.general-gpu-pairlist-abba/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": "V100-8",
        "target": "3ptb",
        "steps": STEPS,
        "resetstep": RESET,
        "sequence": list(SEQUENCE),
        "production_modified": False,
        "candidate_core_sha256": sha(CANDIDATE / "build/lib/libgromacs.so.11.0.0"),
        "candidate_plugin_sha256": sha(plugin),
        "timing": [],
    }
    raw_write(ROOT / "contract.json", state)
    try:
        for name in SEQUENCE:
            mature.admission()
            result = mature.run_timing(ROOT, name, steps=STEPS, reset=RESET)
            folder = ROOT / "timing" / name
            stderr = (folder / "mdrun.stderr").read_text(errors="replace")
            result["arm"] = "on" if "pairlist-on" in name else "off"
            result["pairlist_active_count"] = stderr.count(
                "Spiral-MD general GPU full list active:"
            )
            result["pairlist_fallback_count"] = stderr.count(
                "Spiral-MD GPU full list fell back to GROMACS:"
            )
            if result["arm"] == "on":
                if result["pairlist_active_count"] != 1 or result["pairlist_fallback_count"]:
                    raise RuntimeError(f"candidate path marker failed: {name}")
            elif result["pairlist_active_count"] or result["pairlist_fallback_count"]:
                raise RuntimeError(f"baseline unexpectedly entered pairlist path: {name}")
            state["timing"].append(result)
            raw_write(ROOT / "result-running.json", state)

        rates = {
            arm: statistics.mean(
                row["ns_day"] for row in state["timing"] if row["arm"] == arm
            )
            for arm in ("off", "on")
        }
        state["rates_ns_day"] = rates
        state["on_over_off"] = rates["on"] / rates["off"]
        state["change_percent"] = (state["on_over_off"] - 1.0) * 100.0
        state["performance_promoted"] = state["on_over_off"] > 1.0
        state["status"] = "ABBA_COMPLETE"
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
