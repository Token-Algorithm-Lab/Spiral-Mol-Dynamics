#!/usr/bin/env python3
"""Profile mature Spiral-MD neighbor-list construction on V100-8."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import migrate_spiral_md_v1008 as migration


ROOT = Path("/home/ubuntu/spiral-esp-audit/spiral-md-neighbor-profile-20261015-v1008-a")
STEPS = 20000
RESET = 2000


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cycle_row(log: str, name: str) -> dict:
    pattern = rf"^\s*{re.escape(name)}\s+(\d+)\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)"
    match = re.search(pattern, log, re.MULTILINE)
    if not match:
        raise RuntimeError(f"missing GROMACS cycle row: {name}")
    ranks, threads, calls, cycles, wall, percent = match.groups()
    return {
        "ranks": int(ranks),
        "threads": int(threads),
        "calls": int(calls),
        "cycles": float(cycles),
        "wall_seconds": float(wall),
        "percent": float(percent),
    }


def main() -> None:
    if ROOT.exists():
        raise RuntimeError(f"Profile root already exists: {ROOT}")
    ROOT.mkdir()
    (ROOT / "build").symlink_to(migration.BASE, target_is_directory=True)
    (ROOT / "gromacs-source").symlink_to(
        migration.RELEASE / "gromacs-source", target_is_directory=True
    )

    mature, raw_write = migration.configure_host()
    host_write = mature.write
    script = Path(__file__).resolve()

    def profile_write(path: Path, value: dict):
        if value.get("schema") == "spiral.stable-eval-run/v1":
            if value["task_id"] != "hermite-neighbor-cycle-profile":
                raise RuntimeError(f"unexpected profile task: {value['task_id']}")
            env = value["environment"]
            env["GMX_DISABLE_GPU_TIMING"] = "1"
            env["GMX_NBNXN_CYCLE"] = "1"
            value["inputs"].append({"path": str(script), "sha256": sha(script)})
        return host_write(path, value)

    mature.write = profile_write
    state = {
        "schema": "spiral.md.neighbor-profile/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": "V100-8",
        "gpu": 0,
        "cpu": 0,
        "steps": STEPS,
        "resetstep": RESET,
        "baseline_core_sha256": sha(migration.BASE / "lib/libgromacs.so.11.0.0"),
        "scope": "diagnostic attribution only; the instrumented rate is not a benchmark claim",
    }
    raw_write(ROOT / "contract.json", state)

    try:
        mature.admission()
        result = mature.run_timing(
            ROOT, "hermite-neighbor-cycle-profile", steps=STEPS, reset=RESET
        )
        folder = ROOT / "timing" / "hermite-neighbor-cycle-profile"
        texts = {
            name: (folder / name).read_text(errors="replace")
            for name in ("run.log", "mdrun.stdout", "mdrun.stderr")
        }
        cycle_matches = []
        cycle_pattern = re.compile(
            r"\bns\s+(\d+)\s+grid\s+([0-9.]+)\s+search\s+([0-9.]+)", re.I
        )
        for source, text in texts.items():
            for count, grid, search in cycle_pattern.findall(text):
                cycle_matches.append(
                    {
                        "source": source,
                        "search_count": int(count),
                        "grid_million_cycles": float(grid),
                        "search_million_cycles": float(search),
                    }
                )
        if not cycle_matches:
            raise RuntimeError("GMX_NBNXN_CYCLE emitted no grid/search split")

        latest = max(cycle_matches, key=lambda row: row["search_count"])
        split_total = latest["grid_million_cycles"] + latest["search_million_cycles"]
        log = texts["run.log"]
        neighbor = cycle_row(log, "Neighbor search")
        result.update(
            {
                "cycle_matches": cycle_matches,
                "latest_cycle_split": latest,
                "grid_fraction": latest["grid_million_cycles"] / split_total,
                "search_fraction": latest["search_million_cycles"] / split_total,
                "gromacs_cycle_rows": {
                    "neighbor_search": neighbor,
                    "force": cycle_row(log, "Force"),
                    "pme_gpu_mesh": cycle_row(log, "PME GPU mesh"),
                },
                "run_log_sha256": sha(folder / "run.log"),
                "stderr_sha256": sha(folder / "mdrun.stderr"),
            }
        )
        state["profile"] = result
        state["status"] = "PROFILE_COMPLETE"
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
