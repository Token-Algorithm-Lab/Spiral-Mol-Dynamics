#!/usr/bin/env python3
"""Write a non-destructive interpretation sidecar for the V100-8 profile."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result_path = args.root / "result.json"
    raw = json.loads(result_path.read_text())
    profile = raw["profile"]
    neighbor_pct = profile["gromacs_cycle_rows"]["neighbor_search"]["percent"]
    grid_fraction = profile["grid_fraction"]
    search_fraction = profile["search_fraction"]
    pair_search_share = neighbor_pct * search_fraction
    grid_share = neighbor_pct * grid_fraction

    interpretation = {
        "schema": "spiral.md.neighbor-profile-interpretation/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_result_sha256": sha256(result_path),
        "raw_result_modified": False,
        "invalidated_raw_fields": {
            "neighbor_wall_fraction": profile.get("neighbor_wall_fraction"),
            "upper_bound_if_neighbor_zero_speedup": profile.get(
                "upper_bound_if_neighbor_zero_speedup"
            ),
            "reason": (
                "GROMACS cycle rows are overlapping diagnostic regions. Their wall_seconds "
                "must not be divided by the measured integration wall time."
            ),
        },
        "valid_measurements": {
            "neighbor_search_cycle_percent": neighbor_pct,
            "grid_fraction_within_neighbor": grid_fraction,
            "pair_search_fraction_within_neighbor": search_fraction,
            "grid_diagnostic_share_percent": grid_share,
            "pair_search_diagnostic_share_percent": pair_search_share,
            "cycle_samples": profile["cycle_matches"],
        },
        "diagnostic_amdahl_bounds": {
            "claim_scope": (
                "Amdahl estimates from the GROMACS percentage column only; overlapping GPU "
                "work can reduce realized endpoint gain."
            ),
            "eliminate_all_neighbor_search": 1.0 / (1.0 - neighbor_pct / 100.0),
            "eliminate_pair_search_only": 1.0 / (1.0 - pair_search_share / 100.0),
            "halve_pair_search_only": 1.0 / (1.0 - pair_search_share / 200.0),
        },
        "decision": "PRIORITIZE_GPU_FINAL_PAIRLIST_GENERALIZATION",
        "next_gate": (
            "Port the existing GPU final-pairlist implementation to GROMACS 2026.3, replace "
            "the cubic-box assumption with full box vectors, and require exact five-target "
            "pair/exclusion coverage before endpoint timing."
        ),
    }
    output = args.root / "interpretation.json"
    output.write_text(json.dumps(interpretation, indent=2, sort_keys=True) + "\n")
    print(json.dumps(interpretation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
