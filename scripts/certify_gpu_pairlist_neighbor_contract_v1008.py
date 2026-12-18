#!/usr/bin/env python3
"""Certify the effective neighbor-list schedule used by pairlist benchmarks."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


PORT = Path("/home/ubuntu/spiral-esp-audit/spiral-md-gpu-pairlist-port-20261015-v1008-a")
FORMAL = PORT / "five-target-performance-abba-b"
EXPLICIT = PORT / "five-target-performance-nst100-screen-a"
OUTPUT = PORT / "runtime-neighbor-contract-b.json"
TARGETS = ("3ptb", "1s3v", "1of6", "1hsg", "9nwy")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def one_int(pattern: str, text: str, label: str) -> int:
    matches = re.findall(pattern, text, re.MULTILINE)
    unique = set(matches)
    if not matches or len(unique) != 1:
        raise RuntimeError(f"expected one distinct {label}, found {matches}")
    return int(matches[0])


def inspect(path: Path, expect_tuning: bool) -> dict:
    text = path.read_text(errors="replace")
    initial = one_int(r"^\s*nstlist\s*=\s*(\d+)\s*$", text, "initial nstlist")
    outer = one_int(r"outer list:\s+updated every\s+(\d+) steps", text, "outer interval")
    inner = one_int(r"inner list:\s+updated every\s+(\d+) steps", text, "inner interval")
    changes = re.findall(r"Changing nstlist from (\d+) to (\d+), rlist from ([0-9.]+) to ([0-9.]+)", text)
    if expect_tuning:
        if len(changes) != 1:
            raise RuntimeError(f"expected one nstlist tuning line in {path}")
        change = {
            "from_nstlist": int(changes[0][0]),
            "to_nstlist": int(changes[0][1]),
            "from_rlist_nm": float(changes[0][2]),
            "to_rlist_nm": float(changes[0][3]),
        }
    else:
        if changes:
            raise RuntimeError(f"unexpected nstlist tuning line in {path}: {changes}")
        change = None
    return {
        "path": str(path),
        "sha256": sha256(path),
        "encoded_nstlist": initial,
        "runtime_tuning": change,
        "outer_list_interval_steps": outer,
        "inner_prune_interval_steps": inner,
    }


def main() -> None:
    if OUTPUT.exists():
        raise RuntimeError(f"output already exists: {OUTPUT}")
    formal = []
    explicit = []
    for target in TARGETS:
        for label in ("off-a", "on-a", "on-b", "off-b"):
            row = inspect(FORMAL / target / label / "run.log", expect_tuning=True)
            row.update({"target": target, "arm": label})
            formal.append(row)
        for arm in ("off", "on"):
            row = inspect(EXPLICIT / target / arm / "run.log", expect_tuning=False)
            row.update({"target": target, "arm": arm})
            explicit.append(row)

    def consistent_by_target(rows: list[dict], key: str) -> bool:
        return all(
            len({row[key] for row in rows if row["target"] == target}) == 1
            for target in TARGETS
        )

    formal_inner = sorted({row["inner_prune_interval_steps"] for row in formal})
    explicit_inner = sorted({row["inner_prune_interval_steps"] for row in explicit})

    checks = {
        "formal_log_count_is_20": len(formal) == 20,
        "formal_encoded_nstlist_is_20": all(row["encoded_nstlist"] == 20 for row in formal),
        "formal_tuned_to_100": all(
            row["runtime_tuning"]
            and row["runtime_tuning"]["from_nstlist"] == 20
            and row["runtime_tuning"]["to_nstlist"] == 100
            for row in formal
        ),
        "formal_outer_interval_is_100": all(
            row["outer_list_interval_steps"] == 100 for row in formal
        ),
        "formal_inner_prune_is_positive_and_below_outer": all(
            0 < row["inner_prune_interval_steps"] < row["outer_list_interval_steps"]
            for row in formal
        ),
        "formal_inner_prune_is_consistent_per_target": consistent_by_target(
            formal, "inner_prune_interval_steps"
        ),
        "explicit_log_count_is_10": len(explicit) == 10,
        "explicit_encoded_nstlist_is_100": all(
            row["encoded_nstlist"] == 100 for row in explicit
        ),
        "explicit_has_no_runtime_retuning": all(row["runtime_tuning"] is None for row in explicit),
        "explicit_outer_interval_is_100": all(
            row["outer_list_interval_steps"] == 100 for row in explicit
        ),
        "explicit_inner_prune_is_positive_and_below_outer": all(
            0 < row["inner_prune_interval_steps"] < row["outer_list_interval_steps"]
            for row in explicit
        ),
        "explicit_inner_prune_is_consistent_per_target": consistent_by_target(
            explicit, "inner_prune_interval_steps"
        ),
    }
    result = {
        "schema": "spiral.md.general-gpu-pairlist-neighbor-contract/v1",
        "status": "NEIGHBOR_CONTRACT_PASS" if all(checks.values()) else "NEIGHBOR_CONTRACT_FAIL",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Effective neighbor-list schedule for formal ABBA and explicit-nstlist100 screen",
        "raw_logs_modified": False,
        "checks": checks,
        "conclusion": {
            "formal_effective_outer_interval_steps": 100,
            "formal_inner_prune_intervals_observed": formal_inner,
            "explicit_screen_outer_interval_steps": 100,
            "explicit_screen_inner_prune_intervals_observed": explicit_inner,
        },
        "formal_logs": formal,
        "explicit_nst100_logs": explicit,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checks": checks}, indent=2))
    if result["status"] != "NEIGHBOR_CONTRACT_PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
