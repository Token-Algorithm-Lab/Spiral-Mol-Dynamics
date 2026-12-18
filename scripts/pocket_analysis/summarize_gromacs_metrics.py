#!/usr/bin/env python3
"""Summarize generic GROMACS pocket metric outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from pocket_config import load_config


def rows(path: Path) -> list[list[float]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "@")):
            continue
        try:
            out.append([float(x) for x in stripped.split()])
        except ValueError:
            continue
    return out


def percentile(values: list[float], p: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * p / 100.0
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return values[lo]
    frac = position - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def summary(values: list[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if math.isfinite(v)]
    if not clean:
        return {"count": 0, "mean": None, "median": None, "p05": None, "p95": None, "min": None, "max": None}
    return {
        "count": len(clean),
        "mean": sum(clean) / len(clean),
        "median": percentile(clean, 50),
        "p05": percentile(clean, 5),
        "p95": percentile(clean, 95),
        "min": min(clean),
        "max": max(clean),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--metrics-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--csv-output", type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    anchor_names = [pair["name"] for pair in config["pocket"].get("anchor_pairs", [])]
    metric_rows: dict[float, dict[str, float]] = {}

    for row in rows(args.metrics_dir / "opening_distances.xvg"):
        if len(row) < 1:
            continue
        metric_rows.setdefault(row[0], {})
        for index, name in enumerate(anchor_names, start=1):
            if len(row) > index:
                metric_rows[row[0]][f"distance_{name}_nm"] = row[index]

    for row in rows(args.metrics_dir / "pocket_gyrate.xvg"):
        if len(row) >= 2:
            metric_rows.setdefault(row[0], {})["Rg_nm"] = row[1]
        if len(row) >= 5:
            metric_rows[row[0]].update({"Rg_X_nm": row[2], "Rg_Y_nm": row[3], "Rg_Z_nm": row[4]})

    for row in rows(args.metrics_dir / "pocket_water_oxygen_count.xvg"):
        if len(row) >= 2:
            metric_rows.setdefault(row[0], {})["water_oxygen_count"] = row[1]

    keys = sorted({key for metrics in metric_rows.values() for key in metrics})
    report = {
        "schema_version": "spiral-md.generic-pocket-summary.v1",
        "system_id": config["system_id"],
        "frame_count": len(metric_rows),
        "metrics": {key: summary([metrics[key] for metrics in metric_rows.values() if key in metrics]) for key in keys},
        "artifacts": {
            "metrics_dir": str(args.metrics_dir),
            "csv": str(args.csv_output) if args.csv_output else None,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.csv_output:
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["time_ps"] + keys)
            writer.writeheader()
            for time in sorted(metric_rows):
                row = {"time_ps": time}
                row.update(metric_rows[time])
                writer.writerow(row)

    print(json.dumps(report["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
