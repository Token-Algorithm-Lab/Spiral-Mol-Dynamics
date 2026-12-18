#!/usr/bin/env python3
"""Diagnose NPT equilibration and paired production using fixed-time blocks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess


TERMS = ("Conserved-En.", "Pressure", "Volume", "Density")
TARGETS = ("water", "dna", "membrane")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(value: str) -> str:
    return " ".join(value.replace("-", " ").replace(".", "").lower().split())


def export_energy(gmx: Path, edr: Path, xvg: Path) -> None:
    if xvg.exists():
        return
    result = subprocess.run(
        [str(gmx), "energy", "-f", str(edr), "-o", str(xvg), "-dp"],
        input="\n".join(TERMS) + "\n0\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
        check=False,
    )
    (xvg.parent / "relaxation-energy-export.stdout").write_text(result.stdout)
    if result.returncode or not xvg.exists():
        raise RuntimeError(f"energy export failed for {edr}: rc={result.returncode}")


def read_xvg(path: Path) -> tuple[list[str], list[list[float]]]:
    legends: dict[int, str] = {}
    rows: list[list[float]] = []
    pattern = re.compile(r'^@\s+s(\d+)\s+legend\s+"(.*)"')
    for line in path.read_text().splitlines():
        match = pattern.match(line)
        if match:
            legends[int(match.group(1))] = match.group(2)
        elif line and line[0] not in "#@":
            rows.append([float(value) for value in line.split()])
    ordered = [legends[index] for index in range(len(legends))]
    if not rows or len(ordered) != len(rows[0]) - 1:
        raise RuntimeError(f"invalid XVG structure: {path}")
    return ordered, rows


def slope(xs: list[float], ys: list[float]) -> float:
    x_mean = statistics.fmean(xs)
    y_mean = statistics.fmean(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator


def summarize(path: Path, offset_ps: float, block_ps: float) -> dict:
    legends, rows = read_xvg(path)
    columns = {normalize(name): index + 1 for index, name in enumerate(legends)}
    missing = [term for term in TERMS if normalize(term) not in columns]
    if missing:
        raise RuntimeError(f"missing terms {missing} in {path}")
    times = [row[0] + offset_ps for row in rows]
    values = {
        term: [row[columns[normalize(term)]] for row in rows]
        for term in TERMS
    }
    blocks = []
    block_start = times[0]
    final_time = times[-1]
    while block_start < final_time - 1e-8:
        block_end = min(block_start + block_ps, final_time)
        indices = [
            index for index, time in enumerate(times)
            if time >= block_start - 1e-8
            and (time < block_end - 1e-8 or abs(time - final_time) < 1e-8)
        ]
        if indices:
            blocks.append({
                "time_ps": [block_start, block_end],
                "samples": len(indices),
                "pressure_bar_mean": statistics.fmean(values["Pressure"][i] for i in indices),
                "volume_nm3_mean": statistics.fmean(values["Volume"][i] for i in indices),
                "density_kg_m3_mean": statistics.fmean(values["Density"][i] for i in indices),
            })
        block_start = block_end
    volume_mean = statistics.fmean(values["Volume"])
    density_mean = statistics.fmean(values["Density"])
    return {
        "path": str(path),
        "sha256": sha256(path),
        "samples": len(rows),
        "time_ps": [times[0], times[-1]],
        "pressure_bar": {
            "mean": statistics.fmean(values["Pressure"]),
            "std": statistics.stdev(values["Pressure"]),
        },
        "volume_nm3": {
            "mean": volume_mean,
            "std": statistics.stdev(values["Volume"]),
            "relative_slope_per_ns": slope(times, values["Volume"]) * 1000 / volume_mean,
            "first_last_block_relative_delta": (
                blocks[-1]["volume_nm3_mean"] - blocks[0]["volume_nm3_mean"]
            ) / blocks[0]["volume_nm3_mean"],
        },
        "density_kg_m3": {
            "mean": density_mean,
            "std": statistics.stdev(values["Density"]),
            "relative_slope_per_ns": slope(times, values["Density"]) * 1000 / density_mean,
            "first_last_block_relative_delta": (
                blocks[-1]["density_kg_m3_mean"] - blocks[0]["density_kg_m3_mean"]
            ) / blocks[0]["density_kg_m3_mean"],
        },
        "blocks": blocks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gmx", type=Path, required=True)
    parser.add_argument("--block-ps", type=float, default=20.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.block_ps <= 0 or not math.isfinite(args.block_ps):
        raise ValueError("block-ps must be positive and finite")

    result = {
        "schema": "spiral.md.npt-relaxation-diagnostic/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(args.root),
        "block_ps": args.block_ps,
        "targets": {},
    }
    for target in TARGETS:
        target_rows = {}
        for seed in (1, 2, 3):
            eq = args.root / "equilibration-runs" / f"{target}-seed-{seed}-npt-eq" / "stock"
            stock = args.root / "production-runs" / f"{target}-seed-{seed}-npt" / "stock"
            spiral = args.root / "production-runs" / f"{target}-seed-{seed}-npt" / "spiral"
            eq_xvg = eq / "relaxation-energy.xvg"
            export_energy(args.gmx, eq / "run.edr", eq_xvg)
            target_rows[f"seed-{seed}"] = {
                "equilibration_stock": summarize(eq_xvg, 0.0, args.block_ps),
                "production_stock": summarize(stock / "energy.xvg", 100.0, args.block_ps),
                "production_spiral": summarize(spiral / "energy.xvg", 100.0, args.block_ps),
            }
        result["targets"][target] = target_rows

    output = args.output or args.root / "relaxation-diagnostic.json"
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
