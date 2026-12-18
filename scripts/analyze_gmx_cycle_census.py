"""Extract the GROMACS REAL CYCLE AND TIME ACCOUNTING census from a run log."""

import json
import re
import sys
from pathlib import Path


ROW = re.compile(
    r"^\s*(?P<name>.+?)\s+\d+\s+\d+\s+(?P<count>[0-9.]+)\s+"
    r"(?P<wall>[0-9.]+)\s+(?P<cycles>[0-9.]+)\s+(?P<pct>[0-9.]+)\s*$"
)


def parse(path: Path) -> dict:
    text = path.read_text(errors="replace")
    marker = "R E A L   C Y C L E   A N D   T I M E   A C C O U N T I N G"
    if marker not in text:
        raise ValueError(f"cycle accounting section missing: {path}")
    section = text.split(marker, 1)[1]
    section = section.split("Activity:", 1)[1]
    rows = []
    for line in section.splitlines():
        total_match = re.match(
            r"^\s*Total\s+(?P<wall>[0-9.]+)\s+(?P<cycles>[0-9.]+)\s+(?P<pct>[0-9.]+)\s*$",
            line,
        )
        if total_match:
            rows.append({
                "name": "Total",
                "count": None,
                "wall_s": float(total_match["wall"]),
                "giga_cycles": float(total_match["cycles"]),
                "percent": float(total_match["pct"]),
            })
            break
        match = ROW.match(line)
        if not match:
            continue
        values = match.groupdict()
        rows.append({
            "name": values["name"].strip(),
            "count": float(values["count"]),
            "wall_s": float(values["wall"]),
            "giga_cycles": float(values["cycles"]),
            "percent": float(values["pct"]),
        })
    if not rows or rows[-1]["name"] != "Total":
        raise ValueError(f"incomplete cycle accounting section: {path}")
    by_name = {row["name"]: row for row in rows}
    total = by_name["Total"]
    result = {
        "schema": "spiral-md.gromacs-cycle-census.v1",
        "source": str(path),
        "rows": rows,
        "total_wall_s": total["wall_s"],
        "nonbonded_proxy": {
            "neighbor_search": by_name.get("Neighbor search"),
            "force": by_name.get("Force"),
            "wait_gpu_nb_local": by_name.get("Wait GPU NB local"),
            "nb_xf_buffer_ops": by_name.get("NB X/F buffer ops."),
        },
        "interpretation": (
            "Cycle buckets overlap and are diagnostic, not additive wall-time shares. "
            "Neighbor search is the directly measured host-side census bucket; GPU "
            "nonbonded execution requires a CUDA timeline or kernel counters."
        ),
    }
    return result


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: analyze_gmx_cycle_census.py RUN_LOG OUTPUT_JSON")
    report = parse(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
