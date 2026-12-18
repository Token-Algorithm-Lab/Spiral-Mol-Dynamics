#!/usr/bin/env python3
"""Run generic GROMACS pocket metrics from a pocket-analysis config.

The script emits and executes the same metric family used for the FcRn work:
anchor-pair distances, pocket radius of gyration, and hydration counts.  The
target-specific parts come only from the JSON config and the generated index.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

from pocket_config import load_config


def run(command: list[str], *, cwd: Path, stdin: str | None = None, stdout: Path | None = None) -> None:
    stdout_handle = stdout.open("w", encoding="utf-8") if stdout else subprocess.DEVNULL
    try:
        subprocess.run(
            command,
            input=stdin,
            text=True,
            stdout=stdout_handle,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            check=True,
        )
    finally:
        if stdout:
            stdout_handle.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmx", required=True, type=Path, help="Path to gmx executable")
    parser.add_argument("--topology", required=True, type=Path, help="TPR or structure accepted by GROMACS tools")
    parser.add_argument("--trajectory", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--selection-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    gmx = args.gmx.resolve()
    topology = args.topology.resolve()
    trajectory = args.trajectory.resolve()
    index = args.index.resolve()
    config_path = args.config.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.selection_dir.mkdir(parents=True, exist_ok=True)
    output_dir = args.output_dir.resolve()
    selection_dir = args.selection_dir.resolve()

    script_dir = Path(__file__).resolve().parent
    subprocess.run(
        [
            os.sys.executable,
            str(script_dir / "write_gromacs_selections.py"),
            "--config",
            str(config_path),
            "--output-dir",
            str(selection_dir),
        ],
        check=True,
    )

    distance_sel = selection_dir / "opening_distances.sel"
    water_sel = selection_dir / "water_oxygen_count.sel"

    if config["pocket"].get("anchor_pairs"):
        run(
            [
                str(gmx),
                "distance",
                "-s",
                str(topology),
                "-f",
                str(trajectory),
                "-n",
                str(index),
                "-sf",
                str(distance_sel),
                "-oall",
                str(output_dir / "opening_distances.xvg"),
                "-xvg",
                "none",
            ],
            cwd=output_dir,
            stdout=output_dir / "distance.log",
        )

    run(
            [
                str(gmx),
                "gyrate",
                "-s",
                str(topology),
                "-f",
                str(trajectory),
                "-n",
                str(index),
                "-o",
                str(output_dir / "pocket_gyrate.xvg"),
                "-xvg",
                "none",
            ],
            stdin="pocket_heavy\n",
            cwd=output_dir,
            stdout=output_dir / "gyrate.log",
        )

    if config["pocket"].get("hydration"):
        run(
            [
                str(gmx),
                "select",
                "-s",
                str(topology),
                "-f",
                str(trajectory),
                "-n",
                str(index),
                "-sf",
                str(water_sel),
                "-os",
                str(output_dir / "pocket_water_oxygen_count.xvg"),
                "-xvg",
                "none",
            ],
            cwd=output_dir,
            stdout=output_dir / "water_select.log",
        )

    manifest = {
        "system_id": config["system_id"],
        "gmx": str(gmx),
        "topology": str(topology),
        "trajectory": str(trajectory),
        "index": str(index),
        "config": str(config_path),
        "command_example": " ".join(
            shlex.quote(x)
            for x in [
                os.sys.executable,
                str(Path(__file__)),
                "--gmx",
                str(gmx),
                "--topology",
                str(topology),
                "--trajectory",
                str(trajectory),
                "--index",
                str(index),
                "--config",
                str(config_path),
                "--selection-dir",
                str(selection_dir),
                "--output-dir",
                str(output_dir),
            ]
        ),
    }
    (output_dir / "metric_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
