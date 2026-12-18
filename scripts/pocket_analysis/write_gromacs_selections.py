#!/usr/bin/env python3
"""Write GROMACS selection files from a generic pocket-analysis config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pocket_config import load_config, residue_label


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels = {residue_label(config, row) for row in config["pocket"]["residues"]}

    distance_lines = []
    for pair in config["pocket"].get("anchor_pairs", []):
        if pair["a"] not in labels or pair["b"] not in labels:
            raise ValueError(f"Unknown anchor pair residue in {pair}")
        distance_lines.append(f'com of group "{pair["a"]}" plus com of group "{pair["b"]}";')
    (args.output_dir / "opening_distances.sel").write_text("\n".join(distance_lines) + "\n", encoding="utf-8")

    hydration = config["pocket"].get("hydration", {})
    if hydration:
        water_resnames = " ".join(hydration.get("water_resnames", ["SOL", "HOH", "WAT"]))
        oxygen_names = " ".join(hydration.get("oxygen_atom_names", ["OW", "O"]))
        cutoff = float(hydration.get("cutoff_nm", 0.35))
        selection = f'resname {water_resnames} and name {oxygen_names} and within {cutoff:g} of group "pocket_heavy";\n'
        (args.output_dir / "water_oxygen_count.sel").write_text(selection, encoding="utf-8")

    manifest = {
        "system_id": config["system_id"],
        "distance_selection": str(args.output_dir / "opening_distances.sel"),
        "hydration_selection": str(args.output_dir / "water_oxygen_count.sel") if hydration else None,
        "anchor_pair_names": [pair["name"] for pair in config["pocket"].get("anchor_pairs", [])],
    }
    (args.output_dir / "selection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
