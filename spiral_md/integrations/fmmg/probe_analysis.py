"""Validate alignment and PBC handling with a synthetic rigid-body trajectory."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-tpr", type=Path)
    parser.add_argument("--gmx", type=Path)
    args = parser.parse_args()
    import numpy as np
    import MDAnalysis as mda

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    real_atom_count = None
    if args.real_tpr:
        if not args.gmx:
            raise ValueError("--real-tpr requires --gmx for engine-native topology conversion")
        converted = output / "real-reference.gro"
        subprocess.run([str(args.gmx), "editconf", "-f", str(args.real_tpr), "-o", str(converted)],
                       check=True, capture_output=True, text=True, timeout=90)
        real = mda.Universe(str(converted))
        real_atom_count = len(real.atoms)
    source = Path(__file__).resolve().parents[1] / "../skills/spiral-md/scripts/md_worker.py"
    spec = importlib.util.spec_from_file_location("md_worker", source.resolve())
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    universe = mda.Universe.empty(4, n_residues=4, atom_resindex=np.arange(4), trajectory=True)
    for name, values in (("names", ["CA"] * 4), ("types", ["C"] * 4),
                         ("resnames", ["ALA"] * 4), ("resids", np.arange(1, 5)),
                         ("segids", ["TEST"]), ("masses", [12.0] * 4)):
        universe.add_TopologyAttr(name, values)
    universe.add_bonds([(0, 1), (1, 2), (2, 3)])
    base = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]], dtype=float) + 20
    universe.atoms.positions = base
    universe.dimensions = [100, 100, 100, 90, 90, 90]
    topology = output / "fixture.pdb"
    trajectory = output / "fixture.xtc"
    universe.atoms.write(str(topology), bonds="all")
    with mda.Writer(str(trajectory), n_atoms=4) as writer:
        for frame in range(10):
            angle = frame * np.pi / 2
            rotate = np.array([[np.cos(angle), -np.sin(angle), 0],
                               [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
            positions = (base - 20) @ rotate.T + [96 + frame * 2, 25, 30]
            universe.atoms.positions = positions % 100
            universe.trajectory.ts.time = float(frame)
            writer.write(universe.atoms)
    analysis_dir = output / "analysis"
    analysis_dir.mkdir()
    request = {"operation": "analyze", "tpr_path": str(topology),
               "trajectory_path": str(trajectory), "output": str(analysis_dir),
               "stride": 2, "selection": "protein and name CA",
               "simulation": {"job_id": "synthetic-alignment-only", "input_refs": {},
                              "candidate_ids": [], "coordinate_frame": "synthetic"}}
    receipt = worker.analyze_coordinates(request, topology, trajectory, unwrap_fragments=True)
    rows = np.genfromtxt(analysis_dir / "rmsd.csv", delimiter=",", skip_header=1)
    rmsf = np.genfromtxt(analysis_dir / "rmsf.csv", delimiter=",", skip_header=1,
                         usecols=[4])
    assert receipt["sampled_frames"] == 5, receipt
    assert np.max(rows[:, 2]) < 1e-3, rows
    assert np.max(rmsf) < 1e-3, rmsf
    validation = {"schema": "spiral.md.analysis-test.v1", "status": "PASS",
                  "sampled_frames": receipt["sampled_frames"],
                  "maximum_rmsd_angstrom": float(np.max(rows[:, 2])),
                  "maximum_rmsf_angstrom": float(np.max(rmsf)),
                  "scope": "synthetic rigid rotation/translation, periodic crossing, stride=2",
                  "real_tpr_engine_conversion_atom_count": real_atom_count,
                  "reader_version": mda.__version__,
                  "physical_md_claim": False}
    worker.write_json(output / "analysis-validation.json", validation)
    print(validation)


if __name__ == "__main__":
    main()
