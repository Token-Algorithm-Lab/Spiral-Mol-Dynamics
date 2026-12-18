#!/usr/bin/env python3
"""Prepare a frozen protein-only RCSB holdout queue on the V100-8 host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback
from urllib.request import urlopen


GMX = Path("/home/ubuntu/spiral-fcrn-profile-20260923/opt/gromacs-2026.3-cuda/bin/gmx")
BASE = Path("/home/ubuntu/spiral-esp-audit/holdout-v1008-20261015-v2-r2")
COMMON = """cutoff-scheme = Verlet
nstlist = 100
pbc = xyz
coulombtype = PME
rcoulomb = 1.0
vdwtype = Cut-off
rvdw = 1.0
DispCorr = EnerPres
ewald-geometry = 3d
nstlog = 1000
nstenergy = 1000
nstxout-compressed = 0
nstxout = 0
nstvout = 0
nstfout = 0
"""
MINIM = """integrator = steep
nsteps = 5000
emtol = 1000
emstep = 0.01
constraints = none
fourierspacing = 0.12
pme-order = 4
ewald-rtol = 1e-5
""" + COMMON
DYNAMICS = """integrator = md
dt = 0.002
nsteps = {steps}
constraints = h-bonds
constraint-algorithm = lincs
lincs-iter = 1
lincs-order = 4
tcoupl = v-rescale
tc-grps = System
tau-t = 0.1
ref-t = 300
pcoupl = no
comm-mode = Linear
nstcomm = 100
gen-vel = {gen_vel}
gen-temp = 300
gen-seed = {seed}
continuation = {continuation}
fourierspacing = {spacing}
pme-order = {order}
ewald-rtol = {rtol}
""" + COMMON


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(folder: Path, label: str, args: list[str], *, stdin: str | None = None,
        timeout: int = 900, env: dict[str, str] | None = None) -> None:
    result = subprocess.run(args, cwd=folder, env=env, input=stdin, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=timeout)
    (folder / f"{label}.stdout").write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"{label} rc={result.returncode}: {result.stdout[-1500:]}")


def prepare(pdb_id: str, folder: Path) -> dict:
    folder.mkdir()
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    with urlopen(url, timeout=30) as response:
        raw = response.read()
    (folder / "source.pdb").write_bytes(raw)
    lines = raw.decode("ascii", errors="replace").splitlines()
    protein = []
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM  ", "TER   ")):
            protein.append(line)
    if sum(line.startswith("ATOM  ") for line in protein) < 500:
        raise RuntimeError("fewer than 500 resolved protein ATOM records")
    (folder / "protein.pdb").write_text("\n".join(protein + ["END"]) + "\n")
    run(folder, "pdb2gmx", [str(GMX), "pdb2gmx", "-f", "protein.pdb",
                            "-o", "protein.gro", "-p", "topol.top", "-ff", "amber14sb",
                            "-water", "tip3p", "-ignh"], timeout=120)
    run(folder, "editconf", [str(GMX), "editconf", "-f", "protein.gro", "-o", "box.gro",
                             "-c", "-d", "1.2", "-bt", "cubic"], timeout=60)
    run(folder, "solvate", [str(GMX), "solvate", "-cp", "box.gro", "-cs", "spc216.gro",
                            "-o", "solv.gro", "-p", "topol.top"], timeout=240)
    (folder / "ions.mdp").write_text(MINIM)
    run(folder, "grompp_ions", [str(GMX), "grompp", "-f", "ions.mdp", "-c", "solv.gro",
                                 "-p", "topol.top", "-o", "ions.tpr", "-maxwarn", "1"],
        timeout=90)
    ion_log = (folder / "grompp_ions.stdout").read_text()
    warnings = ion_log.count("WARNING ")
    if warnings > 1 or (warnings == 1 and
                        "You are using Ewald electrostatics in a system with net charge" not in ion_log):
        raise RuntimeError(f"unexpected pre-ionization grompp warning: {warnings}")
    run(folder, "genion", [str(GMX), "genion", "-s", "ions.tpr", "-o", "ionized.gro",
                           "-p", "topol.top", "-pname", "NA", "-nname", "CL",
                           "-neutral", "-conc", "0.15"], stdin="SOL\n", timeout=120)
    run(folder, "grompp_em", [str(GMX), "grompp", "-f", "ions.mdp", "-c", "ionized.gro",
                               "-p", "topol.top", "-o", "em.tpr"], timeout=90)
    run(folder, "mdrun_em", [str(GMX), "mdrun", "-s", "em.tpr", "-deffnm", "em",
                            "-ntmpi", "1", "-ntomp", "4", "-nb", "cpu", "-pme", "cpu",
                            "-pin", "off"], timeout=1200)
    seed = int(hashlib.sha256(pdb_id.encode()).hexdigest()[:7], 16)
    (folder / "eq.mdp").write_text(DYNAMICS.format(
        steps=5000, gen_vel="yes", seed=seed, continuation="no",
        spacing="0.12", order=4, rtol="1e-5"))
    run(folder, "grompp_eq", [str(GMX), "grompp", "-f", "eq.mdp", "-c", "em.gro",
                               "-p", "topol.top", "-o", "eq.tpr"], timeout=90)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "7", "OMP_NUM_THREADS": "1"}
    run(folder, "mdrun_eq", [str(GMX), "mdrun", "-s", "eq.tpr", "-deffnm", "eq",
                            "-ntmpi", "1", "-ntomp", "1", "-nb", "gpu", "-pme", "gpu",
                            "-bonded", "cpu", "-update", "gpu", "-notunepme",
                            "-pin", "off"], env=env, timeout=1200)
    hashes = {"source_pdb": sha256(folder / "source.pdb"),
              "protein_pdb": sha256(folder / "protein.pdb")}
    for engine, spacing, order, rtol in (
        ("stock", "0.04", 4, "1e-6"),
        ("spiral", "0.16", 6, "1e-5"),
    ):
        (folder / f"{engine}.mdp").write_text(DYNAMICS.format(
            steps=50000, gen_vel="no", seed=seed, continuation="yes",
            spacing=spacing, order=order, rtol=rtol))
        run(folder, f"grompp_{engine}", [str(GMX), "grompp", "-f", f"{engine}.mdp",
                                        "-c", "eq.gro", "-t", "eq.cpt", "-p", "topol.top",
                                        "-o", f"{engine}.tpr"], timeout=90)
        hashes[f"{engine}_tpr"] = sha256(folder / f"{engine}.tpr")
    return {"status": "PREPARED", "pdb_id": pdb_id, "source_url": url,
            "hashes": hashes, "atom_count": int((folder / "eq.gro").read_text().splitlines()[1])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--successes", type=int, default=5)
    args = parser.parse_args()
    manifest = json.loads(args.selection.read_text())
    BASE.mkdir(exist_ok=False)
    state = {"schema": "spiral.md.holdout-preparation/v1",
             "selection_sha256": sha256(args.selection), "attempts": []}
    for pdb_id in manifest["queue"]:
        folder = BASE / pdb_id.lower()
        try:
            row = prepare(pdb_id, folder)
        except Exception as error:
            row = {"status": "PREPARATION_FAIL", "pdb_id": pdb_id,
                   "error": str(error), "traceback": traceback.format_exc()}
        state["attempts"].append(row)
        (BASE / "preparation-state.json").write_text(json.dumps(state, indent=2) + "\n")
        print(f"{pdb_id} {row['status']} {row.get('atom_count', '')}", flush=True)
        if sum(item["status"] == "PREPARED" for item in state["attempts"]) >= args.successes:
            break
    state["status"] = ("PREPARED_FIVE" if sum(
        item["status"] == "PREPARED" for item in state["attempts"]) >= args.successes
                       else "INSUFFICIENT_PREPARED")
    (BASE / "preparation-state.json").write_text(json.dumps(state, indent=2) + "\n")
    print(state["status"], flush=True)


if __name__ == "__main__":
    main()
