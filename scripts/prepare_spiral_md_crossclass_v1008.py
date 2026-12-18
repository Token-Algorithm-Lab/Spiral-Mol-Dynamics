#!/usr/bin/env python3
"""Prepare water/electrolyte, DNA, and an existing POPC membrane probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen


ROOT = Path("/home/ubuntu/spiral-esp-audit/crossclass-20261015-a")
GMX = Path("/home/ubuntu/spiral-fcrn-profile-20260923/opt/gromacs-2026.3-cuda/bin/gmx")
COMMON = """cutoff-scheme = Verlet
nstlist = 100
pbc = xyz
coulombtype = PME
rcoulomb = 1.0
vdwtype = Cut-off
rvdw = 1.0
DispCorr = EnerPres
nstlog = 1000
nstenergy = 1000
nstxout-compressed = 0
nstxout = 0
nstvout = 0
nstfout = 0
"""
EM = COMMON + """integrator = steep
nsteps = 10000
emtol = 1000
emstep = 0.01
constraints = none
fourierspacing = 0.12
pme-order = 4
ewald-rtol = 1e-5
"""
MD = COMMON + """integrator = md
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
gen-seed = 1641
continuation = {continuation}
fourierspacing = {spacing}
pme-order = {order}
ewald-rtol = {rtol}
"""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(folder: Path, label: str, command: list[str], *, stdin: str | None = None,
        env: dict[str, str] | None = None, timeout: int = 1200) -> str:
    result = subprocess.run(command, cwd=folder, input=stdin, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    (folder / f"{label}.stdout").write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"{label} rc={result.returncode}: {result.stdout[-2000:]}")
    return result.stdout


def grompp(folder: Path, label: str, mdp: str, gro: str, *, cpt: str | None = None,
           preion: bool = False, trace_charge: bool = False) -> None:
    command = [str(GMX), "grompp", "-f", mdp, "-c", gro, "-p", "topol.top",
               "-o", f"{label}.tpr"]
    if cpt:
        command += ["-t", cpt]
    if preion or trace_charge:
        command += ["-maxwarn", "1"]
    output = run(folder, f"grompp_{label}", command, timeout=180)
    warnings = output.count("WARNING ")
    if trace_charge:
        matches = re.findall(r"System has non-zero total charge:\s*([-+\d.eE]+)", output)
        if (warnings != 1 or len(matches) != 1 or abs(float(matches[0])) >= 1e-3 or
                "You are using Ewald electrostatics in a system with net charge" not in output):
            raise RuntimeError(f"unexpected membrane grompp charge/warnings: {matches}, {warnings}")
    elif preion:
        if warnings > 1 or (warnings == 1 and
                            "You are using Ewald electrostatics in a system with net charge" not in output):
            raise RuntimeError(f"unexpected preion grompp warning: {warnings}")
    elif warnings:
        raise RuntimeError(f"unexpected grompp warning: {warnings}")


def build_water(folder: Path) -> tuple[str, str]:
    (folder / "topol.top").write_text(
        '#include "amber14sb.ff/forcefield.itp"\n'
        '#include "amber14sb.ff/tip3p.itp"\n'
        '#include "amber14sb.ff/ions_tip3p.itp"\n'
        '[ system ]\nTIP3P saline\n[ molecules ]\n')
    run(folder, "solvate", [str(GMX), "solvate", "-cs", "spc216.gro", "-box",
                            "4.8", "4.8", "4.8", "-o", "solv.gro", "-p", "topol.top"])
    return "solv.gro", "SOL\n"


def build_dna(folder: Path) -> tuple[str, str]:
    url = "https://files.rcsb.org/download/1BNA.pdb"
    with urlopen(url, timeout=45) as response:
        raw = response.read()
    (folder / "source-1bna.pdb").write_bytes(raw)
    lines = []
    for line in raw.decode("ascii", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM  ", "TER   ")):
            lines.append(line)
    (folder / "dna.pdb").write_text("\n".join(lines + ["END"]) + "\n")
    run(folder, "pdb2gmx", [str(GMX), "pdb2gmx", "-f", "dna.pdb", "-o", "dna.gro",
                            "-p", "topol.top", "-ff", "charmm27", "-water", "tip3p",
                            "-ignh", "-ter"], stdin="2\n4\n2\n4\n", timeout=180)
    run(folder, "editconf", [str(GMX), "editconf", "-f", "dna.gro", "-o", "box.gro",
                             "-c", "-d", "1.2", "-bt", "cubic"])
    run(folder, "solvate", [str(GMX), "solvate", "-cp", "box.gro", "-cs", "spc216.gro",
                            "-o", "solv.gro", "-p", "topol.top"])
    return "solv.gro", "SOL\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("water", "dna", "membrane"))
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    folder = args.root / args.case
    if args.case == "membrane":
        if not (folder / "source.gro").is_file() or not (folder / "topol.top").is_file():
            raise RuntimeError("membrane source.gro and standalone topol.top must be staged first")
    else:
        folder.mkdir(parents=True, exist_ok=False)
    try:
        if args.case == "water":
            start_gro, ion_group = build_water(folder)
        elif args.case == "dna":
            start_gro, ion_group = build_dna(folder)
        else:
            start_gro, ion_group = "source.gro", ""
        if ion_group:
            (folder / "ions.mdp").write_text(EM)
            grompp(folder, "ions", "ions.mdp", start_gro, preion=True)
            run(folder, "genion", [str(GMX), "genion", "-s", "ions.tpr", "-o",
                                   "ionized.gro", "-p", "topol.top", "-pname", "NA",
                                   "-nname", "CL", "-neutral", "-conc", "0.15"],
                stdin=ion_group, timeout=180)
            start_gro = "ionized.gro"
        (folder / "em.mdp").write_text(EM)
        grompp(folder, "em", "em.mdp", start_gro, trace_charge=args.case == "membrane")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu),
               "OMP_NUM_THREADS": "1", "GMX_MAXBACKUP": "-1"}
        run(folder, "mdrun_em", [str(GMX), "mdrun", "-s", "em.tpr", "-deffnm", "em",
                                 "-ntmpi", "1", "-ntomp", "1", "-nb", "gpu", "-pme", "cpu",
                                 "-bonded", "cpu", "-update", "cpu", "-notunepme", "-pin", "off"],
            env=env, timeout=1800)
        (folder / "eq.mdp").write_text(MD.format(
            steps=5000, gen_vel="yes", continuation="no", spacing="0.12", order=4,
            rtol="1e-5"))
        grompp(folder, "eq", "eq.mdp", "em.gro", trace_charge=args.case == "membrane")
        run(folder, "mdrun_eq", [str(GMX), "mdrun", "-s", "eq.tpr", "-deffnm", "eq",
                                 "-ntmpi", "1", "-ntomp", "1", "-nb", "gpu", "-pme", "gpu",
                                 "-bonded", "cpu", "-update", "gpu", "-notunepme",
                                 "-pin", "off"], env=env, timeout=1800)
        hashes = {}
        for engine, spacing, order, rtol in (
            ("stock", "0.04", 4, "1e-6"),
            ("spiral", "0.16", 6, "1e-5"),
        ):
            (folder / f"{engine}.mdp").write_text(MD.format(
                steps=50000, gen_vel="no", continuation="yes", spacing=spacing,
                order=order, rtol=rtol))
            grompp(folder, engine, f"{engine}.mdp", "eq.gro", cpt="eq.cpt",
                   trace_charge=args.case == "membrane")
            hashes[f"{engine}_tpr"] = sha(folder / f"{engine}.tpr")
        atom_count = int((folder / "eq.gro").read_text().splitlines()[1])
        result = {"schema": "spiral.md.crossclass-preparation/v1", "status": "PREPARED",
                  "case": args.case, "atoms": atom_count, "source_sha256": sha(folder / (
                      "source-1bna.pdb" if args.case == "dna" else
                      "source.gro" if args.case == "membrane" else "solv.gro")),
                  "topology_sha256": sha(folder / "topol.top"), "tpr_sha256": hashes,
                  "charge_warning_exception": "abs(q) < 0.001 e; Ewald warning only"
                  if args.case == "membrane" else None,
                  "equilibration": "10 ps NVT smoke only; not a production ensemble"}
        (folder / "preparation-result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    except Exception as error:
        (folder / "preparation-failure.json").write_text(json.dumps(
            {"status": "PREPARATION_FAIL", "case": args.case, "error": str(error)},
            indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
