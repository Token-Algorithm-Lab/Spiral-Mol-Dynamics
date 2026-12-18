#!/usr/bin/env python3
"""Minimal stock-OpenMM FcRn CUDA smoke benchmark.

This intentionally avoids the segmented production runner.  It builds a small
explicit-solvent system from one FcRn structure, minimizes, runs a short NVT
trajectory, and writes a machine-readable timing receipt.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any

import openmm
from openmm import XmlSerializer
from openmm import app, unit


STANDARD_RESIDUES = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}


def atom_count(topology: app.Topology) -> int:
    return sum(1 for _ in topology.atoms())


def keep_first_polymer_complex(modeller: app.Modeller, keep_chains: set[str]) -> None:
    delete_atoms = []
    for chain in modeller.topology.chains():
        keep_chain = chain.id in keep_chains
        for residue in chain.residues():
            keep_residue = residue.name in STANDARD_RESIDUES
            if not keep_chain or not keep_residue:
                delete_atoms.extend(list(residue.atoms()))
    if delete_atoms:
        modeller.delete(delete_atoms)


def build_system(args: argparse.Namespace) -> tuple[app.Modeller, openmm.System]:
    if args.load_prepared_pdb and args.load_system_xml:
        pdb = app.PDBFile(str(args.load_prepared_pdb))
        system = XmlSerializer.deserialize(args.load_system_xml.read_text())
        return app.Modeller(pdb.topology, pdb.positions), system

    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    keep_chains = set(args.chains.split(","))
    if args.fix_missing_atoms:
        from pdbfixer import PDBFixer

        fixer = PDBFixer(filename=str(args.structure))
        chain_ids = [chain.id for chain in fixer.topology.chains()]
        remove_indices = [index for index, chain_id in enumerate(chain_ids) if chain_id not in keep_chains]
        if remove_indices:
            fixer.removeChains(remove_indices)
        fixer.findMissingResidues()
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.removeHeterogens(False)
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(args.ph)
        modeller = app.Modeller(fixer.topology, fixer.positions)
    else:
        pdbx = app.PDBxFile(str(args.structure))
        modeller = app.Modeller(pdbx.topology, pdbx.positions)
        keep_first_polymer_complex(modeller, keep_chains)
        modeller.addHydrogens(forcefield, pH=args.ph)
    if args.padding_nm > 0:
        modeller.addSolvent(
            forcefield,
            model="tip3p",
            padding=args.padding_nm * unit.nanometer,
            ionicStrength=args.ionic_strength_molar * unit.molar,
        )

    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME if args.padding_nm > 0 else app.NoCutoff,
        nonbondedCutoff=args.nonbonded_cutoff_nm * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        ewaldErrorTolerance=0.0005,
    )
    if args.save_prepared_pdb:
        args.save_prepared_pdb.parent.mkdir(parents=True, exist_ok=True)
        with args.save_prepared_pdb.open("w") as handle:
            app.PDBFile.writeFile(modeller.topology, modeller.positions, handle)
    if args.save_system_xml:
        args.save_system_xml.parent.mkdir(parents=True, exist_ok=True)
        args.save_system_xml.write_text(XmlSerializer.serialize(system))
    return modeller, system


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    modeller, system = build_system(args)
    build_s = time.perf_counter() - t0

    integrator = openmm.LangevinMiddleIntegrator(
        args.temperature_k * unit.kelvin,
        args.friction_per_ps / unit.picosecond,
        args.timestep_fs * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(args.seed)
    platform = openmm.Platform.getPlatformByName(args.platform)
    properties = {}
    if args.platform == "CUDA":
        properties = {"DeviceIndex": str(args.device), "Precision": args.precision}

    simulation = app.Simulation(modeller.topology, system, integrator, platform, properties)
    simulation.context.setPositions(modeller.positions)

    t_min = time.perf_counter()
    simulation.minimizeEnergy(maxIterations=args.minimize_iterations)
    minimize_s = time.perf_counter() - t_min
    state0 = simulation.context.getState(getEnergy=True)
    e0 = state0.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    simulation.context.setVelocitiesToTemperature(args.temperature_k * unit.kelvin, args.seed)
    t_run = time.perf_counter()
    simulation.step(args.steps)
    run_s = time.perf_counter() - t_run
    state1 = simulation.context.getState(getEnergy=True, getVelocities=False)
    e1 = state1.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    simulated_ns = args.steps * args.timestep_fs / 1_000_000.0
    return {
        "schema": "spiral.fcrn-openmm-smoke.v0.1",
        "status": "pass",
        "structure": str(args.structure),
        "load_prepared_pdb": str(args.load_prepared_pdb) if args.load_prepared_pdb else None,
        "load_system_xml": str(args.load_system_xml) if args.load_system_xml else None,
        "save_prepared_pdb": str(args.save_prepared_pdb) if args.save_prepared_pdb else None,
        "save_system_xml": str(args.save_system_xml) if args.save_system_xml else None,
        "chains": args.chains,
        "openmm_version": openmm.__version__,
        "platform": args.platform,
        "precision": args.precision if args.platform == "CUDA" else None,
        "device": args.device if args.platform == "CUDA" else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "atoms": atom_count(modeller.topology),
        "forces": [type(system.getForce(i)).__name__ for i in range(system.getNumForces())],
        "temperature_k": args.temperature_k,
        "timestep_fs": args.timestep_fs,
        "steps": args.steps,
        "simulated_ns": simulated_ns,
        "build_s": build_s,
        "minimize_s": minimize_s,
        "run_s": run_s,
        "total_s": build_s + minimize_s + run_s,
        "ns_per_day": simulated_ns / run_s * 86400 if run_s > 0 else math.nan,
        "potential_energy_after_min_kj_mol": e0,
        "potential_energy_after_run_kj_mol": e1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure", type=Path, default=Path("data/fcrn/structures/6C97.cif"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/fcrn_openmm_smoke/smoke_status.json"))
    parser.add_argument("--load-prepared-pdb", type=Path)
    parser.add_argument("--load-system-xml", type=Path)
    parser.add_argument("--save-prepared-pdb", type=Path)
    parser.add_argument("--save-system-xml", type=Path)
    parser.add_argument("--chains", default="A,B", help="Comma-separated chain IDs to keep; default first FcRn alpha/beta2m copy.")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--minimize-iterations", type=int, default=500)
    parser.add_argument("--timestep-fs", type=float, default=2.0)
    parser.add_argument("--temperature-k", type=float, default=310.0)
    parser.add_argument("--friction-per-ps", type=float, default=1.0)
    parser.add_argument("--ph", type=float, default=6.0)
    parser.add_argument("--padding-nm", type=float, default=0.8)
    parser.add_argument("--ionic-strength-molar", type=float, default=0.15)
    parser.add_argument("--nonbonded-cutoff-nm", type=float, default=1.0)
    parser.add_argument("--platform", default="CUDA")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--precision", default="mixed")
    parser.add_argument("--seed", type=int, default=91001)
    parser.add_argument("--fix-missing-atoms", action="store_true")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = run(args)
    except Exception as exc:
        payload = {
            "schema": "spiral.fcrn-openmm-smoke.v0.1",
            "status": "fail",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if payload["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
