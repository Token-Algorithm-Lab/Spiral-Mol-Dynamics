---
name: spiral-md
description: Run prepared molecular-dynamics systems with Spiral-MD through the Spiral-FMMG MCP, retrieve trajectories, and analyze structural dynamics. Use for MD execution and trajectory interpretation, not molecule generation or binding-affinity prediction.
---

# Spiral-MD

Use the connected Spiral-FMMG service. The client reasons and interprets;
the server prepares execution plans, schedules compute, and delivers artifacts.

## What the calling agent does

Read `fmmg_get_started` with `skill: "spiral-md"`, then `fmmg_get_skill`
with `name: "spiral-md"`. Read the live `operation_contracts` and the
published `references/prepared-system.md` before composing inputs. The tool
`spiral_md` is available only after this Skill's server adapter is installed;
if it is absent, report that deployment is needed rather than inventing a call.

Keep one campaign and preserve the original Target Profile, candidate IDs,
coordinate-frame identity, and preparation provenance. A generated SDF or raw
PDB is not a prepared MD system. Request preparation if the registered TPR
and preparation manifest are missing. Do not silently invent ligand parameters,
protonation states, membrane placement, equilibration, or force-field choices.

Use `preflight` to inspect the registered engine and prepared system. For a
simulation, validate with the same `simulate` request and `dry_run: true`,
then execute the user's requested duration with `dry_run: false` and a campaign.
Do not reinterpret a PLANNED job as dispatched compute. The live profile
defines the permitted duration and supported ensemble; do not substitute
stock GROMACS, CPU-PME, or an experimental integrator on failure.

Query `fmmg_get_job` for the returned job ID. Once COMPLETE, read the delivery
receipt before interpreting the trajectory. Use `analyze` on the simulation's
receipt URI for aligned protein RMSD/RMSF, with explicit selections when
the system is not a conventional protein. Fetch larger files with
`fmmg_fetch_delivery`; use `fmmg_read_job_file` for small text or diagnostics.

Report the engine/build identity, actual device/layout, simulated duration,
completion and warning evidence, and analysis selections. Distinguish sampled
pocket motion from binding affinity, residence time, equilibrium populations,
or experimentally verified activity. Do not claim convergence from one short run.

## Deliverables (client contract)

Every completed operation returns a `spiral.fmmg.delivery.v1` manifest.
Preflight delivers the observed TPR contract and engine component hashes.
Simulation delivers a lineage-bearing receipt, topology/TPR, coordinates,
trajectory, energy file, and logs. Analysis delivers frame-wise protein RMSD,
aligned selected-atom RMSF, selections, sampling coverage, and limitations.
Large binary outputs remain server artifacts with resolvable `job://` references;
the user does not need SSH access or a server filesystem path.
