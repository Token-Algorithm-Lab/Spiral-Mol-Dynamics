# Prepared systems and operation contract

The running service's `operation_contracts` is authoritative. This adapter
starts from prepared systems; automatic protein/ligand parameterization and
equilibration are not implemented by this first release.

## Prepared-system manifest

Register the manifest and binary TPR using the gateway's existing artifact
upload tools. URI values must resolve through that artifact store, never a
client-supplied executable or arbitrary server path.

```json
{
  "schema": "spiral.md.prepared-system.v1",
  "target_profile": "job://QUALIFY-JOB/target/target_profile.json",
  "tpr": "artifact://REGISTERED-SYSTEM/input.tpr",
  "tpr_sha256": "64-lowercase-hex-characters",
  "engine_profile": "administrator-registered-profile-id",
  "coordinate_frame": "qualified-complex-original-frame",
  "candidate_ids": ["candidate-001"],
  "preparation": {
    "force_field": "record-the-actual-force-field-and-water-model",
    "protonation": "record-the-preparation-source",
    "equilibration": "record-the-completed-equilibration-artifact"
  }
}
```

`target_profile` must match the explicit request reference. Hashes and TPR
settings are checked; preparation labels are declarations, not independent
validation of chemical correctness. Candidate IDs may be empty for apo systems.

## Calls after installation

```json
{
  "action": "simulate",
  "campaign": "FcRn-pocket-dynamics",
  "dry_run": true,
  "parameters": {
    "prepared_system": "artifact://REGISTERED-SYSTEM/prepared.json",
    "target_profile": "job://QUALIFY-JOB/target/target_profile.json",
    "duration_ns": 0.1
  }
}
```

Repeat with `dry_run: false` only for user-authorized compute. The profile
limits allowed step counts, integrator, temperature/pressure coupling, and PME
orders. Duration must be an integer number of integration steps, within the
prepared TPR's available steps, and produce at least two coordinate frames.
This adapter does not change the TPR or discard constraints to fit a GPU path.

`preflight` takes the same two input references without `duration_ns` and runs
CPU-only engine/TPR inspection. `simulate` additionally accepts `gpus: 1`,
`gpu_devices` (one device, optional; usually let the scheduler choose), and
`delivery: "url"|"embedded"|"both"`. No client-defined shell flags or environment
variables are accepted.

`analyze` takes `simulation: "job://SIMULATION-JOB/md/md_receipt.json"`,
optional `selection` (default `protein and name CA`), and optional `stride`
(default 1). It requires a COMPLETE Spiral-MD simulation and uses only that
job's verified topology and trajectory. Fits each sampled frame to the first
sampled frame before RMSD/RMSF. These are structural observations, not pocket
volume, ligand affinity, or a demonstration of equilibrium convergence.

The initial backend is one local GPU per simulation. It shares FMMG's existing
GPU admission queue. H100/Slurm routing, multi-GPU execution, checkpoint resume,
automatic preparation, replica orchestration, and specialized pocket analysis
are follow-on integrations, not currently supported operations.
