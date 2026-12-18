from __future__ import annotations

import json
import hashlib
import importlib.util
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .artifacts import ArtifactError, ArtifactStore


class AdapterError(ValueError):
    pass


def public_operation_contracts(skill: str) -> dict[str, Any]:
    common = {
        "smoke": {"adapter": "worker", "required": [], "optional": []},
        "status": {"adapter": "immediate", "required": ["job_id"], "optional": []},
    }
    specific: dict[str, dict[str, Any]] = {
        "spiral-flowr-generate": {
            "plan": {"adapter": "alias", "alias_of": "generate", "notes": "A dry run of this Skill's executing operation: it builds the plan and dispatches nothing. The same request as generate with dry_run=true, and the same job."},
            "generate": {
                "adapter": "worker",
                "required": [],
                "required_any_of": [["target_profile"], ["target"]],
                "optional": ["target_profile", "target", "strict", "delivery", "gallery", "checkpoint", "arch", "pocket_type", "data_path", "dataset", "num_heavy_atoms", "seed", "gpus", "gpu_devices", "num_workers", "sample_count", "batch_cost", "performance_mode", "cut_pocket", "pocket_cutoff", "filter_valid_unique", "save_file", "categorical_strategy", "sample_mol_sizes", "integration_steps", "max_sample_iter", "coord_noise_std", "save_trajectory"],
                "gpu_parameters": {
                    "gpus": "Must be 1 (the default). This single-worker gateway does not launch one process per shard; the underlying --gpus flag is a dataset shard count, not a physical GPU count. Values above 1 are refused to prevent silently generating only shard 0.",
                    "gpu_devices": "Optional single physical CUDA GPU index as a string, for example '0'. Omit to let the gateway place the job. A comma-separated multi-device mask is not supported for this single-process operation.",
                    "evidence": "Dispatch/status/get_job expose gpu_placement from gateway admission. After execution, the generate-flowr step records cuda_visible_devices from the actual child launch environment, and result.resolved_performance records effective mode/batch_cost/admission. Placement alone is scheduling evidence, not proof of GPU utilization or peak memory.",
                },
                "artifact_uri_fields": ["checkpoint", "data_path", "target_profile"],
                "progress": ("A running generation job reports its own progress in the job status: "
                             "fmmg_get_job, this tool's action=status, fmmg_list_jobs and the HTTP "
                             "status snapshot all return a `progress` block while the job is "
                             "QUEUED or RUNNING, with phase, percent, batch/batches_total, "
                             "sampled_molecules/requested_molecules, elapsed_s and eta_s. The "
                             "dispatch reply carries `watch` naming the call to repeat and the "
                             "cadence, because showing the run while it runs is part of the "
                             "operation rather than something the caller has to think of: start "
                             "the loop as soon as a non-terminal reply arrives, without being "
                             "asked. Read the `progress` block; do not parse the step's stdout "
                             "(block-buffered) or its stderr (a tqdm bar whose denominator is "
                             "batches, not molecules)."),
                "input_lookup_order": [
                    "1. an explicit target_profile reference",
                    "2. a `target` hint matched against the server's qualified targets",
                    "3. with nothing supplied, the single eligible qualified target on the server",
                ],
                "notes": "Product generation requires a current FROZEN Target Profile, with Gate 1 PASS or an explicitly approved CONDITIONAL and complete deposited-to-generation pocket coverage. This identity gate applies to plans and execution even when strict=false; raw pdb/ligand/residues inputs cannot replace qualification. Use the lower-level generation script for separate research runs. strict=true additionally refuses an ambiguous target hint. For a real run set dry_run=false and name a campaign; dry_run=true only creates a PLANNED job. This gateway launches one generation process: gpus must be 1 (default) because the underlying flag is a dataset shard count, not a physical GPU count. Pin one physical card with gpu_devices='0', or omit it for gateway placement; multi-device masks are refused. The job's gpu_placement records admission, and the finished generate-flowr step records its child CUDA_VISIBLE_DEVICES mask. performance_mode=throughput (default) keeps batch_cost=8 and shared GPU admission; performance_mode=latency chooses batch_cost=32 when omitted and reserves an eligible GPU exclusively. An explicit batch_cost>8 also requires exclusive admission. The latency setting has a 6VGL/3090 K=256 speed measurement, not a universal quality or K=2000 guarantee: do a target/device smoke before scale-up. gallery=false skips optional gallery post-processing. delivery=url (default) returns clickable addresses; embedded returns bytes; both offers both.",
            },
            "resume": {"adapter": "agent-required"},
            "aggregate": {"adapter": "agent-required"},
        },
        "spiral-fmmg-chem-screen": {
            "plan": {"adapter": "alias", "alias_of": "screen", "notes": "A dry run of this Skill's executing operation: it builds the plan and dispatches nothing. The same request as screen with dry_run=true, and the same job."},
            "screen": {
                "adapter": "worker",
                "required": [],
                "required_any_of": [["input"], ["db"]],
                "optional": ["input", "train_reference", "screened_k", "expect_raw", "gate2_status", "stop_after", "target_id", "target_profile", "interaction_queries", "policy_overrides", "delivery", "gallery", "gallery_limit"],
                "artifact_uri_fields": ["db", "config", "input", "train_reference", "target_profile"],
                "policy_overrides": ("Moves named hard windows for this run only, e.g. {\"mw_max\": 900}. The applied values and the values they replaced are shipped in applied_policy.json. Every report carries hard_window_audit - each window beside the cohort's observed range and the count it rejects - and a verdict naming the window when one window rejects the whole cohort."),
                "notes": "Nothing has to be prepared in advance: the cohort (`input`, .smi / .sdf / .jsonl) is the only real input, and it is enough on its own. A screening database is created for the run - the funnel owns its schema - so pass `db` only to continue an earlier screening state, and then it is staged as a working copy so the original is never mutated in place. With no `config` the shared permissive default policy applies (no property window inherited from any target; `resolution.config` and `applied_policy.json` say so) and the run reports every value it had to derive. The screened cohort is everything that passes the cheap filters - nothing is dropped to satisfy a size, and no config value caps it. screened_k, when supplied, only marks a shortlist inside that cohort (reported as shortlisted_n); the molecules outside it stay screened and accepted. stop_after=ranked or selected adds a portfolio and therefore requires gate2_status=PASS. The finished cohort is delivered with the same delivery modes as generation (delivery=url default returns clickable download addresses, delivery=embedded puts the bytes in the reply, delivery=both does either) and a browsable 2D gallery of the cohort is built automatically and merged into the delivery, so delivery.presentation.url opens the result in a browser panel. gallery=false skips it; gallery_limit caps how many molecules the gallery shows. `interaction_queries` is a list of {residue:'A:57', type:'hbond', action:'REQUIRE'} - the only three keys, plus optional id, distance_max_A, angle_min_deg and hydrogen_distance_max_A. `type` is hbond|salt_bridge|hydrophobic|pi_stacking|cation_pi; `action` is REQUIRE|PREFER|REPORT. There is no `mode` key, and an unknown key is refused at plan time. `residue` is the prepared-receptor number (the unique key in the Target Profile's pocket.residues.",
            },
            "resume": {"adapter": "agent-required"},
        },
        "spiral-fmmg-pbpk": {
            "screen": {
                "adapter": "worker",
                "required": [],
                "required_any_of": [["params"], ["admet_table"]],
                "optional": ["params", "admet_table", "template", "scenario", "label", "delivery", "report"],
                "artifact_uri_fields": ["params", "admet_table", "template"],
                "notes": "Runs one fixed PBPK template across a molecule batch and delivers the ranked relative exposure with a mechanism gate. `params` is a CSV carrying one row per molecule with its structure-derived and ADMET-predicted parameters (id, smiles, mw_gmol, clogp, fu, fu_ratio, clint, clint_ratio, cyp3a4_substrate, clint_clipped). `template` defaults to the bundled Midazolam snapshot (CYP3A4 substrate); `scenario` picks one of its dose scenarios (default 20 = po 20 mg tablet). Each molecule re-parameterises the template from these values, scaled relative to the reference compound so the template keeps its clinical calibration. The report marks every molecule whose predicted CYP3A4-substrate probability is below the gate: those numbers are structural extrapolations, not exposure predictions. Results are comparative, never a dose prediction. Give `params` and this Skill uses your table as-is; give `admet_table` (the panel from spiral-fmmg-admet:predict) and it derives `params` itself with RDKit plus those predictions. It does not run ADMET-AI: one producer for the panel. The ADMET table must carry the reference compound (Cc1ncc2n1-c1ccc(Cl)cc1C(c1ccccc1F)=NC2, midazolam) because every ratio here is relative to it, and it must carry PPBR_AZ, Clearance_Hepatocyte_AZ, CYP3A4_Substrate_CarbonMangels, Half_Life_Obach, VDss_Lombardo and Bioavailability_Ma - a table missing any of those is refused with the list rather than half-derived.",
            },
            "simulate": {
                "adapter": "worker",
                "required": [],
                "optional": ["model", "spec", "parameters", "label", "delivery", "report"],
                "artifact_uri_fields": ["model", "spec"],
                "notes": "Runs one Open Systems Pharmacology (PK-Sim model) simulation and delivers the concentration-time curve with its PK numbers and provenance. Supply `model` (a .pkml, artifact:// or local://) or omit it to run the bundled Aciclovir example. Parameter overrides and the requested window come either inlined in `parameters` or from a JSON `spec` artifact: parameter_overrides matched by OSP wildcard path (no match is a hard error), optional outputs list, simulation_time with value/unit/step. `label` names the delivery and the report. report=false skips the self-contained HTML page. Delivery follows the same modes as generation (url default / embedded / both) and every run merges delivery.presentation, so the caller opens one page instead of parsing CSVs. Results are model-based predictions, never measured concentrations.",
            },
        },
        "spiral-fmmg-local-gallery": {
            "build": {
                "adapter": "worker",
                "required": ["target_id"],
                # A client reading `required` should see parameter names, not a sentence.
                "required_any_of": [["annotations"], ["smiles_file"]],
                "optional": ["annotations", "smiles_file", "sdf", "run_id", "source_note",
                             "context_note", "evidence_note", "limit", "delivery"],
                "artifact_uri_fields": ["annotations", "smiles_file", "sdf"],
                "notes": "Builds the browsable 2D gallery. Supply exactly one of annotations (JSONL) or smiles_file. delivery=url (default) / embedded / both, as everywhere else.",
            },
            "validate": {"adapter": "worker", "required": ["package"], "optional": [], "artifact_uri_fields": ["package"]},
        },
        "spiral-fmmg-local-lead-optimize": {
            "plan": {"adapter": "alias", "alias_of": "optimize", "notes": "A dry run of this Skill's executing operation: it builds the plan and dispatches nothing. The same request as optimize with dry_run=true, and the same job."},
            "optimize": {
                "adapter": "worker",
                "required": ["spec"],
                # The parent may arrive as SMILES, as an SDF/MOL/MOL2 structure, or as a
                # picture of it - whichever form the chemist happens to have.
                "optional": ["parent_smiles", "parent_structure", "parent_record_index",
                             "parent_record_title", "parent_image", "admet_table", "target_id",
                             "delivery", "gallery", "gallery_limit"],
                "artifact_uri_fields": ["spec", "parent_structure", "parent_image", "admet_table"],
                "notes": "Enumerate and rank analogs around a declared parent while requiring the fixed core. The parent can be supplied as parent_smiles, as an SDF/SD/MOL/MOL2 file (parent_structure, with parent_record_index or parent_record_title for multi-record files), or as an image (parent_image). Reading a molecule out of a picture is the molecule-image-to-smiles Skill's job, not this server's: a vision-capable caller transcribes the drawing, then this operation validates it by rendering the SMILES back and records the picture hash, the SMILES and the reverse rendering together. An image with no SMILES is refused with that instruction; there is deliberately no server-side recogniser. Every candidate carries its cohort, descriptors, alerts and Pareto flag. The cohort rule is written in terms of ADMET endpoints, and this Skill does not compute them: the run writes `admet_input.smi` (candidate SMILES plus id), you run `spiral-fmmg-admet:predict` over that file, and you pass its predictions back as `admet_table`. One owner for the numbers, and the same panel can be reused across optimisation runs instead of being predicted again. Without a table every candidate is reported NOT_EVALUATED rather than quietly ranked on descriptors alone. A table missing the parent, or repeating a SMILES, is refused: the first makes the parent-relative deltas meaningless and the second would multiply the matrix. delivery=url (default) returns clickable addresses, embedded returns the bytes, both does either; a browsable gallery is built automatically and merged into delivery.presentation.url.",
            },
        },
        "spiral-fmmg-patent-sar": {
            "ingest": {
                "adapter": "worker",
                "required": ["pdf"],
                "optional": ["dpi", "max_pages", "ocr", "ocr_lang", "delivery"],
                "artifact_uri_fields": ["pdf"],
                "notes": ("Turn one patent PDF into per-page text and page images. `pdf` is the "
                          "uploaded PDF artifact. `dpi` (50-600, default 200) sets the page-image "
                          "resolution; `max_pages` (1-1000, default 200) caps how many pages are "
                          "rendered and the manifest says `truncated` when the cap was hit. The "
                          "delivery carries manifest.json plus one page_*.txt under text/ and one "
                          "page_*.png under pages/. The server does not read the patent here: "
                          "extracting structures and activities from those pages is the caller's "
                          "job, and molecule-image-to-smiles:validate-transcription is the operation "
                          "for checking a reading and rendering it back."),
            },
            "analyze-sar": {
                "adapter": "worker",
                "required": ["table"],
                "optional": ["title", "delivery"],
                "artifact_uri_fields": ["table"],
                "notes": ("Consume a caller-assembled SAR table (schema spiral.fmmg.sar-table.v1, "
                          "contract in references/sar-table-contract.md) and produce the normalized "
                          "table, Bemis-Murcko scaffold clusters, the substituent (R-group) "
                          "decomposition, single-position matched pairs, RDKit descriptors and a "
                          "self-contained report.html. `title` overrides the table's own title. "
                          "Compounds with an invalid SMILES are kept and flagged INVALID_SMILES, "
                          "never dropped. This is a structural and SAR summary of what the patent "
                          "states, not a predicted or measured binding result."),
            },
        },
        "spiral-fmmg-target-qualify": {
            "validate": {"adapter": "worker", "required": ["profile"], "optional": ["for_execution"], "artifact_uri_fields": ["profile"]},
            "qualify": {
                "adapter": "worker",
                "required": ["pdb_id"],
                "notes": ("A peptide reference ligand is a polymer: it is recorded as ATOM and has no "
                          "chemical-component entry, so it can never be found among the HETATM "
                          "candidates. Name it with ligand_polymer_chain (and optionally "
                          "ligand_residue_range, for example 1-37); its own chain is then excluded "
                          "from the pocket and from the receptor. A refusal that says "
                          "NO_PLAUSIBLE_LIGAND while the entry clearly has a bound peptide means "
                          "exactly this."),
                "optional": [
                    "ligand_ccd", "ligand_chain", "ligand_seq_id", "ligand_polymer_chain",
                    "ligand_residue_range", "receptor_chains", "pocket_cutoff",
                    "assembly_id", "target_name", "gene_id", "organism", "target_class", "modulation",
                    "mechanism_hypothesis", "functional_readout", "tpp_route", "tpp_format",
                    "approval_scope", "approval_source", "approval_date", "k", "use_cache",
                ],
                "artifact_uri_fields": [],
            },
        },
        "spiral-schrodinger-glide": {
            "preflight": {"adapter": "worker", "required": [], "optional": []},
            "prepare-receptor": {"adapter": "worker", "required": ["run_id", "input"], "optional": ["ph", "fill_sidechains", "no_epik", "no_impref", "keep_far_waters"], "artifact_uri_fields": ["input"]},
            "prepare-ligands": {"adapter": "worker", "required": ["run_id", "input"], "optional": ["mode", "ionization", "ph", "ph_tolerance", "max_stereoisomers", "respect_3d_chirality"], "artifact_uri_fields": ["input"]},
            "grid": {"adapter": "worker", "required": ["run_id", "receptor", "center"], "optional": ["inner_box", "outer_box"], "artifact_uri_fields": ["receptor"], "notes": "receptor must be a job:// output of a COMPLETE Glide prepare-receptor run with docking-ready coordinate evidence; grid center must lie near its prepared protein"},
            "dock": {"adapter": "worker", "required": ["run_id", "grid", "ligands"], "optional": ["precision", "docking_method", "poses_per_ligand", "no_collect"], "artifact_uri_fields": ["grid", "ligands"]},
            "collect": {"adapter": "worker", "required": ["run_id", "pose_viewer"], "optional": [], "artifact_uri_fields": ["pose_viewer"]},
            "validate-run": {"adapter": "worker", "required": ["run_root"], "optional": ["allow_dry_run"], "artifact_uri_fields": ["run_root"]},
        },
        "spiral-fmmg-admet": {
            "predict": {
                "adapter": "worker",
                "required": ["molecules"],
                "optional": ["id_column", "smiles_column", "label", "delivery"],
                "artifact_uri_fields": ["molecules"],
                "notes": (
                    "Run the ADMET-AI panel over one molecule list and return the predictions as "
                    "a table. `molecules` is a CSV/TSV with a SMILES column or a .smi/.txt list of "
                    "`SMILES [id]` lines; `id_column` and `smiles_column` rename the CSV columns "
                    "if they are not `id` and `smiles` (matching is case-insensitive). One row "
                    "comes back per input molecule, in input order, with a null where the model "
                    "returned NaN. The record names `headline_endpoints` - BBB_Martins, hERG, "
                    "ClinTox, DILI, AMES, Pgp_Broccatelli - so a caller does not have to know the "
                    "library's column names, but the whole panel is delivered: nothing is dropped "
                    "to match what one deployment happens to read. Every file carries "
                    "`admet_ai_version`, because two tables from different versions are not "
                    "comparable. These are model predictions, not measurements, and this Skill "
                    "applies no thresholds - deciding what is unacceptable is a policy decision "
                    "that belongs with the policy."),
            },
        },
        "molecule-image-to-smiles": {
            "validate-transcription": {
                "adapter": "worker",
                "required": ["smiles", "molecule_id"],
                "optional": ["source_image", "confidence", "stereo_status", "visual_match",
                             "note", "delivery"],
                "artifact_uri_fields": ["source_image"],
                "notes": (
                    "Check a structure transcription and render it back for the caller to "
                    "compare. `smiles` is the reading, `molecule_id` names it, and "
                    "`source_image` is the picture it was read from - upload it if you have "
                    "it, because the record then carries the image's sha256 and the check is "
                    "traceable to a specific drawing. The server does NOT compare the picture "
                    "with the render: recognition belongs to the calling agent, and so does "
                    "the final judgement. What it does is the part that needs RDKit - parse "
                    "and sanitise the SMILES, canonicalise it (isomeric and connectivity "
                    "forms), compute InChI/InChIKey, formula, exact mass, ring and heavy-atom "
                    "counts, warn about unassigned tetrahedral or double-bond stereo, "
                    "multi-component structures and nonzero formal charge, and refuse a "
                    "transcription that contradicts its own labels (`stereo_status=confirmed` "
                    "while RDKit finds unassigned stereo, or `confidence=high` while "
                    "`visual_match` is not `confirmed`). The delivery carries the record JSON "
                    "plus reverse-rendered SVG and PNG, a .mol and a .sdf, so the caller can "
                    "put the picture and the render side by side and record the verdict in "
                    "`visual_match` (pending|confirmed|mismatch|ambiguous) on a follow-up call."),
            },
        },
    }
    return {**common, **specific.get(skill, {})}


@dataclass(frozen=True)
class ExecutionStep:
    name: str
    argv: tuple[str, ...]
    cwd: Path
    timeout_seconds: int = 180
    environment: dict[str, str] = field(default_factory=dict)
    # A soft step is post-processing that must not invalidate the work already done: a
    # presentation gallery failing should not turn a successful generation into FAILED.
    soft: bool = False

    def private_record(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "argv": list(self.argv),
            "cwd": str(self.cwd),
            "timeout_seconds": self.timeout_seconds,
            "environment_keys": sorted(self.environment),
            "soft": self.soft,
        }

    def public_record(self) -> dict[str, Any]:
        return {"name": self.name, "timeout_seconds": self.timeout_seconds, "optional": self.soft}


@dataclass(frozen=True)
class ExecutionPlan:
    skill: str
    operation: str
    steps: tuple[ExecutionStep, ...]
    fixtures: dict[str, bytes] = field(default_factory=dict)
    expected_outputs: tuple[str, ...] = ()
    # How each input was found. Published with the plan so "the server looked it up for
    # me" is visible to the caller instead of being an invisible convenience.
    resolution: dict[str, Any] = field(default_factory=dict)

    def public_record(self) -> dict[str, Any]:
        return {
            "skill": self.skill,
            "operation": self.operation,
            "steps": [item.public_record() for item in self.steps],
            "expected_outputs": list(self.expected_outputs),
            "resolution": dict(self.resolution),
        }


def _script(repository: Path, relative: str) -> str:
    path = (repository / relative).resolve()
    try:
        path.relative_to(repository.resolve())
    except ValueError as exc:
        raise AdapterError("adapter script escapes the Git release") from exc
    if not path.is_file():
        raise AdapterError(f"adapter script is missing: {relative}")
    return str(path)


def _python() -> str:
    return os.getenv("FMMG_WORKER_PYTHON", sys.executable)


def _rscript() -> str:
    """The R interpreter that carries the OSP stack.

    OSP is only reachable through R here (the PK-Sim GUI is Windows-only), and DOTNET_ROOT is
    fixed in R's Renviron.site, so the interpreter path is the whole configuration.
    """
    return os.getenv("FMMG_RSCRIPT", "/usr/bin/Rscript")


def _admet_python() -> str:
    """The interpreter that carries ADMET-AI.

    The worker interpreter deliberately holds the FlowR stack (torch 2.5, rdkit 2022), and
    ADMET-AI needs the newer one. Rather than break FlowR, the property step runs under the
    interpreter that already has both RDKit and ADMET-AI installed.
    """
    return os.getenv("FMMG_ADMET_PYTHON", "/root/miniforge3/envs/flowr_platform/bin/python")


def _flowr_environment(repository: Path) -> dict[str, str]:
    """PYTHONPATH for FlowR generator runs.

    The CTMC sampler imports ``dcflow.ctmc``, and ``dcflow`` lives at the release
    root, not inside ``vendor/flowr-main-ctmc``. Listing only the vendored tree
    makes ``--help`` work but fails the moment ``--categorical_strategy
    ctmc-endpoint`` is used.
    """
    parts = [
        str(repository / "vendor" / "flowr-main-ctmc"),
        str(repository),
        os.environ.get("PYTHONPATH", ""),
    ]
    return {"PYTHONPATH": os.pathsep.join(part for part in parts if part)}


def _keys(
    parameters: dict[str, Any], allowed: set[str], required: set[str] | None = None
) -> None:
    required = required or set()
    unknown = sorted(set(parameters) - allowed)
    missing = sorted(required - set(parameters))
    if unknown:
        raise AdapterError(f"unsupported parameters: {', '.join(unknown)}")
    if missing:
        raise AdapterError(f"missing parameters: {', '.join(missing)}")


# The SMILES token vocabulary of the FlowR checkpoint - read from
# vendor/flowr-main-ctmc/flowr/scriptutil.py::_build_vocab on 2026-10-06, where the generation
# entry points also take it from. A model cannot emit a token it never trained on, so this is a
# hard boundary of the deployed checkpoint; replace it if the checkpoint changes. It is a
# capability limit of the model, not a statement about which elements are good chemistry: Hg
# and Bi are inside it, sodium and iron are not.
FLOWR_ELEMENTS = ("H", "B", "C", "N", "O", "F", "Al", "Si", "P", "S", "Cl", "As", "Se", "Br",
                  "I", "Hg", "Bi")


# The hard windows a caller may move by name. The funnel owns this list and refuses anything
# else with its own message; the copy here exists so a typo fails before a job is dispatched
# instead of after a worker has started.
WINDOW_OVERRIDES = (
    "mw_min", "mw_max", "clogp_min", "clogp_max", "tpsa_max", "hbd_max", "hba_max",
    "rotatable_bonds_max", "formal_charge_min", "formal_charge_max", "clash_count_max",
    "pocket_residence_fraction_min", "qed_min", "sa_max", "train_nn_max",
)


def _window_overrides(parameters: dict[str, Any]) -> list[tuple[str, float]]:
    """policy_overrides: {window name: number}, e.g. {"mw_max": 900}.

    A policy is one target's frozen opinion. A caller who can see the measured range may
    deliberately move one window instead of re-freezing the whole file, and the override is
    recorded in applied_policy.json next to the value it replaced.
    """
    raw = parameters.get("policy_overrides")
    if raw is None:
        return []
    if not isinstance(raw, dict):
        raise AdapterError("policy_overrides must be an object of window names to numbers")
    resolved: list[tuple[str, float]] = []
    for name, value in raw.items():
        if name not in WINDOW_OVERRIDES:
            raise AdapterError(
                f"unknown window '{name}'; overridable: {', '.join(sorted(WINDOW_OVERRIDES))}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AdapterError(f"window '{name}' needs a number, got {value!r}")
        resolved.append((name, float(value)))
    return sorted(resolved)


def _generation_profile_issue(profile: dict[str, Any]) -> str | None:
    """Return the first non-waivable identity defect of a generation profile."""
    if profile.get("artifact_status") != "FROZEN":
        return f"target_profile is {profile.get('artifact_status')!r}; generation requires FROZEN"
    decision = (profile.get("gate1") or {}).get("decision")
    if decision == "CONDITIONAL":
        approvals = profile.get("approvals") or []
        if not any(isinstance(item, dict) and str(item.get("scope") or "").strip()
                   for item in approvals):
            return "target_profile Gate 1 is CONDITIONAL without explicit approval scope"
    elif decision != "PASS":
        return f"target_profile Gate 1 is {decision!r}; generation requires PASS or approved CONDITIONAL"
    pocket = profile.get("pocket") or {}
    coverage = pocket.get("generation_coverage")
    if not isinstance(coverage, dict):
        return "target_profile predates generation-pocket coverage evidence; rerun Target Qualify"
    required = pocket.get("required_residues")
    count = coverage.get("deposited_contact_count")
    mapped = coverage.get("mapped_contact_count")
    rows = coverage.get("residue_mapping")
    missing = coverage.get("missing_or_ambiguous_author_residues")
    if (not isinstance(required, list) or not required or type(count) is not int
            or count != len(required) or type(mapped) is not int
            or not isinstance(rows, list) or len(rows) != count
            or not isinstance(missing, list)):
        return "target_profile has incomplete generation-pocket coverage evidence; rerun Target Qualify"
    if missing or mapped != count or any(not isinstance(row, dict) or row.get("status") != "present"
                                         for row in rows):
        return ("target_profile generation receptor does not cover every deposited pocket residue; "
                f"missing or ambiguous: {', '.join(map(str, missing)) or 'see residue_mapping'}")
    return None


def _require_current_qualification(
    profile: dict[str, Any], profile_path: Path, artifacts: ArtifactStore,
) -> None:
    """An old immutable PASS artifact cannot override a newer qualification."""
    profile_id = profile.get("target_profile_id")
    if not isinstance(profile_id, str) or not profile_id:
        raise AdapterError("target_profile has no target_profile_id")
    jobs_root = artifacts.root.parent / "jobs"
    if not jobs_root.is_dir():
        return
    candidates = jobs_root.glob("*/work/qualify/target_profile.json")
    for latest_path in sorted(candidates, key=lambda path: path.stat().st_mtime_ns,
                              reverse=True):
        try:
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if latest.get("target_profile_id") != profile_id:
            continue
        if latest_path.resolve() != profile_path.resolve():
            current_hash = hashlib.sha256(profile_path.read_bytes()).hexdigest()
            latest_hash = hashlib.sha256(latest_path.read_bytes()).hexdigest()
            if current_hash != latest_hash:
                raise AdapterError(
                    f"target_profile {profile_id} was superseded by {latest_path.parents[2].name}; "
                    "use the latest qualification, not an older PASS artifact"
                )
        return


def _qualified_targets(artifacts: ArtifactStore | None, *, limit: int = 200) -> list[dict[str, Any]]:
    """Server-side index of qualified targets that generation may start from.

    A target is eligible when its profile is FROZEN, its Gate 1 is usable, and the
    receptor and reference ligand it binds are both present. The server is searched
    first, so a caller does not have to know where its inputs live.
    """
    if artifacts is None:
        return []
    jobs_root = artifacts.root.parent / "jobs"
    if not jobs_root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    seen_profiles: set[str] = set()
    recent = sorted(
        (item for item in jobs_root.iterdir() if item.is_dir()),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )[:limit]
    for job_dir in recent:
        profile_path = job_dir / "work" / "qualify" / "target_profile.json"
        if not profile_path.is_file():
            continue
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if profile.get("schema") != "spiral.fmmg.target-profile.v1":
            continue
        decision = (profile.get("gate1") or {}).get("decision")
        files = profile.get("files") or {}
        if not files.get("receptor") or not files.get("reference_ligand_sdf"):
            continue
        # The same qualified target can exist in more than one job directory (the job id
        # is derived from the request, so two equivalent requests produce two copies).
        # They are one target: keep the newest and do not report a false ambiguity.
        profile_id = str(profile.get("target_profile_id") or profile_path.parent.parent.parent.name)
        if profile_id in seen_profiles:
            continue
        seen_profiles.add(profile_id)
        if _generation_profile_issue(profile):
            # Mark the identity seen first: an older PASS may not replace a newer FAIL.
            continue
        entries.append({
            "job_id": job_dir.name,
            "profile_path": profile_path,
            "profile_uri": f"job://{job_dir.name}/qualify/target_profile.json",
            "target_profile_id": profile.get("target_profile_id"),
            "pdb_id": (profile.get("structure") or {}).get("pdb_id"),
            "canonical_name": (profile.get("target") or {}).get("canonical_name"),
            "reference_ligand": ((profile.get("pocket") or {}).get("reference_ligand") or {}).get("ccd"),
            "gate1": decision,
            "artifact_status": profile.get("artifact_status"),
            # Ranking hints so an ambiguous hint can pick the sensible pocket and say so,
            # instead of refusing to work.
            "pocket_residues": len(((profile.get("pocket") or {}).get("required_residues")) or []),
            "additive_warning": any(
                "additive" in str(item.get("message", "")).lower()
                for item in (profile.get("advisories") or [])
                if isinstance(item, dict)
            ),
        })
    return entries


def _describe_targets(entries: list[dict[str, Any]]) -> str:
    return "; ".join(
        f"{item['target_profile_id']} (pdb {item['pdb_id']}, ligand {item['reference_ligand']}, "
        f"gate1 {item['gate1']}, {item['profile_uri']})"
        for item in entries
    )


def _match_qualified_target(entries: list[dict[str, Any]], hint: str) -> list[dict[str, Any]]:
    text = hint.strip().lower()
    if not text:
        return []
    fields = ("target_profile_id", "pdb_id", "canonical_name", "reference_ligand", "job_id")
    return [
        item for item in entries
        if any(text == str(item.get(field) or "").lower() or text in str(item.get(field) or "").lower()
               for field in fields)
    ]


def _reference_path(artifacts: ArtifactStore | None, reference: str) -> Path | None:
    """A server-side path for a job://, local:// or artifact:// reference, or None."""
    if artifacts is None:
        return None
    text = reference.strip()
    if text.startswith("job://"):
        match = re.match(r"^job://([^/]+)/(.+)$", text)
        if not match:
            return None
        return artifacts.root.parent / "jobs" / match.group(1) / "work" / match.group(2)
    try:
        return Path(artifacts.resolve(text, require_file=True))
    except (ArtifactError, OSError, ValueError):
        return None


def _read_target_profile(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(payload, dict) and payload.get("schema") == "spiral.fmmg.target-profile.v1":
        return payload
    return None


def _profile_of_producing_job(
    artifacts: ArtifactStore | None, uri: str | None
) -> tuple[Path, dict[str, Any]] | None:
    """The Target Profile the job that produced `input` was run against.

    A delivered cohort carries the standard it was made from: molecules generated against one
    profile, screened against a rule nobody chose, are judged by a stranger. The producing job's
    plan records the profile it resolved, so the caller does not have to repeat it - which is
    the difference between "screen these molecules" and a hunt for policy files.
    """
    if artifacts is None or not isinstance(uri, str):
        return None
    match = re.match(r"^job://([^/]+)/", uri.strip())
    if not match:
        return None
    plan_path = artifacts.root.parent / "jobs" / match.group(1) / "EXECUTION_PLAN.json"
    try:
        resolution = json.loads(plan_path.read_text(encoding="utf-8")).get("resolution") or {}
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    reference = resolution.get("target_profile")
    if not isinstance(reference, str) or not reference.strip():
        return None
    path = _reference_path(artifacts, reference)
    profile = _read_target_profile(path)
    return (path, profile) if profile is not None and path is not None else None


def _screening_profile(
    artifacts: ArtifactStore | None, parameters: dict[str, Any]
) -> tuple[Path | None, dict[str, Any] | None, str | None, str | None]:
    """Which Target Profile the screening policy is seeded from, and why.

    Order: what the caller named, what the cohort itself came from, then the server's own index.
    Nothing is guessed - an unidentified target returns None plus the sentence that says how to
    name one, and a permissive default then has to admit in writing that it is one.
    """
    explicit = _string(parameters, "target_profile")
    if explicit:
        resolved = _artifact(artifacts, parameters, "target_profile", required=True)
        path = Path(resolved)
        profile = _read_target_profile(path)
        if profile is None:
            raise AdapterError(
                f"target_profile is not a spiral.fmmg.target-profile.v1 document: {resolved}"
            )
        return path, profile, "the target_profile this request named", None
    produced = _profile_of_producing_job(artifacts, _string(parameters, "input"))
    if produced is not None:
        path, profile = produced
        return (path, profile,
                "the job that produced the cohort being screened, whose plan records the "
                "profile it was generated against", None)
    entries = _qualified_targets(artifacts)
    hint = _string(parameters, "target_id")
    matches = _match_qualified_target(entries, hint) if hint else (entries if len(entries) == 1 else [])
    if len(matches) == 1:
        path = matches[0]["profile_path"]
        profile = _read_target_profile(path)
        if profile is not None:
            why = ("the qualified target named by target_id" if hint
                   else "the only qualified target on the server")
            return path, profile, why, None
    return None, None, None, (
        "no Target Profile could be tied to this screening, so the shared permissive default "
        "applies - it inherits no property window from any target. Name the standard with "
        "target_profile=<reference>, or target_id=<accession>, to screen against the profile's "
        "own tpp.property_windows."
    )


def _string(parameters: dict[str, Any], key: str, *, required: bool = False) -> str | None:
    value = parameters.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value or len(value) > 500:
        raise AdapterError(f"{key} must be a non-empty string")
    return value


def _integer(
    parameters: dict[str, Any], key: str, *, minimum: int, maximum: int, default: int | None = None
) -> int | None:
    value = parameters.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise AdapterError(f"{key} must be an integer from {minimum} to {maximum}")
    return value


def validate_generation_gpu_parameters(parameters: dict[str, Any]) -> tuple[int, str | None]:
    """Refuse pseudo-multi-GPU requests before either admission or plan building.

    The gateway runs one process. FlowR's --gpus divides its dataset into that many
    shards, while the process executes only mp_index=0. Passing 2 would otherwise
    silently deliver roughly half the requested cohort on one physical card.
    """
    shards = _integer(parameters, "gpus", minimum=1, maximum=8, default=1)
    if shards != 1:
        raise AdapterError(
            "gpus must be 1 for gateway generation: --gpus is the FlowR dataset "
            "shard count, not a physical GPU count, and this gateway runs one shard. "
            "Use one job on one gpu_devices index; multi-GPU sharding needs a separate "
            "orchestrated workflow."
        )
    devices = _string(parameters, "gpu_devices")
    if devices is not None and re.fullmatch(r"[0-9]+", devices) is None:
        raise AdapterError(
            "gpu_devices must be one physical GPU index as a string (for example '0'); "
            "this single-process generation operation does not support a device list"
        )
    return shards, devices


def _number(parameters: dict[str, Any], key: str, *, default: float | None = None) -> float | None:
    value = parameters.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdapterError(f"{key} must be numeric")
    return float(value)


def _boolean(parameters: dict[str, Any], key: str, *, default: bool = False) -> bool:
    value = parameters.get(key, default)
    if not isinstance(value, bool):
        raise AdapterError(f"{key} must be boolean")
    return value


# The shared policy a run falls back to when the caller brings none. Named here so the
# resolution can be reported with its real path and hash instead of an anonymous default.
SHARED_SCREENING_POLICY = (
    ".agents/skills/_shared/spiral-fmmg/v1/templates/screening_policy.template.json"
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def job_uris(value: Any, found: list[str] | None = None) -> list[str]:
    """Every job id mentioned as a job:// reference anywhere in a request's parameters."""
    found = [] if found is None else found
    if isinstance(value, str):
        if value.startswith("job://"):
            found.append(value[len("job://"):].split("/", 1)[0])
    elif isinstance(value, dict):
        for item in value.values():
            job_uris(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            job_uris(item, found)
    return found


def refuse_foreign_campaign(state: Any, job_id: str, request: dict[str, Any]) -> None:
    """A run may not read another campaign's outputs unless it says so and is recorded saying so.

    job:// references resolve by job id, and job ids are unique, so reaching across campaigns is
    a deliberate act - but "deliberate" is exactly what an escape hatch has to be. The flag lands
    in the request, so the exception is auditable instead of invisible.

    Lives here, and not in the worker, because the same verdict has to be reachable from both
    sides: the worker runs it before building, and the gateway runs it before answering a dry
    run. While it lived only in the worker, a plan could promise a run that execution then
    refused - the caller was told the request was fine and then told it was not.
    """
    campaign = request.get("campaign")
    if request.get("allow_foreign_campaign"):
        return
    foreign = []
    for referenced in set(job_uris(request.get("parameters") or {})):
        if referenced == job_id:
            continue
        other = state.campaign_of(referenced)
        if other != campaign:
            foreign.append((referenced, other))
    if foreign:
        def label(other: Any) -> str:
            return (f"campaign {other}" if other
                    else "an untagged job from before campaigns existed (out-of-campaign)")

        detail = ", ".join(f"{ref} is {label(other)}" for ref, other in foreign[:4])
        raise AdapterError(
            f"job:// input from another campaign: this job is campaign {campaign or 'none'}, "
            f"but refers to {detail}. Re-run the input inside this campaign, or pass "
            f"allow_foreign_campaign=true to record the exception on the job."
        )


def _artifact(
    artifacts: ArtifactStore | None,
    parameters: dict[str, Any],
    key: str,
    *,
    required: bool = False,
    directory: bool = False,
) -> str | None:
    uri = _string(parameters, key, required=required)
    if uri is None:
        return None
    if artifacts is None:
        raise AdapterError("artifact store is unavailable")
    return str(artifacts.resolve(uri, require_file=not directory))


def _qualified_glide_receptor(repository: Path, artifacts: ArtifactStore | None,
                              reference: str, center: list[float]) -> str:
    """Reject unprepared or mismatched receptors before dispatching a grid worker."""
    if not reference.startswith("job://"):
        raise AdapterError("grid receptor must be a job:// output of Glide prepare-receptor")
    if artifacts is None:
        raise AdapterError("artifact store is unavailable")
    receptor = artifacts.resolve(reference, require_file=True)
    jobs_root = (artifacts.root.parent / "jobs").resolve()
    try:
        relative = receptor.resolve().relative_to(jobs_root)
    except ValueError as exc:
        raise AdapterError("grid receptor is outside the gateway job store") from exc
    if len(relative.parts) != 4 or relative.parts[1:3] != ("work", "prepare-receptor"):
        raise AdapterError("grid receptor must come from a Glide prepare-receptor job")
    status_path = jobs_root / relative.parts[0] / "STATUS.json"
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdapterError("receptor preparation job status is unavailable") from exc
    if (status.get("skill"), status.get("operation"), status.get("status")) != (
            "spiral-schrodinger-glide", "prepare-receptor", "COMPLETE"):
        raise AdapterError("grid requires a COMPLETE Glide prepare-receptor job")
    script = repository / ".agents/skills/spiral-schrodinger-glide/scripts/spiral_glide.py"
    spec = importlib.util.spec_from_file_location("spiral_glide_frame_gate", script)
    if spec is None or spec.loader is None:
        raise AdapterError("Glide receptor frame verifier is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        module.verify_docking_receptor(receptor, center)
    except module.StageFailure as exc:
        raise AdapterError(str(exc)) from exc
    return str(receptor)


def _step(
    name: str,
    repository: Path,
    argv: list[str],
    *,
    timeout: int = 3600,
    env: dict[str, str] | None = None,
    soft: bool = False,
) -> ExecutionStep:
    return ExecutionStep(
        name, tuple(argv), repository, timeout_seconds=timeout, environment=env or {}, soft=soft
    )


def build_smoke_plan(repository: Path, job_directory: Path, skill: str) -> ExecutionPlan:
    repository = repository.resolve()
    work = job_directory.resolve() / "work"
    python = _python()
    fixtures: dict[str, bytes] = {}
    steps: list[ExecutionStep] = []
    outputs: list[str] = []

    if skill == "spiral-flowr-generate":
        steps.append(
            ExecutionStep(
                "load-flowr-entrypoint",
                (
                    python,
                    _script(repository, ".agents/skills/spiral-flowr-generate/scripts/generate_raw_from_pdb_full.py"),
                    "--help",
                ),
                repository,
                timeout_seconds=120,
                environment=_flowr_environment(repository),
            )
        )
    elif skill == "spiral-fmmg-chem-screen":
        # A smoke that only printed --help proved the file parses and nothing else - and it
        # could not answer the question a client actually brought to a smoke on 2026-10-08
        # ("what does a db or a config look like?"). This runs the funnel: three fixture
        # molecules, the shared default policy, a database created from nothing, and a
        # finished screened cohort left in the job as a worked example.
        fixture = "CCO\tSMOKE-001\nCC(=O)O\tSMOKE-002\nO=c1[nH]cccc1\tSMOKE-003\n"
        fixtures["work/smoke.smi"] = fixture.encode("utf-8")
        policy = json.loads((repository / SHARED_SCREENING_POLICY).resolve().read_text(encoding="utf-8"))
        policy.setdefault("product_mode", {})["target"] = "SMOKE"
        fixtures["work/smoke-config.json"] = (
            json.dumps(policy, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        steps.append(
            ExecutionStep(
                "screen-smoke-cohort",
                (
                    python,
                    _script(repository, ".agents/skills/spiral-fmmg-chem-screen/scripts/wp4_funnel.py"),
                    "--db", str(work / "smoke-state.sqlite"),
                    "--config", str(work / "smoke-config.json"),
                    "--input", str(work / "smoke.smi"),
                    "--stop-after", "screened",
                    "--output", str(work / "smoke-screening"),
                ),
                repository,
                # Measured on 2026-10-08: three molecules through the funnel, seconds. A smoke
                # that can hang for half an hour is a smoke nobody runs.
                timeout_seconds=180,
            )
        )
        outputs.append("work/smoke-screening")
    elif skill == "spiral-fmmg-local-gallery":
        fixture = "CCO\tSMOKE-001\nCC(=O)O\tSMOKE-002\n"
        fixtures["work/smoke.smi"] = fixture.encode("utf-8")
        output = work / "gallery"
        report = work / "gallery-validation.json"
        steps.extend(
            [
                ExecutionStep(
                    "build-local-gallery",
                    (
                        python,
                        _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/build_gallery.py"),
                        "--smiles-file",
                        str(work / "smoke.smi"),
                        "--output",
                        str(output),
                        "--target-id",
                        "SMOKE",
                        "--run-id",
                        "gateway-smoke",
                        "--source-note",
                        "Bounded service-adapter smoke fixture.",
                    ),
                    repository,
                ),
                ExecutionStep(
                    "validate-local-gallery",
                    (
                        python,
                        _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/validate_gallery.py"),
                        str(output),
                        "--report",
                        str(report),
                    ),
                    repository,
                ),
            ]
        )
        outputs.extend(("work/gallery", "work/gallery-validation.json"))
    elif skill == "spiral-fmmg-target-qualify":
        test = _script(
            repository,
            ".agents/skills/spiral-fmmg-target-qualify/scripts/test_validate_target_profile.py",
        )
        steps.append(ExecutionStep("target-profile-contract-tests", (python, test), work))
    elif skill == "spiral-schrodinger-glide":
        output = work / "glide-preflight.json"
        steps.append(
            ExecutionStep(
                "glide-read-only-preflight",
                (
                    python,
                    _script(repository, ".agents/skills/spiral-schrodinger-glide/scripts/spiral_glide.py"),
                    "preflight",
                    "--schrodinger",
                    os.getenv("FMMG_SCHRODINGER_ROOT", "/root/schrodinger/schrodinger2024-1"),
                    "--scratch",
                    os.getenv("FMMG_SCHRODINGER_SCRATCH", "/root/schrodinger/scratch"),
                    "--output",
                    str(output),
                ),
                repository,
            )
        )
        outputs.append("work/glide-preflight.json")
    elif skill == "molecule-image-to-smiles":
        steps.append(
            ExecutionStep(
                "load-entrypoint",
                (
                    python,
                    _script(repository, ".agents/skills/molecule-image-to-smiles/scripts/validate_and_render.py"),
                    "--help",
                ),
                repository,
                timeout_seconds=120,
            )
        )
    elif skill == "spiral-fmmg-local-lead-optimize":
        steps.append(
            ExecutionStep(
                "load-entrypoint",
                (
                    python,
                    _script(repository, ".agents/skills/spiral-fmmg-local-lead-optimize/scripts/enumerate_and_screen.py"),
                    "--help",
                ),
                repository,
                timeout_seconds=120,
            )
        )
    elif skill == "spiral-fmmg-pbpk":
        # A smoke test that only printed --help would not prove anything here: the whole point
        # is that the OSP engine plus the .NET runtime actually execute, so smoke runs the
        # bundled example end to end and reports what came out.
        smoke_spec = work / "smoke-spec.json"
        fixtures["work/smoke-spec.json"] = json.dumps(
            {"label": "smoke",
             "simulation_time": {"value": 240, "unit": "min", "step": 2}},
            ensure_ascii=False).encode("utf-8")
        steps.append(
            ExecutionStep(
                "pbpk-smoke-simulate",
                (
                    _rscript(),
                    _script(repository, ".agents/skills/spiral-fmmg-pbpk/scripts/run_pbpk.R"),
                    "--spec", str(smoke_spec),
                    "--output-dir", str(work / "smoke"),
                ),
                repository,
                # Measured, not guessed: this smoke is 12 s end to end (job
                # job-d2202d5deb44ce45df55b26f, 2026-10-08T15:23:05Z -> 15:23:17Z), so the
                # production 1800 s budget belongs to a real simulation, not to a smoke. A
                # smoke that can hang for half an hour is a smoke nobody runs.
                timeout_seconds=180,
            )
        )
        outputs.append("work/smoke")
    elif skill == "spiral-fmmg-patent-sar":
        fixture = {
            "schema": "spiral.fmmg.sar-table.v1",
            "title": "Patent SAR smoke",
            "activity": {"type": "IC50", "unit": "nM", "direction": "lower_is_better"},
            "compounds": [
                {"id": "SMOKE-001", "smiles": "Cc1ccccc1", "activity_value": 120},
                {"id": "SMOKE-002", "smiles": "CCc1ccccc1", "activity_value": 45},
                {"id": "SMOKE-003", "smiles": "FCc1ccccc1", "activity_value": 8.5},
            ],
        }
        fixtures["work/smoke-table.json"] = (json.dumps(fixture, indent=2) + "\n").encode("utf-8")
        steps.append(
            ExecutionStep(
                "analyze-sar-smoke",
                (
                    python,
                    _script(repository, ".agents/skills/spiral-fmmg-patent-sar/scripts/analyze_sar.py"),
                    "--table", str(work / "smoke-table.json"),
                    "--out", str(work / "smoke"),
                ),
                repository,
                timeout_seconds=120,
            )
        )
        outputs.append("work/smoke")
    elif skill == "spiral-fmmg-admet":
        # A --help smoke would prove nothing here: the entire point of this Skill is that
        # ADMET-AI lives in a different environment from the generation worker. Run the panel
        # over three molecules and report what came out - if the interpreter is wrong, that is
        # where it shows.
        fixtures["work/smoke-molecules.smi"] = (
            "CCO ethanol\n"
            "c1ccccc1 benzene\n"
            "CC(=O)Oc1ccccc1C(=O)O aspirin\n"
        ).encode("utf-8")
        steps.append(
            ExecutionStep(
                "admet-smoke-predict",
                (
                    _admet_python(),
                    _script(repository, ".agents/skills/spiral-fmmg-admet/scripts/predict.py"),
                    "--molecules", str(work / "smoke-molecules.smi"),
                    "--out-dir", str(work / "smoke"),
                    "--label", "smoke",
                ),
                repository,
                # Measured, not guessed: this smoke is 10 s end to end (job
                # job-4370c655cdceb0241b0faa69, 2026-10-09T15:xx), which is the model loading
                # and three molecules going through it. 180 s is the same bound every other
                # smoke gets, and a smoke that can hang for fifteen minutes is a smoke nobody
                # leaves in a loop.
                timeout_seconds=180,
            )
        )
        outputs.append("work/smoke")
    else:
        raise AdapterError(f"no smoke adapter for Skill: {skill}")

    return ExecutionPlan(
        skill=skill,
        operation="smoke",
        steps=tuple(steps),
        fixtures=fixtures,
        expected_outputs=tuple(outputs),
    )


def _resident_slots() -> int:
    """Resident generation servers per GPU device.

    One server per device keeps every request warm but serialises the device; several keep the
    requests warm and still run in parallel. Measured 2026-10-08 on a 3090: a warm request is
    10.9 s of model time against 14.5 s cold, and each server holds one tensor footprint
    (4,319 MiB) for all the jobs it serves, so the number is a memory budget divided by that.
    """
    try:
        value = int(os.getenv("FMMG_RESIDENT_SERVERS_PER_GPU", "1"))
    except ValueError:
        return 1
    return max(1, min(value, 16))


# `plan` means "show me the execution plan for this work", and every executing operation already
# builds one when dry_run is true. It is therefore that operation with dry_run forced, rather than
# an action the tool advertises in its action enum and then refuses with "requires a configured
# server-side Agent runtime" - a caller reading the enum cannot tell which advertised actions are
# traps, and `plan` is the first thing a careful caller tries.
#
# The rewritten request hashes to exactly the job a `generate`/`screen`/`optimize` dry run would
# have produced, so a plan asked for either way is the same plan, and no new schema field is
# involved - a connected client does not have to reconnect for this to work.
PLAN_ALIASES = {
    ("spiral-flowr-generate", "plan"): "generate",
    ("spiral-fmmg-chem-screen", "plan"): "screen",
    ("spiral-fmmg-local-lead-optimize", "plan"): "optimize",
}


def plan_alias(skill: str, action: str) -> str | None:
    """The executing operation a `plan` request means, or None when it means itself."""
    return PLAN_ALIASES.get((skill, action))


# Operations whose step occupies a GPU for the life of the job. Admission control keys off
# this set; everything else is CPU work (chemistry, qualification, galleries, PBPK) and must
# not be rationed against a GPU.
GPU_OPERATIONS = {("spiral-flowr-generate", "generate")}


def build_plan(
    repository: Path,
    job_directory: Path,
    skill: str,
    operation: str,
    parameters: dict[str, Any],
    artifacts: ArtifactStore | None = None,
    run_id: str | None = None,
) -> ExecutionPlan:
    if operation == "smoke":
        if parameters:
            raise AdapterError("smoke does not accept client parameters")
        return build_smoke_plan(repository, job_directory, skill)
    repository = repository.resolve()
    work = job_directory.resolve() / "work"
    python = _python()
    steps: list[ExecutionStep] = []
    outputs: list[str] = []
    resolution: dict[str, Any] = {}
    # Small generated inputs (a composed PBPK spec, for instance) travel as fixtures so the
    # exact request is preserved inside the job rather than assembled by another step.
    fixtures: dict[str, bytes] = {}

    if skill == "spiral-flowr-generate" and operation == "generate":
        allowed = {
            "pdb", "ligand", "residues", "checkpoint", "data_path", "arch", "pocket_type",
            "seed", "gpus", "num_workers", "sample_count", "batch_cost", "performance_mode", "cut_pocket",
            "pocket_cutoff", "filter_valid_unique", "save_file",
            "categorical_strategy", "sample_mol_sizes", "integration_steps",
            "max_sample_iter", "coord_noise_std", "save_trajectory",
            "gpu_devices",
            "dataset", "num_heavy_atoms",
            "target_profile", "target", "strict", "delivery", "gallery",
        }
        _keys(parameters, allowed, set())
        gpu_shards, devices = validate_generation_gpu_parameters(parameters)
        direct_inputs = [key for key in ("pdb", "ligand", "residues") if key in parameters]
        if direct_inputs:
            raise AdapterError(
                f"direct {', '.join(direct_inputs)} input(s) bypass Target Profile qualification; "
                "use a qualified target_profile or the separate research generation script"
            )
        strict_inputs = _boolean(parameters, "strict", default=False)
        # Delivery mode for this generation: how the results reach the caller. `url` (default)
        # hands back download addresses; `embedded` puts the bytes in the reply; `both` covers
        # either. It is recorded in the delivery manifest so the transport honours it
        # automatically instead of waiting for a second request.
        delivery_mode = _string(parameters, "delivery") or "url"
        if delivery_mode not in {"url", "embedded", "both"}:
            raise AdapterError("delivery must be one of: url, embedded, both")
        # A generation run also produces a browsable gallery by default, so a client has a
        # single artefact to open in a resource panel. It is optional post-processing: if it
        # fails, the molecules that were generated are still delivered.
        with_gallery = _boolean(parameters, "gallery", default=True)
        # Input lookup order: the server first, the caller second.
        #   1. an explicit target_profile reference;
        #   2. a `target` hint resolved against the server's qualified targets;
        #   3. with nothing supplied at all, the single eligible qualified target;
        # Raw PDB/ligand/residue inputs belong to the research script, not this product route.
        profile_uri = _string(parameters, "target_profile")
        target_hint = _string(parameters, "target")
        resolution: dict[str, Any] = {}
        if profile_uri is not None:
            resolution["target_profile"] = profile_uri
            resolution["source"] = "explicit target_profile reference"
        elif target_hint is not None:
            entries = _qualified_targets(artifacts)
            matches = _match_qualified_target(entries, target_hint)
            if not matches:
                raise AdapterError(
                    f"no qualified target matches {target_hint!r}; available: "
                    + (_describe_targets(entries) or "none")
                )
            if len(matches) > 1:
                # Several pockets are qualified for this accession. Rank the sensible one
                # (non-additive reference ligand first, then the richer pocket) and go,
                # reporting the alternatives; strict mode still refuses to choose.
                if strict_inputs:
                    raise AdapterError(
                        f"{target_hint!r} matches several qualified targets: "
                        + _describe_targets(matches)
                    )
                ranked = sorted(
                    matches,
                    key=lambda item: (bool(item.get("additive_warning")),
                                      -int(item.get("pocket_residues") or 0)),
                )
                chosen = ranked[0]
                resolution["alternatives_considered"] = [
                    f"{item['target_profile_id']} ({item['profile_uri']})" for item in ranked[1:]
                ]
                resolution.setdefault("advisories", []).append(
                    f"the target hint matched {len(matches)} qualified pockets; used "
                    f"{chosen['target_profile_id']} and left the others in "
                    f"resolution.alternatives_considered"
                )
                matches = [chosen]
            profile_uri = matches[0]["profile_uri"]
            resolution["target_profile"] = profile_uri
            resolution["source"] = f"server lookup by target hint {target_hint!r}"
        else:
            entries = _qualified_targets(artifacts)
            if len(entries) == 1:
                profile_uri = entries[0]["profile_uri"]
                resolution["target_profile"] = profile_uri
                resolution["source"] = "server: the only eligible qualified target"
            elif entries:
                raise AdapterError(
                    "no target was specified and several qualified targets exist; pass one of: "
                    + _describe_targets(entries)
                )
            else:
                raise AdapterError(
                    "no target_profile was given and the server holds no eligible qualified target; "
                    "run Target Qualify, then pass its current target_profile"
                )
        # Auto-resolution: a qualified target carries its own input bindings, so the caller
        # never has to know server paths. Everything resolved this way is hash-checked
        # against the profile, so a drifted or substituted file is refused rather than used.
        resolved: dict[str, str] = {}
        profile_record: dict[str, Any] | None = None
        if profile_uri is not None:
            if artifacts is None:
                raise AdapterError("artifact store is unavailable")
            profile_path = str(artifacts.resolve(profile_uri, require_file=True))
            try:
                profile_record = json.loads(Path(profile_path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise AdapterError(f"target_profile is not readable JSON: {exc}") from exc
            if profile_record.get("schema") != "spiral.fmmg.target-profile.v1":
                raise AdapterError("target_profile must use schema spiral.fmmg.target-profile.v1")
            # Refuse before a GPU is booked, not after: the reference ligand is what the model
            # conditions on, and a token outside its vocabulary used to travel all the way into
            # the data loader and surface there as a KeyError half a minute later.
            reference = (profile_record.get("pocket") or {}).get("reference_ligand") or {}
            ligand_elements = reference.get("elements")
            if isinstance(ligand_elements, list) and ligand_elements:
                unsupported = sorted(set(map(str, ligand_elements)) - set(FLOWR_ELEMENTS))
                if unsupported:
                    raise AdapterError(
                        f"reference ligand {reference.get('ccd') or ''} contains "
                        f"{', '.join(unsupported)}, which the generator's SMILES vocabulary does "
                        f"not cover; it supports {', '.join(FLOWR_ELEMENTS)}. This is a limit of "
                        f"the deployed checkpoint, not a verdict on the chemistry - generate from "
                        f"a profile whose reference ligand stays inside that set, or use a model "
                        f"trained with it")
            decision = (profile_record.get("gate1") or {}).get("decision")
            status = profile_record.get("artifact_status")
            issue = _generation_profile_issue(profile_record)
            if issue:
                raise AdapterError(issue)
            _require_current_qualification(profile_record, Path(profile_path), artifacts)
            overrides = [key for key in ("pdb", "ligand", "residues") if key in parameters]
            if overrides:
                raise AdapterError(
                    f"{', '.join(overrides)} override(s) would break the qualified Target Profile "
                    "binding; create a new qualification instead"
                )
            resolution["target_profile_status"] = status
            resolution["target_profile_gate1"] = decision
            coverage = profile_record["pocket"]["generation_coverage"]
            resolution["target_profile_coverage"] = {
                "deposited_contact_count": coverage["deposited_contact_count"],
                "mapped_contact_count": coverage["mapped_contact_count"],
            }
            recorded_advisories = profile_record.get("advisories") or []
            if recorded_advisories:
                resolution["profile_advisories"] = [
                    item.get("message") for item in recorded_advisories if isinstance(item, dict)
                ]
            base = Path(profile_path).parent.resolve()
            for key, field in (("pdb", "receptor"), ("ligand", "reference_ligand_sdf"),
                               ("residues", "pocket_residues")):
                if key in parameters:
                    resolution.setdefault("overrides", []).append(
                        f"{key} supplied by the caller instead of the profile binding"
                    )
                    continue
                entry = (profile_record.get("files") or {}).get(field)
                if not isinstance(entry, dict) or not entry.get("path"):
                    continue
                candidate = (base / entry["path"]).resolve()
                try:
                    candidate.relative_to(base)
                except ValueError as exc:
                    raise AdapterError(
                        f"target_profile binds {field} outside its own directory"
                    ) from exc
                if not candidate.is_file():
                    raise AdapterError(
                        f"target_profile binds {field} to a missing file: {entry['path']}"
                    )
                recorded = entry.get("sha256")
                if recorded:
                    actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
                    if actual != recorded:
                        raise AdapterError(
                            f"{field} hash does not match the target profile ({entry['path']}): "
                            f"expected {recorded[:16]}…, found {actual[:16]}…"
                        )
                resolved[key] = str(candidate)
                resolution.setdefault("from_profile", []).append(f"{key} <- files.{field}")

        pdb = _artifact(artifacts, parameters, "pdb") or resolved.get("pdb")
        if not pdb:
            raise AdapterError("pdb is required: pass it, or bind a receptor in target_profile")
        checkpoint = _artifact(artifacts, parameters, "checkpoint")
        if not checkpoint:
            default_checkpoint = os.getenv("FMMG_DEFAULT_CHECKPOINT", "").strip()
            if not default_checkpoint or not Path(default_checkpoint).is_file():
                raise AdapterError(
                    "checkpoint is required: pass it, or configure FMMG_DEFAULT_CHECKPOINT on the server"
                )
            checkpoint = str(Path(default_checkpoint).resolve())
            resolution["checkpoint"] = "server default (FMMG_DEFAULT_CHECKPOINT)"
        else:
            resolution["checkpoint"] = "explicit reference from the caller"
        arch = _string(parameters, "arch") or "pocket"
        pocket_type = _string(parameters, "pocket_type") or "holo"
        seed_value = _integer(parameters, "seed", minimum=0, maximum=2**31 - 1, default=42)
        if arch not in {"pocket", "pocket_flex"} or pocket_type not in {"holo", "apo"}:
            raise AdapterError("invalid FlowR architecture or pocket_type")
        argv = [
            python,
            _script(repository, ".agents/skills/spiral-flowr-generate/scripts/generate_raw_from_pdb_full.py"),
            "--pdb_file", pdb,
            "--ckpt_path", checkpoint,
            "--arch", arch,
            "--pocket_type", pocket_type,
            "--save_dir", str(work / "generation"),
            "--save_file", _string(parameters, "save_file") or "generated.sdf",
            "--seed", str(seed_value),
            "--gpus", str(gpu_shards),
            "--num_workers", str(_integer(parameters, "num_workers", minimum=0, maximum=64, default=1)),
            "--sample_n_molecules_per_target", str(_integer(parameters, "sample_count", minimum=1, maximum=100000, default=1)),
        ]
        site_defined = False
        for key, flag in (("ligand", "--ligand_file"), ("residues", "--res_txt_file"), ("data_path", "--data_path")):
            value = _artifact(artifacts, parameters, key) or resolved.get(key)
            if value:
                argv.extend((flag, value))
                site_defined = site_defined or key in {"ligand", "residues"}
        # Size-regime knobs. Without --dataset the size sampler falls back to a
        # hard 80-atom cap; the named datasets raise or lower that ceiling, and
        # --num_heavy_atoms samples a fixed drug-like size class instead of
        # inheriting the reference ligand's size.
        dataset = _string(parameters, "dataset")
        if dataset is not None:
            if dataset not in {"crossdocked", "plinder", "kinodata"}:
                raise AdapterError("invalid dataset")
            argv.extend(("--dataset", dataset))
        heavy_atoms = _integer(parameters, "num_heavy_atoms", minimum=1, maximum=1000)
        if heavy_atoms is not None:
            argv.extend(("--num_heavy_atoms", str(heavy_atoms)))
        # Production SOP defaults: the raw cohort is only meaningful when the
        # categorical sampler runs in ctmc-endpoint mode and molecule sizes are
        # sampled. The upstream script still defaults to uniform-sample, so the
        # adapter pins the SOP values instead of inheriting the script default.
        strategy = _string(parameters, "categorical_strategy") or "ctmc-endpoint"
        if strategy not in {"ctmc-endpoint", "uniform-sample", "prior-sample", "velocity-sample", "mask"}:
            raise AdapterError("invalid categorical_strategy")
        argv.extend(("--categorical_strategy", strategy))
        argv.extend(
            (
                "--integration_steps",
                str(_integer(parameters, "integration_steps", minimum=1, maximum=2000, default=100)),
            )
        )
        argv.extend(
            (
                "--max_sample_iter",
                str(_integer(parameters, "max_sample_iter", minimum=0, maximum=100000, default=0)),
            )
        )
        argv.extend(("--coord_noise_std", str(_number(parameters, "coord_noise_std", default=0.0))))
        if _boolean(parameters, "sample_mol_sizes", default=True):
            argv.append("--sample_mol_sizes")
        # batch_cost is effectively required: the entrypoint hands it straight to the
        # DataLoader as batch_size, and a None batch_size makes the collate function
        # receive a single complex instead of a list and fail.
        #
        # It is also the whole GPU budget. Measured 2026-10-07 on a 24 GiB RTX 3090, K=64:
        #   batch_cost=100  -> 21,736 MiB peak, 68 s   (this used to be the default)
        #   batch_cost=8    ->  4,162 MiB peak, 88 s
        # The peak is 1.65 GiB of model plus CUDA context, plus ~0.31 GiB for every molecule
        # held in flight - so the old default let one job reserve 88% of a card. Eight keeps a
        # job to about a sixth of the card for +29% wall time, and a caller who wants throughput
        # back can still raise it explicitly.
        performance_mode = _string(parameters, "performance_mode") or "throughput"
        if performance_mode not in {"throughput", "latency"}:
            raise AdapterError("performance_mode must be throughput or latency")
        # The low-latency route is opt-in because it consumes a whole GPU slot, and
        # cross-target yield equivalence has not been established. 6VGL K=256 measured
        # 142.89 s at 8 versus 59.71 s at 32 (same model, seed and target). A larger
        # batch is not a blanket default for unknown pockets or concurrent campaigns.
        default_batch = 32 if performance_mode == "latency" else 8
        batch_cost = _integer(parameters, "batch_cost", minimum=1, maximum=100000,
                              default=default_batch)
        argv.extend(("--batch_cost", str(batch_cost)))
        resolution["performance"] = {
            "mode": performance_mode,
            "batch_cost": batch_cost,
            "admission": "exclusive" if performance_mode == "latency" or batch_cost > 8
                         else "shared",
        }
        # Off unless asked for. Measured 2026-10-09, 8TXY, K=32, batch_cost=32, 100 steps:
        # writing trajectories is 16.7 s of a 30.8 s sampling run - 54%, more than the
        # forward pass (11.0 s). Nothing downstream reads them: the delivery ships
        # molecules.smi/sdf, and the only other reference on the box checks whether the
        # files exist rather than opening them. Requested with save_trajectory=true.
        if _boolean(parameters, "save_trajectory", default=False):
            argv.append("--save_trajectory")
        default_cutoff = 6.0
        if profile_record:
            recorded_cutoff = (profile_record.get("pocket") or {}).get("cutoff_A")
            if isinstance(recorded_cutoff, (int, float)) and not isinstance(recorded_cutoff, bool):
                default_cutoff = float(recorded_cutoff)
        cutoff = _number(parameters, "pocket_cutoff", default=default_cutoff)
        argv.extend(("--pocket_cutoff", str(cutoff)))
        # The production SOP always cuts a 6 A pocket around the reference ligand.
        # Default to that whenever a ligand or residue list defines the site, so a
        # caller who omits the flag does not silently sample against a whole receptor.
        if _boolean(parameters, "cut_pocket", default=site_defined):
            argv.append("--cut_pocket")
        if _boolean(parameters, "filter_valid_unique"):
            argv.append("--filter_valid_unique")
        step_environment = _flowr_environment(repository)
        if devices:
            step_environment["CUDA_VISIBLE_DEVICES"] = devices
        # Resident generation server (FMMG_RESIDENT_SERVER=1): hand the request to a process
        # that already holds the model and its CUDA context, instead of starting a cold one.
        # Measured 2026-10-08 on a 3090, K=8, batch_cost=8: a warm request 10.9 s against 14.5 s
        # for a fresh process, and the server holds one tensor footprint for every job it serves
        # rather than one per job. Jobs sent to the same device then queue in the server, which
        # is why resident mode wants FMMG_MAX_JOBS_PER_GPU=1.
        if os.getenv("FMMG_RESIDENT_SERVER") == "1":
            device = (devices or "0").split(",")[0].strip()
            home = Path(
                os.getenv("FMMG_RESIDENT_HOME")
                or (Path(os.getenv("FMMG_STATE_ROOT", str(repository / ".runtime" / "skill-gateway")))
                    / "gpu-servers")
            )
            fixtures["work/resident-request.json"] = json.dumps(
                {"argv": argv[2:]}, ensure_ascii=False
            ).encode("utf-8")
            argv = [
                python,
                _script(repository, ".agents/skills/spiral-flowr-generate/scripts/generate_via_server.py"),
                # The client appends -<slot>; it starts the slots it needs and sends the job to
                # the least busy one.
                "--socket", str(home / f"gen-{device}"),
                "--device", device,
                "--slots", str(_resident_slots()),
                "--request", str(work / "resident-request.json"),
            ]
        steps.append(
            _step(
                "generate-flowr",
                repository,
                argv,
                timeout=86400,
                env=step_environment,
            )
        )
        outputs.append("work/generation")
        # The Skill contract requires generation results to be handed to the calling
        # client, so emitting the delivery bundle is part of the operation, not an
        # optional extra the caller has to know about.
        delivery_argv = [
            python,
            _script(repository, ".agents/skills/spiral-flowr-generate/scripts/emit_delivery.py"),
            "--generation-dir", str(work / "generation"),
            "--output-dir", str(work / "delivery"),
            "--job-id", job_directory.name,
            "--seed", str(seed_value),
            "--checkpoint", checkpoint,
        ]
        if run_id is not None:
            delivery_argv.extend(("--run-id", str(run_id)))
        # Name the target in the delivery summary: a client-side tool that looks for
        # "the results for 8R4V" cannot match a summary that never mentions 8R4V.
        target_label = (
            (profile_record.get("structure") or {}).get("pdb_id")
            or (profile_record.get("pocket") or {}).get("pocket_id")
            if profile_record else None
        )
        if target_label:
            delivery_argv.extend(("--target", str(target_label)))
        delivery_argv.extend(("--delivery-mode", delivery_mode))
        public_base = os.getenv("FMMG_PUBLIC_BASE_URL", "").strip()
        if public_base:
            delivery_argv.extend(("--public-base-url", public_base))
        steps.append(_step("emit-delivery", repository, delivery_argv, timeout=1800, env=step_environment))
        outputs.append("work/delivery")
        if with_gallery:
            gallery_argv = [
                python,
                _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/build_gallery.py"),
                "--output", str(work / "gallery"),
                "--target-id", str(target_label or "target"),
                "--job-id", job_directory.name,
                "--smiles-file", str(work / "delivery" / "molecules.smi"),
                "--sdf", str(work / "delivery" / "molecules.sdf"),
                "--source-note", f"molecules generated by spiral-flowr-generate for "
                                 f"{target_label or 'the requested target'}",
            ]
            steps.append(_step("build-gallery", repository, gallery_argv, timeout=1800, env=step_environment, soft=True))
            attach_argv = [
                python,
                _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
                "--source-dir", str(work / "gallery"),
                "--work-root", str(work),
                "--output-dir", str(work / "gallery-delivery"),
                "--job-id", job_directory.name,
                "--skill", "spiral-flowr-generate",
                "--operation", "generate",
                "--summary", f"local gallery for {target_label or 'the requested target'}",
                "--primary", "_gallery.html",
                "--presentation-kind", "local-gallery",
                "--merge-into", str(work / "delivery" / "delivery.json"),
                "--delivery-mode", delivery_mode,
            ]
            if public_base:
                attach_argv.extend(("--public-base-url", public_base))
            steps.append(_step("attach-gallery", repository, attach_argv, timeout=600, env=step_environment, soft=True))
            outputs.append("work/gallery")
    elif skill == "spiral-fmmg-chem-screen" and operation == "screen":
        allowed = {"db", "config", "input", "train_reference", "screened_k", "expect_raw",
                   "gate2_status", "stop_after", "target_id", "target_profile",
                   "interaction_queries", "delivery", "gallery", "gallery_limit",
                   "policy_overrides"}
        _keys(parameters, allowed)
        delivery_mode = _string(parameters, "delivery") or "url"
        if delivery_mode not in {"url", "embedded", "both"}:
            raise AdapterError("delivery must be one of: url, embedded, both")
        # A screened cohort is something a chemist looks at, so a gallery is built by
        # default and is optional post-processing: if it fails, the screening result
        # itself is still delivered.
        with_gallery = _boolean(parameters, "gallery", default=True)
        gallery_limit = _integer(parameters, "gallery_limit", minimum=1, maximum=100000, default=500)
        cohort_input = _artifact(artifacts, parameters, "input")
        db_input = _artifact(artifacts, parameters, "db")
        # Two names in the contract, one real input. A client that read `db` and `config` as
        # things it had to find spent a whole session on it on 2026-10-08 and came back with
        # nothing, while the funnel only ever needed molecules: it creates its own schema on
        # open, and the policy has a shared default. Refuse the empty request with both ways
        # forward named, instead of failing later on an empty cohort.
        if not db_input and not cohort_input:
            raise AdapterError(
                "nothing to screen: pass input=<the cohort, .smi / .sdf / .jsonl> - the usual "
                "call, and enough on its own - or db=<an existing screening database> to "
                "continue one. A database does not have to be prepared first: the funnel "
                "creates its schema on open"
            )
        staged_db = work / "screening-input" / "state.sqlite"
        if db_input:
            # The funnel writes stage transitions back into its database. An artifact or a
            # caller's local file is an immutable input, so screen a staged working copy and
            # leave the original untouched - a re-run is then idempotent instead of
            # dependent on what a previous run already advanced.
            steps.append(
                _step(
                    "stage-database",
                    repository,
                    [
                        python,
                        "-c",
                        "import pathlib, shutil, sys; target = pathlib.Path(sys.argv[2]); "
                        "target.parent.mkdir(parents=True, exist_ok=True); "
                        "shutil.copyfile(sys.argv[1], target)",
                        str(db_input),
                        str(staged_db),
                    ],
                    timeout=1800,
                )
            )
            resolution["db"] = {
                "kind": "the caller's database, staged as a working copy",
                "source": db_input,
                "note": "the original is never written to",
            }
        else:
            # An empty file is a valid database: wp4_funnel.connect() runs CREATE TABLE IF NOT
            # EXISTS over candidates/events/runs, measured on 2026-10-08. So the database is
            # made in the job rather than demanded from the caller.
            fixtures["work/screening-input/state.sqlite"] = b""
            resolution["db"] = {
                "kind": "created for this run (empty database; the funnel owns the schema)",
                "path": "job://<job_id>/work/screening-input/state.sqlite",
                "note": "pass db= only to continue an earlier screening state",
            }
        config_input = _artifact(artifacts, parameters, "config")
        # The policy document this plan composed, when it composed one. The label below cannot
        # read it back from disk: a fixture is written by the worker after the plan is built, so
        # reading the file at plan time silently fell through to "screened-cohort" and named the
        # gallery after nothing at all (observed 2026-10-08 on job-b265601969d23927a5eccfc9).
        composed_config: dict[str, Any] | None = None
        if config_input:
            resolution["config"] = {
                "kind": "the caller's policy",
                "path": config_input,
                "sha256": _file_sha256(Path(config_input)),
            }
        else:
            template = (repository / SHARED_SCREENING_POLICY).resolve()
            if not template.is_file():
                raise AdapterError(
                    f"no config was supplied and the shared default policy is missing: "
                    f"{SHARED_SCREENING_POLICY}"
                )
            payload = json.loads(template.read_text(encoding="utf-8"))
            # The standard is not the gateway's to invent: a Target Profile declares its own
            # `tpp.property_policy_version` and `tpp.property_windows`, and the cohort being
            # screened was made against one. Seed the policy from it, so "screened" always means
            # "screened against the target's own rule".
            profile_path, profile, profile_origin, advisory = _screening_profile(artifacts, parameters)
            target_hint = _string(parameters, "target_id")
            if profile is not None:
                tpp = profile.get("tpp") if isinstance(profile.get("tpp"), dict) else {}
                windows = tpp.get("property_windows") if isinstance(tpp.get("property_windows"), dict) else {}
                version = str(tpp.get("property_policy_version") or "unversioned")
                payload["property_windows"] = windows
                payload["property_policy_version"] = version
                payload["target_profile"] = {
                    "path": str(profile_path),
                    "sha256": _file_sha256(profile_path),
                }
                structure = profile.get("structure") if isinstance(profile.get("structure"), dict) else {}
                named = str(structure.get("pdb_id")
                            or (profile.get("target") or {}).get("canonical_name") or "").strip()
                label = (f"the Target Profile ({profile.get('target_profile_id')}), policy "
                         f"{version}" + ("" if windows else ", which declares no property window"))
                window_text = (
                    json.dumps(windows, sort_keys=True) if windows
                    else "are empty, so no molecule is rejected here on a property window"
                )
                note = (
                    f"Seeded from the Target Profile identified as {profile_origin}. Its "
                    f"tpp.property_policy_version is {version} and its tpp.property_windows "
                    f"{window_text}. Freeze the target's own windows in the profile, or override "
                    "a single window for this run with policy_overrides - applied_policy.json and "
                    "hard_window_audit record which."
                )
                resolution["config"] = {
                    "default": True,
                    "kind": f"{label}, applied because this request carried no config",
                    "label": label,
                    "target_profile": {
                        "path": str(profile_path),
                        "sha256": _file_sha256(profile_path),
                        "identified_from": profile_origin,
                        "target_profile_id": profile.get("target_profile_id"),
                    },
                    "property_policy_version": version,
                    "property_windows": windows,
                    "applied_policy": "the run's own applied_policy.json carries the policy in full",
                    "how_to_change": ("pass config=<your own policy>, or move one named window "
                                      "with policy_overrides, e.g. {\"mw_max\": 900}"),
                }
                if named and not target_hint:
                    # The gallery and the summary should not say "screened-cohort" when the
                    # profile already knows which structure this is.
                    payload["target_id"] = named
            else:
                label = "the shared permissive default, no target profile identified"
                note = (
                    "Applied because this request carried no config and no Target Profile could "
                    "be tied to the run: the shared permissive default. It inherits no property "
                    "window from any target, so nothing is rejected here for being large, and "
                    "every window is reported as 'no window' in the run's own hard_window_audit "
                    "and applied_policy.json."
                )
                resolution["config"] = {
                    "default": True,
                    "kind": f"{label} (this request carried no config)",
                    "label": label,
                    "source": SHARED_SCREENING_POLICY,
                    "sha256": hashlib.sha256(
                        json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
                    ).hexdigest(),
                    "property_windows": {},
                    "applied_policy": "the run's own applied_policy.json carries the policy in full",
                    "how_to_change": ("pass config=<your own policy>, or screen a cohort whose "
                                      "producing job names its profile"),
                }
            notes = list(payload.get("notes") or []) + [note]
            if advisory:
                notes.append(advisory)
                resolution.setdefault("advisories", []).append(advisory)
            payload["notes"] = notes
            payload.setdefault("product_mode", {})["target"] = target_hint or payload.get("target_id") or "UNSPECIFIED"
            body = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            fixtures["work/screening-input/screening_config.json"] = body.encode("utf-8")
            config_input = str(work / "screening-input" / "screening_config.json")
            composed_config = payload
            resolution["config"]["sha256_applied"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
        interaction_queries = parameters.get("interaction_queries")
        receptor_input = None
        interaction_queries_fixture = None
        if interaction_queries is not None:
            if not isinstance(interaction_queries, list) or any(not isinstance(q, dict) for q in interaction_queries):
                raise AdapterError("interaction_queries must be a list of {residue, type, action} objects")
            allowed_query_keys = {"id", "residue", "type", "action", "distance_max_A",
                                  "angle_min_deg", "hydrogen_distance_max_A"}
            for q in interaction_queries:
                unknown = sorted(set(q) - allowed_query_keys)
                if unknown:
                    raise AdapterError(
                        f"interaction query has unknown key(s) {unknown}; allowed: "
                        f"{sorted(allowed_query_keys)}. The action key is `action` (not `mode`).")
                if not str(q.get("residue") or "").strip():
                    raise AdapterError("each interaction query needs a residue, e.g. TYR234 or A:57")
                if str(q.get("type", "contact")).lower() not in {"hbond", "salt_bridge", "hydrophobic", "pi_stacking", "cation_pi"}:
                    raise AdapterError(f"unknown interaction type {q.get('type')!r}")
                if str(q.get("action", "REQUIRE")).upper() not in {"REQUIRE", "PREFER", "REPORT"}:
                    raise AdapterError(f"unknown interaction action {q.get('action')!r}")
            profile_path, profile, _origin, _ = _screening_profile(artifacts, parameters)
            if profile is None:
                raise AdapterError(
                    "interaction_queries need a Target Profile to find the receptor: pass "
                    "target_profile= or target_id=, or feed input= from a generation job")
            receptor_rel = (profile.get("files") or {}).get("receptor", {}).get("path")
            if not receptor_rel:
                raise AdapterError("the Target Profile carries no files.receptor path, so the receptor cannot be resolved")
            receptor_input = str(Path(profile_path).parent / receptor_rel)
            interaction_queries_fixture = work / "screening-input" / "interaction_queries.json"
            fixtures["work/screening-input/interaction_queries.json"] = (
                json.dumps(interaction_queries, indent=2, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            resolution["interaction"] = {
                "queries": interaction_queries,
                "receptor": receptor_input,
                "pose_origin": "generated",
                "evidence_level": "E1_COMPUTED_GEOMETRY",
                "note": ("interactions are judged on the generated pose, not a docked pose; a "
                         "salt bridge uses an ionizable-group heuristic, not a computed pKa"),
            }
        argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-chem-screen/scripts/wp4_funnel.py"),
            "--db", str(staged_db),
            "--config", str(config_input),
            "--output", str(work / "screening"),
        ]
        if receptor_input:
            argv.extend(("--receptor", receptor_input, "--interaction-queries", str(interaction_queries_fixture)))
        for key, flag in (("input", "--input"), ("train_reference", "--train-reference")):
            value = _artifact(artifacts, parameters, key)
            if value:
                argv.extend((flag, value))
        for key, flag, high in (("screened_k", "--screened-k", 1000000), ("expect_raw", "--expect-raw", 10000000)):
            value = _integer(parameters, key, minimum=1, maximum=high)
            if value is not None:
                argv.extend((flag, str(value)))
        # Widening a window is a deliberate act, so it travels as an explicit flag and lands in
        # applied_policy.json with the value it replaced - never as a silent edit to the policy.
        for window, value in _window_overrides(parameters):
            argv.extend(("--set", f"{window}={value:g}"))
        gate2 = _string(parameters, "gate2_status") or "INCOMPLETE"
        stop_after = _string(parameters, "stop_after") or "screened"
        if gate2 not in {"PASS", "INCOMPLETE", "FAIL"}:
            raise AdapterError("invalid gate2_status")
        if stop_after not in {"raw", "valid", "unique", "feasible", "screened", "ranked", "selected"}:
            raise AdapterError("invalid stop_after")
        # Ranking and selection are portfolio steps that the SOP allows only after Pose Engine
        # Gate 2. Catching it here fails in milliseconds; letting the worker discover it costs a
        # six-minute run that ends in "step failed: screen-cohort".
        if stop_after in {"ranked", "selected"} and gate2 != "PASS":
            raise AdapterError(
                f"stop_after='{stop_after}' ranks and selects, which the SOP permits only after "
                "Pose Engine Gate 2 has passed: pass gate2_status='PASS', or use "
                "stop_after='screened' to deliver the whole screened cohort with no portfolio")
        argv.extend(("--gate2-status", gate2, "--stop-after", stop_after))
        steps.append(_step("screen-cohort", repository, argv, timeout=21600))
        outputs.append("work/screening")
        # Name the target on the delivery and the gallery: a caller looking for "the
        # screening for 8TXY" cannot match a page that never mentions 8TXY. An explicit
        # target_id wins; otherwise the screening config usually names its own run.
        target_label = _string(parameters, "target_id")
        if not target_label and composed_config is not None:
            for key in ("target_id", "target", "run_id", "name"):
                value = composed_config.get(key)
                if isinstance(value, str) and value.strip():
                    target_label = value.strip()
                    break
        if not target_label:
            try:
                config_payload = json.loads(Path(config_input).read_text(encoding="utf-8"))
                for key in ("target_id", "target", "run_id", "name"):
                    value = config_payload.get(key)
                    if isinstance(value, str) and value.strip():
                        target_label = value.strip()
                        break
            except (OSError, ValueError, AttributeError):
                target_label = None
        target_label = target_label or "screened-cohort"
        # The summary a client shows must not let a default pass as a decision: "screened"
        # means screened against something, and which policy that was is part of the result.
        # Counts travel separately, in cohort_summary.json, which the gallery already reads.
        policy_note = ""
        config_resolution = resolution.get("config") or {}
        if config_resolution.get("default") and config_resolution.get("label"):
            policy_note = f" [policy: {config_resolution['label']}]"
        public_base = os.getenv("FMMG_PUBLIC_BASE_URL", "").strip()
        cohort_path = work / "screening" / "cohort_annotations.jsonl"
        steps.append(
            _step(
                "export-cohort",
                repository,
                [
                    python,
                    _script(repository, ".agents/skills/spiral-fmmg-chem-screen/scripts/export_cohort.py"),
                    "--db", str(staged_db),
                    "--output", str(cohort_path),
                    "--cohort", "auto",
                    "--summary", str(work / "screening" / "cohort_summary.json"),
                ],
                timeout=1800,
                soft=True,
            )
        )
        # The delivery is written before the gallery so the screening artifacts are
        # delivered even when the optional presentation step cannot run.
        delivery_argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
            "--source-dir", str(work / "screening"),
            "--work-root", str(work),
            "--output-dir", str(work / "delivery"),
            "--job-id", job_directory.name,
            "--skill", "spiral-fmmg-chem-screen",
            "--operation", "screen",
            "--summary", f"{target_label}: chem-screen cohort for operation '{stop_after}'"
                         f"{policy_note} (funnel report, lineage, events and the exported cohort)",
            "--delivery-mode", delivery_mode,
        ]
        if public_base:
            delivery_argv.extend(("--public-base-url", public_base))
        steps.append(_step("emit-delivery", repository, delivery_argv, timeout=1800))
        outputs.append("work/delivery")
        if with_gallery:
            gallery_argv = [
                python,
                _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/build_gallery.py"),
                "--output", str(work / "gallery"),
                "--target-id", target_label,
                "--job-id", job_directory.name,
                "--annotations", str(cohort_path),
                "--source-note", f"screened cohort produced by spiral-fmmg-chem-screen for "
                                 f"{target_label}",
                "--context-note", "Cheap RDKit feasibility, liability, novelty and diversity "
                                  "filters over the generated cohort.",
                "--evidence-note", "Cheap-filter annotations only. These are not predicted "
                                   "binders, activities or functional results.",
                "--limit", str(gallery_limit),
                # A cohort that lost every molecule still gets its page: the funnel report and
                # reason-code histogram are the evidence, and they are the whole point here.
                "--allow-empty",
                # The gallery is the screening result, so it carries the run's own evidence:
                # funnel counts, collapse/diversity metrics and the cohort distribution.
                "--metrics-json", str(work / "screening" / "report.json"),
                "--metrics-json", str(work / "screening" / "cohort_summary.json"),
                # Per-molecule descriptor values, so the page can answer "what if the ceiling
                # were 900" by counting locally instead of asking for another run.
                "--threshold-evidence", str(work / "screening" / "hard_window_evidence.json"),
            ]
            steps.append(_step("build-gallery", repository, gallery_argv, timeout=1800, soft=True))
            attach_argv = [
                python,
                _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
                "--source-dir", str(work / "gallery"),
                "--work-root", str(work),
                "--output-dir", str(work / "gallery-delivery"),
                "--job-id", job_directory.name,
                "--skill", "spiral-fmmg-chem-screen",
                "--operation", "screen",
                "--summary", f"local gallery for the {target_label} screened cohort",
                "--primary", "_gallery.html",
                "--presentation-kind", "local-gallery",
                "--merge-into", str(work / "delivery" / "delivery.json"),
                "--delivery-mode", delivery_mode,
            ]
            if public_base:
                attach_argv.extend(("--public-base-url", public_base))
            steps.append(_step("attach-gallery", repository, attach_argv, timeout=600, soft=True))
            outputs.append("work/gallery")
    elif skill == "spiral-fmmg-local-lead-optimize" and operation == "optimize":
        allowed = {"spec", "parent_smiles", "parent_structure", "parent_record_index",
                   "parent_record_title", "parent_image", "admet_table", "target_id",
                   "delivery", "gallery", "gallery_limit"}
        _keys(parameters, allowed, {"spec"})
        delivery_mode = _string(parameters, "delivery") or "url"
        if delivery_mode not in {"url", "embedded", "both"}:
            raise AdapterError("delivery must be one of: url, embedded, both")
        with_gallery = _boolean(parameters, "gallery", default=True)
        gallery_limit = _integer(parameters, "gallery_limit", minimum=1, maximum=100000, default=500)
        # The predictions belong to spiral-fmmg-admet; this Skill reads them.
        admet_table = _artifact(artifacts, parameters, "admet_table")
        spec_path = _artifact(artifacts, parameters, "spec", required=True)
        output = work / "optimize"
        argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-local-lead-optimize/scripts/enumerate_and_screen.py"),
            "--spec", spec_path,
            "--out-dir", str(output),
        ]
        if admet_table:
            argv.extend(("--admet-table", admet_table))
        parent_smiles = _string(parameters, "parent_smiles")
        if parent_smiles:
            argv.extend(("--parent-smiles", parent_smiles))
        structure = _artifact(artifacts, parameters, "parent_structure")
        if structure:
            argv.extend(("--parent-structure", structure))
        parent_index = _integer(parameters, "parent_record_index", minimum=0, maximum=1000000)
        if parent_index is not None:
            argv.extend(("--parent-record-index", str(parent_index)))
        parent_title = _string(parameters, "parent_record_title")
        if parent_title:
            argv.extend(("--parent-record-title", parent_title))
        image = _artifact(artifacts, parameters, "parent_image")
        if image:
            argv.extend(("--parent-image", image))
        steps.append(_step("enumerate-and-screen", repository, argv, timeout=21600))
        outputs.append("work/optimize")
        # Name the run the way the spec names it: a caller looking for "the run around
        # compound X" cannot match a delivery that never mentions the parent.
        target_label = _string(parameters, "target_id")
        if not target_label:
            try:
                spec_payload = json.loads(Path(spec_path).read_text(encoding="utf-8"))
                for key in ("run_id", "parent_id"):
                    value = spec_payload.get(key)
                    if isinstance(value, str) and value.strip():
                        target_label = value.strip()
                        break
            except (OSError, ValueError, AttributeError):
                target_label = None
        target_label = target_label or "lead-optimize"
        public_base = os.getenv("FMMG_PUBLIC_BASE_URL", "").strip()
        delivery_argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
            "--source-dir", str(output),
            "--work-root", str(work),
            "--output-dir", str(work / "delivery"),
            "--job-id", job_directory.name,
            "--skill", "spiral-fmmg-local-lead-optimize",
            "--operation", "optimize",
            "--summary", f"{target_label}: local analog matrix around the declared parent "
                         f"({'ranked with a supplied ADMET table' if admet_table else 'descriptor and alert pass only'})",
            "--delivery-mode", delivery_mode,
        ]
        if public_base:
            delivery_argv.extend(("--public-base-url", public_base))
        steps.append(_step("emit-delivery", repository, delivery_argv, timeout=1800))
        outputs.append("work/delivery")
        if with_gallery:
            gallery_argv = [
                python,
                _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/build_gallery.py"),
                "--output", str(work / "gallery"),
                "--target-id", target_label,
                "--job-id", job_directory.name,
                "--annotations", str(output / "cohort_annotations.jsonl"),
                "--source-note", f"local analogs enumerated around the parent of {target_label}",
                "--context-note", "Cheap descriptors, structural alerts, and the endpoints of "
                                  "a supplied ADMET table; the fixed core is required to match.",
                "--evidence-note", "Design hypotheses only. A retained scaffold does not prove "
                                   "retained potency, and no activity was measured or predicted.",
                "--limit", str(gallery_limit),
                "--metrics-json", str(output / "summary.json"),
            ]
            steps.append(_step("build-gallery", repository, gallery_argv, timeout=1800, soft=True))
            attach_argv = [
                python,
                _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
                "--source-dir", str(work / "gallery"),
                "--work-root", str(work),
                "--output-dir", str(work / "gallery-delivery"),
                "--job-id", job_directory.name,
                "--skill", "spiral-fmmg-local-lead-optimize",
                "--operation", "optimize",
                "--summary", f"local gallery for {target_label}",
                "--primary", "_gallery.html",
                "--presentation-kind", "local-gallery",
                "--merge-into", str(work / "delivery" / "delivery.json"),
                "--delivery-mode", delivery_mode,
            ]
            if public_base:
                attach_argv.extend(("--public-base-url", public_base))
            steps.append(_step("attach-gallery", repository, attach_argv, timeout=600, soft=True))
            outputs.append("work/gallery")
    elif skill == "spiral-fmmg-pbpk" and operation == "simulate":
        allowed = {"model", "spec", "parameters", "label", "delivery", "report"}
        _keys(parameters, allowed, set())
        delivery_mode = _string(parameters, "delivery") or "url"
        if delivery_mode not in {"url", "embedded", "both"}:
            raise AdapterError("delivery must be one of: url, embedded, both")
        with_report = _boolean(parameters, "report", default=True)
        label = _string(parameters, "label") or "pbpk"
        output = work / "pbpk"
        # Assemble the spec the R runner consumes. A file spec and an inline object may both be
        # given; the inline object wins key by key, so a caller can extend a frozen spec.
        spec_payload: dict[str, Any] = {}
        spec_uri = _artifact(artifacts, parameters, "spec")
        if spec_uri:
            try:
                spec_payload.update(json.loads(Path(spec_uri).read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                raise AdapterError(f"spec is not readable JSON: {exc}")
        inline = parameters.get("parameters")
        if inline is not None:
            if not isinstance(inline, dict):
                raise AdapterError("parameters must be an object")
            spec_payload.update(inline)
        model_uri = _artifact(artifacts, parameters, "model")
        if model_uri:
            spec_payload["model_path"] = model_uri
        spec_payload["label"] = label
        spec_path = work / "pbpk-spec.json"
        # The spec travels as a fixture so the exact request is preserved inside the job.
        fixtures["work/pbpk-spec.json"] = json.dumps(
            spec_payload, ensure_ascii=False, indent=2).encode("utf-8")
        steps.append(
            _step(
                "pbpk-simulate",
                repository,
                [
                    _rscript(),
                    _script(repository, ".agents/skills/spiral-fmmg-pbpk/scripts/run_pbpk.R"),
                    "--spec", str(spec_path),
                    "--output-dir", str(output),
                ],
                timeout=7200,
            )
        )
        outputs.append("work/pbpk")
        public_base = os.getenv("FMMG_PUBLIC_BASE_URL", "").strip()
        delivery_argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
            "--source-dir", str(output),
            "--work-root", str(work),
            "--output-dir", str(work / "delivery"),
            "--job-id", job_directory.name,
            "--skill", "spiral-fmmg-pbpk",
            "--operation", "simulate",
            "--summary", f"{label}: PBPK simulation (curve, PK summary and provenance)",
            "--delivery-mode", delivery_mode,
        ]
        if public_base:
            delivery_argv.extend(("--public-base-url", public_base))
        steps.append(_step("emit-delivery", repository, delivery_argv, timeout=1800))
        outputs.append("work/delivery")
        if with_report:
            report_dir = work / "report"
            steps.append(
                _step(
                    "build-report",
                    repository,
                    [
                        python,
                        _script(repository, ".agents/skills/spiral-fmmg-pbpk/scripts/build_pbpk_report.py"),
                        "--results", str(output / "results.csv"),
                        "--summary", str(output / "pk_summary.json"),
                        "--output", str(report_dir),
                        "--label", label,
                        "--job-id", job_directory.name,
                    ],
                    timeout=1800,
                    soft=True,
                )
            )
            attach_argv = [
                python,
                _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
                "--source-dir", str(report_dir),
                "--work-root", str(work),
                "--output-dir", str(work / "report-delivery"),
                "--job-id", job_directory.name,
                "--skill", "spiral-fmmg-pbpk",
                "--operation", "simulate",
                "--summary", f"PBPK report for {label}",
                "--primary", "_pbpk.html",
                "--presentation-kind", "pbpk-report",
                "--merge-into", str(work / "delivery" / "delivery.json"),
                "--delivery-mode", delivery_mode,
            ]
            if public_base:
                attach_argv.extend(("--public-base-url", public_base))
            steps.append(_step("attach-report", repository, attach_argv, timeout=600, soft=True))
            outputs.append("work/report")
    elif skill == "spiral-fmmg-pbpk" and operation == "screen":
        allowed = {"params", "admet_table", "template", "scenario", "label", "delivery", "report"}
        _keys(parameters, allowed, set())
        params_uri = _string(parameters, "params")
        admet_table_uri = _string(parameters, "admet_table")
        if not params_uri and not admet_table_uri:
            raise AdapterError(
                "screen needs either a `params` table or an `admet_table` to parameterize from")
        if params_uri and admet_table_uri:
            raise AdapterError("give either `params` or `admet_table`, not both")
        delivery_mode = _string(parameters, "delivery") or "url"
        if delivery_mode not in {"url", "embedded", "both"}:
            raise AdapterError("delivery must be one of: url, embedded, both")
        with_report = _boolean(parameters, "report", default=True)
        label = _string(parameters, "label") or "pbpk-screen"
        scenario = _integer(parameters, "scenario", minimum=1, maximum=1000, default=20)
        template_path = _artifact(artifacts, parameters, "template") or str(
            repository / ".agents/skills/spiral-fmmg-pbpk/assets/midazolam-template.json")
        output = work / "pbpk-screen"
        # A caller that has an ADMET panel should still need one call, so the derivation runs
        # here rather than being something the caller has to reproduce by hand. The worker
        # interpreter is enough now: RDKit is here, and the panel arrives as a table.
        if admet_table_uri:
            admet_table_path = _artifact(artifacts, parameters, "admet_table", required=True)
            params_path = str(output / "pbpk_params.csv")
            steps.append(
                _step(
                    "parameterize",
                    repository,
                    [
                        python,
                        _script(repository, ".agents/skills/spiral-fmmg-pbpk/scripts/parameterize_molecules.py"),
                        "--admet-table", str(admet_table_path),
                        "--output", params_path,
                    ],
                    timeout=7200,
                )
            )
        else:
            params_path = _artifact(artifacts, parameters, "params", required=True)
        steps.append(
            _step(
                "pbpk-screen",
                repository,
                [
                    _rscript(),
                    _script(repository, ".agents/skills/spiral-fmmg-pbpk/scripts/run_pbpk_screen.R"),
                    "--template", str(template_path),
                    "--params", str(params_path),
                    "--output-dir", str(output),
                    "--scenario", str(scenario),
                    "--label", label,
                ],
                timeout=43200,
            )
        )
        outputs.append("work/pbpk-screen")
        public_base = os.getenv("FMMG_PUBLIC_BASE_URL", "").strip()
        delivery_argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
            "--source-dir", str(output),
            "--work-root", str(work),
            "--output-dir", str(work / "delivery"),
            "--job-id", job_directory.name,
            "--skill", "spiral-fmmg-pbpk",
            "--operation", "screen",
            "--summary", f"{label}: PBPK batch exposure screen "
                         f"({_string(parameters, 'label') and label or 'batch'} vs template)",
            "--delivery-mode", delivery_mode,
        ]
        if public_base:
            delivery_argv.extend(("--public-base-url", public_base))
        steps.append(_step("emit-delivery", repository, delivery_argv, timeout=1800))
        outputs.append("work/delivery")
        if with_report:
            report_dir = work / "report"
            steps.append(
                _step(
                    "build-report",
                    repository,
                    [
                        python,
                        _script(repository, ".agents/skills/spiral-fmmg-pbpk/scripts/build_pbpk_screen_report.py"),
                        "--screen", str(output / "pbpk_screen.json"),
                        "--table", str(output / "pbpk_screen.csv"),
                        "--summary", str(output / "pbpk_screen.json"),
                        "--output", str(report_dir),
                        "--label", label,
                        "--job-id", job_directory.name,
                    ],
                    timeout=1800,
                    soft=True,
                )
            )
            attach_argv = [
                python,
                _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
                "--source-dir", str(report_dir),
                "--work-root", str(work),
                "--output-dir", str(work / "report-delivery"),
                "--job-id", job_directory.name,
                "--skill", "spiral-fmmg-pbpk",
                "--operation", "screen",
                "--summary", f"PBPK screen report for {label}",
                "--primary", "_pbpk_screen.html",
                "--presentation-kind", "pbpk-screen-report",
                "--merge-into", str(work / "delivery" / "delivery.json"),
                "--delivery-mode", delivery_mode,
            ]
            if public_base:
                attach_argv.extend(("--public-base-url", public_base))
            steps.append(_step("attach-report", repository, attach_argv, timeout=600, soft=True))
            outputs.append("work/report")
    elif skill == "spiral-fmmg-local-gallery" and operation == "build":
        allowed = {"annotations", "smiles_file", "sdf", "target_id", "run_id", "source_note", "context_note", "evidence_note", "limit", "delivery"}
        _keys(parameters, allowed, {"target_id"})
        annotations = _artifact(artifacts, parameters, "annotations")
        smiles = _artifact(artifacts, parameters, "smiles_file")
        if bool(annotations) == bool(smiles):
            raise AdapterError("provide exactly one of annotations or smiles_file")
        output = work / "gallery"
        # --job-id is stamped into the page so an expert's 👍/👎 flows back attributed to this run.
        argv = [python, _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/build_gallery.py"), "--output", str(output), "--target-id", _string(parameters, "target_id", required=True), "--job-id", job_directory.name]
        argv.extend(("--annotations", annotations) if annotations else ("--smiles-file", smiles))
        for key, flag in (("sdf", "--sdf"),):
            value = _artifact(artifacts, parameters, key)
            if value:
                argv.extend((flag, value))
        for key, flag in (("run_id", "--run-id"), ("source_note", "--source-note"), ("context_note", "--context-note"), ("evidence_note", "--evidence-note")):
            value = _string(parameters, key)
            if value:
                argv.extend((flag, value))
        limit = _integer(parameters, "limit", minimum=1, maximum=10000)
        if limit is not None:
            argv.extend(("--limit", str(limit)))
        steps.append(_step("build-local-gallery", repository, argv, timeout=3600))
        outputs.append("work/gallery")
        # A gallery is a deliverable like any other: same delivery modes, same download index
        # page, so "open it locally" needs no special case in the client.
        gallery_delivery_mode = _string(parameters, "delivery") or "url"
        if gallery_delivery_mode not in {"url", "embedded", "both"}:
            raise AdapterError("delivery must be one of: url, embedded, both")
        gallery_delivery = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
            "--source-dir", str(output),
            "--work-root", str(work),
            "--output-dir", str(work / "delivery"),
            "--job-id", job_directory.name,
            "--skill", "spiral-fmmg-local-gallery",
            "--operation", "build",
            "--summary", f"{_string(parameters, 'target_id', required=True)} local gallery; "
                         f"open the *_gallery.html file offline",
            "--primary", "_gallery.html",
            "--delivery-mode", gallery_delivery_mode,
        ]
        public_gallery_base = os.getenv("FMMG_PUBLIC_BASE_URL", "").strip()
        if public_gallery_base:
            gallery_delivery.extend(("--public-base-url", public_gallery_base))
        steps.append(_step("emit-delivery", repository, gallery_delivery, timeout=600))
        outputs.append("work/delivery")
    elif skill == "spiral-fmmg-local-gallery" and operation == "validate":
        _keys(parameters, {"package"}, {"package"})
        report = work / "validation-report.json"
        steps.append(_step("validate-local-gallery", repository, [python, _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/validate_gallery.py"), _artifact(artifacts, parameters, "package", required=True, directory=True), "--report", str(report)], timeout=300))
        outputs.append("work/validation-report.json")
    elif skill == "spiral-fmmg-target-qualify" and operation == "validate":
        _keys(parameters, {"profile", "for_execution"}, {"profile"})
        report = work / "target-validation.json"
        argv = [python, _script(repository, ".agents/skills/spiral-fmmg-target-qualify/scripts/validate_target_profile.py"), _artifact(artifacts, parameters, "profile", required=True), "--report", str(report)]
        if _boolean(parameters, "for_execution"):
            argv.append("--for-execution")
        steps.append(_step("validate-target-profile", repository, argv, timeout=300))
        outputs.append("work/target-validation.json")
    elif skill == "spiral-fmmg-target-qualify" and operation == "qualify":
        allowed = {
            "pdb_id", "ligand_ccd", "ligand_chain", "ligand_seq_id",
            "ligand_polymer_chain", "ligand_residue_range", "receptor_chains",
            "pocket_cutoff", "assembly_id", "target_name", "gene_id", "organism",
            "target_class", "modulation", "mechanism_hypothesis", "functional_readout",
            "tpp_route", "tpp_format", "approval_scope", "approval_source", "approval_date",
            "k", "use_cache",
        }
        _keys(parameters, allowed, {"pdb_id"})
        accession = _string(parameters, "pdb_id", required=True)
        if not re.fullmatch(r"[0-9][A-Za-z0-9]{3}", accession):
            raise AdapterError("pdb_id must be a four character RCSB accession such as 1M17")
        # Closed vocabularies, and the error names them. The schema that owns these values lives in
        # the server-side shared tree and is not published, so a caller that gets only "not an
        # allowed value" has no way to read the list and ends up probing.
        for key, choices in (
            ("target_class", {"soluble", "membrane", "oligomeric", "interface", "multivalent", "other"}),
            ("modulation", {"inhibit", "activate", "stabilize", "disrupt_assembly", "degrade", "other"}),
        ):
            if key in parameters:
                value = _string(parameters, key, required=True)
                if value not in choices:
                    raise AdapterError(
                        f"invalid {key}: {value!r}; allowed values are "
                        + ", ".join(sorted(choices))
                    )
        output = work / "qualify"
        argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-target-qualify/scripts/qualify_target.py"),
            "--pdb-id", accession,
            "--output-dir", str(output),
            "--job-id", job_directory.name,
        ]
        # ligand_seq_id is an integer: it was advertised in the contract and never reached the
        # script, so a caller could name a specific ligand copy and silently get another one.
        ligand_seq_id = _integer(parameters, "ligand_seq_id", minimum=-9999, maximum=99999)
        if ligand_seq_id is not None:
            argv.extend(("--ligand-seq-id", str(ligand_seq_id)))
        for key, flag in (
            ("ligand_ccd", "--ligand-ccd"), ("ligand_chain", "--ligand-chain"),
            ("ligand_polymer_chain", "--ligand-polymer-chain"),
            ("ligand_residue_range", "--ligand-residue-range"),
            ("receptor_chains", "--receptor-chains"), ("assembly_id", "--assembly-id"),
            ("target_name", "--target-name"), ("gene_id", "--gene-id"), ("organism", "--organism"),
            ("target_class", "--target-class"), ("modulation", "--modulation"),
            ("mechanism_hypothesis", "--mechanism-hypothesis"),
            ("functional_readout", "--functional-readout"), ("tpp_route", "--tpp-route"),
            ("tpp_format", "--tpp-format"), ("approval_scope", "--approval-scope"),
            ("approval_source", "--approval-source"), ("approval_date", "--approval-date"),
        ):
            value = _string(parameters, key)
            if value:
                argv.extend((flag, value))
        ligand_seq_id = _integer(parameters, "ligand_seq_id", minimum=1, maximum=100000)
        if ligand_seq_id is not None:
            argv.extend(("--ligand-seq-id", str(ligand_seq_id)))
        argv.extend(("--pocket-cutoff", str(_number(parameters, "pocket_cutoff", default=6.0))))
        planned_k = _integer(parameters, "k", minimum=1, maximum=1000000)
        if planned_k is not None:
            argv.extend(("--k", str(planned_k)))
        if not _boolean(parameters, "use_cache", default=True):
            argv.append("--no-cache")
        steps.append(_step("qualify-target", repository, argv, timeout=1800))
        outputs.append("work/qualify")
    elif skill == "spiral-schrodinger-glide":
        script = _script(repository, ".agents/skills/spiral-schrodinger-glide/scripts/spiral_glide.py")
        root = os.getenv("FMMG_SCHRODINGER_ROOT", "/root/schrodinger/schrodinger2024-1")
        if operation == "preflight":
            _keys(parameters, set())
            output = work / "preflight.json"
            argv = [python, script, "preflight", "--schrodinger", root, "--scratch", os.getenv("FMMG_SCHRODINGER_SCRATCH", "/root/schrodinger/scratch"), "--output", str(output)]
            outputs.append("work/preflight.json")
        elif operation == "validate-run":
            _keys(parameters, {"run_root", "allow_dry_run"}, {"run_root"})
            argv = [python, script, "validate-run", "--run-root", _artifact(artifacts, parameters, "run_root", required=True, directory=True)]
            if _boolean(parameters, "allow_dry_run"):
                argv.append("--allow-dry-run")
        elif operation in {"prepare-receptor", "prepare-ligands", "grid", "dock", "collect"}:
            common = {"run_id"}
            specific = {
                "prepare-receptor": {"input", "ph", "fill_sidechains", "no_epik", "no_impref", "keep_far_waters"},
                "prepare-ligands": {"input", "mode", "ionization", "ph", "ph_tolerance", "max_stereoisomers", "respect_3d_chirality"},
                "grid": {"receptor", "center", "inner_box", "outer_box"},
                "dock": {"grid", "ligands", "precision", "docking_method", "poses_per_ligand", "no_collect"},
                "collect": {"pose_viewer"},
            }[operation]
            _keys(parameters, common | specific, {"run_id"} | ({"input"} if operation.startswith("prepare-") else {"receptor", "center"} if operation == "grid" else {"grid", "ligands"} if operation == "dock" else {"pose_viewer"}))
            argv = [python, script, operation, "--schrodinger", root, "--run-id", _string(parameters, "run_id", required=True), "--output-dir", str(work / operation)]
            if operation.startswith("prepare-"):
                argv.extend(("--input", _artifact(artifacts, parameters, "input", required=True)))
            elif operation == "grid":
                center = parameters.get("center")
                if not isinstance(center, list) or len(center) != 3 or not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in center):
                    raise AdapterError("center must contain three numbers")
                receptor = _qualified_glide_receptor(
                    repository, artifacts, _string(parameters, "receptor", required=True), center,
                )
                argv.extend(("--receptor", receptor))
                argv.extend(["--center", *(str(float(item)) for item in center)])
                for key, flag in (("inner_box", "--inner-box"), ("outer_box", "--outer-box")):
                    box = parameters.get(key)
                    if box is not None:
                        if not isinstance(box, list) or len(box) != 3 or not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in box):
                            raise AdapterError(f"{key} must contain three numbers")
                        argv.extend([flag, *(str(float(item)) for item in box)])
            elif operation == "dock":
                argv.extend(("--grid", _artifact(artifacts, parameters, "grid", required=True), "--ligands", _artifact(artifacts, parameters, "ligands", required=True)))
            else:
                argv.extend(("--pose-viewer", _artifact(artifacts, parameters, "pose_viewer", required=True)))
            enum_values = {
                "mode": {"preserve", "ligprep"},
                "ionization": {"preserve", "neutralize", "epik", "epik-metal"},
                "precision": {"HTVS", "SP", "XP"},
                "docking_method": {"confgen", "rigid", "inplace", "mininplace"},
            }
            enum_flags = {
                "mode": "--mode",
                "ionization": "--ionization",
                "precision": "--precision",
                "docking_method": "--docking-method",
            }
            for key, choices in enum_values.items():
                if key in parameters:
                    value = _string(parameters, key, required=True)
                    if value not in choices:
                        raise AdapterError(
                            f"invalid {key}: {value!r}; allowed values are "
                            + ", ".join(sorted(choices))
                        )
                    argv.extend((enum_flags[key], value))
            for key, flag in (("ph", "--ph"), ("ph_tolerance", "--ph-tolerance")):
                if key in parameters:
                    argv.extend((flag, str(_number(parameters, key))))
            for key, flag, maximum in (("max_stereoisomers", "--max-stereoisomers", 128), ("poses_per_ligand", "--poses-per-ligand", 100)):
                if key in parameters:
                    argv.extend((flag, str(_integer(parameters, key, minimum=1, maximum=maximum))))
            for key, flag in (("fill_sidechains", "--fill-sidechains"), ("no_epik", "--no-epik"), ("no_impref", "--no-impref"), ("keep_far_waters", "--keep-far-waters"), ("respect_3d_chirality", "--respect-3d-chirality"), ("no_collect", "--no-collect")):
                if key in parameters and _boolean(parameters, key):
                    argv.append(flag)
            outputs.append(f"work/{operation}")
        else:
            raise AdapterError(f"execution adapter is not implemented for {skill}:{operation}")
        steps.append(_step(f"glide-{operation}", repository, argv, timeout=86400))
    elif skill == "spiral-fmmg-patent-sar" and operation == "ingest":
        allowed = {"pdf", "dpi", "max_pages", "ocr", "ocr_lang", "delivery"}
        _keys(parameters, allowed, {"pdf"})
        delivery_mode = _string(parameters, "delivery") or "url"
        if delivery_mode not in {"url", "embedded", "both"}:
            raise AdapterError("delivery must be one of: url, embedded, both")
        public_base = os.getenv("FMMG_PUBLIC_BASE_URL", "").strip()
        pdf = _artifact(artifacts, parameters, "pdf", required=True)
        dpi = _integer(parameters, "dpi", minimum=50, maximum=600, default=200)
        max_pages = _integer(parameters, "max_pages", minimum=1, maximum=1000, default=200)
        output = work / "ingest"
        argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-patent-sar/scripts/ingest_patent.py"),
            "--pdf", pdf,
            "--out", str(output),
            "--dpi", str(dpi),
            "--max-pages", str(max_pages),
        ]
        if not _boolean(parameters, "ocr", default=True):
            argv.append("--no-ocr")
        ocr_lang = _string(parameters, "ocr_lang")
        if ocr_lang:
            argv.extend(("--ocr-lang", ocr_lang))
        steps.append(_step("ingest-patent", repository, argv, timeout=1800))
        outputs.append("work/ingest")
        delivery_argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
            "--source-dir", str(output),
            "--work-root", str(work),
            "--output-dir", str(work / "delivery"),
            "--job-id", job_directory.name,
            "--skill", "spiral-fmmg-patent-sar",
            "--operation", "ingest",
            "--summary", "patent PDF ingest: per-page text and page images with a manifest",
            "--primary", "manifest.json",
            "--presentation-kind", "patent-ingest",
            "--delivery-mode", delivery_mode,
        ]
        if public_base:
            delivery_argv.extend(("--public-base-url", public_base))
        steps.append(_step("emit-delivery", repository, delivery_argv, timeout=600))
        outputs.append("work/delivery")
    elif skill == "spiral-fmmg-patent-sar" and operation == "analyze-sar":
        allowed = {"table", "title", "delivery"}
        _keys(parameters, allowed, {"table"})
        delivery_mode = _string(parameters, "delivery") or "url"
        if delivery_mode not in {"url", "embedded", "both"}:
            raise AdapterError("delivery must be one of: url, embedded, both")
        public_base = os.getenv("FMMG_PUBLIC_BASE_URL", "").strip()
        table = _artifact(artifacts, parameters, "table", required=True)
        title = _string(parameters, "title")
        output = work / "sar"
        argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-patent-sar/scripts/analyze_sar.py"),
            "--table", table,
            "--out", str(output),
        ]
        if title:
            argv.extend(("--title", title))
        steps.append(_step("analyze-sar", repository, argv, timeout=1800))
        outputs.append("work/sar")
        delivery_argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
            "--source-dir", str(output),
            "--work-root", str(work),
            "--output-dir", str(work / "delivery"),
            "--job-id", job_directory.name,
            "--skill", "spiral-fmmg-patent-sar",
            "--operation", "analyze-sar",
            "--summary", "patent SAR report: scaffold clusters, R-group table and matched pairs",
            "--primary", "report.html",
            "--presentation-kind", "sar-report",
            "--delivery-mode", delivery_mode,
        ]
        if public_base:
            delivery_argv.extend(("--public-base-url", public_base))
        steps.append(_step("emit-delivery", repository, delivery_argv, timeout=600))
        outputs.append("work/delivery")
    elif skill == "molecule-image-to-smiles" and operation == "validate-transcription":
        allowed = {"smiles", "molecule_id", "source_image", "confidence", "stereo_status",
                   "visual_match", "note", "delivery"}
        _keys(parameters, allowed, {"smiles", "molecule_id"})
        delivery_mode = _string(parameters, "delivery") or "url"
        if delivery_mode not in {"url", "embedded", "both"}:
            raise AdapterError("delivery must be one of: url, embedded, both")
        public_base = os.getenv("FMMG_PUBLIC_BASE_URL", "").strip()
        smiles = _string(parameters, "smiles", required=True)
        molecule_id = _string(parameters, "molecule_id", required=True)
        confidence = _string(parameters, "confidence") or "medium"
        if confidence not in {"high", "medium", "low"}:
            raise AdapterError("confidence must be one of: high, medium, low")
        stereo_status = _string(parameters, "stereo_status") or "unspecified"
        if stereo_status not in {"confirmed", "partial", "unspecified", "not_applicable"}:
            raise AdapterError("stereo_status must be one of: confirmed, partial, unspecified, not_applicable")
        visual_match = _string(parameters, "visual_match") or "pending"
        if visual_match not in {"confirmed", "pending", "mismatch", "ambiguous"}:
            raise AdapterError("visual_match must be one of: confirmed, pending, mismatch, ambiguous")
        notes = parameters.get("note") or []
        if isinstance(notes, str):
            notes = [notes]
        if not isinstance(notes, list) or any(not isinstance(item, (str, int, float)) for item in notes):
            raise AdapterError("note must be a string or a list of strings")
        source_image = _artifact(artifacts, parameters, "source_image")
        output = work / "transcription"
        argv = [
            python,
            _script(repository, ".agents/skills/molecule-image-to-smiles/scripts/validate_and_render.py"),
            "--smiles", smiles,
            "--id", molecule_id,
            "--out-dir", str(output),
            "--confidence", confidence,
            "--stereo-status", stereo_status,
            "--visual-match", visual_match,
        ]
        if source_image:
            argv.extend(("--source-image", source_image))
        for item in notes:
            argv.extend(("--note", str(item)))
        steps.append(_step("validate-transcription", repository, argv, timeout=600))
        outputs.append("work/transcription")
        delivery_argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
            "--source-dir", str(output),
            "--work-root", str(work),
            "--output-dir", str(work / "delivery"),
            "--job-id", job_directory.name,
            "--skill", "molecule-image-to-smiles",
            "--operation", "validate-transcription",
            "--summary", "structure transcription checked and rendered back for visual comparison",
            "--primary", f"{molecule_id}.png",
            "--presentation-kind", "transcription-check",
            "--delivery-mode", delivery_mode,
        ]
        if public_base:
            delivery_argv.extend(("--public-base-url", public_base))
        steps.append(_step("emit-delivery", repository, delivery_argv, timeout=600))
        outputs.append("work/delivery")
    elif skill == "spiral-fmmg-admet" and operation == "predict":
        allowed = {"molecules", "id_column", "smiles_column", "label", "delivery"}
        _keys(parameters, allowed, {"molecules"})
        delivery_mode = _string(parameters, "delivery") or "url"
        if delivery_mode not in {"url", "embedded", "both"}:
            raise AdapterError("delivery must be one of: url, embedded, both")
        public_base = os.getenv("FMMG_PUBLIC_BASE_URL", "").strip()
        molecules = _artifact(artifacts, parameters, "molecules", required=True)
        label = _string(parameters, "label") or "admet"
        output = work / "admet"
        argv = [
            # The ADMET environment, not the worker's: admet_ai's chemprop and torch clash with
            # the generation worker's torch, which is the reason this Skill is separate.
            _admet_python(),
            _script(repository, ".agents/skills/spiral-fmmg-admet/scripts/predict.py"),
            "--molecules", str(molecules),
            "--out-dir", str(output),
            "--label", label,
        ]
        for key, flag in (("id_column", "--id-column"), ("smiles_column", "--smiles-column")):
            value = _string(parameters, key)
            if value:
                argv.extend((flag, value))
        steps.append(_step("predict-admet", repository, argv, timeout=7200))
        outputs.append("work/admet")
        delivery_argv = [
            python,
            _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py"),
            "--source-dir", str(output),
            "--work-root", str(work),
            "--output-dir", str(work / "delivery"),
            "--job-id", job_directory.name,
            "--skill", "spiral-fmmg-admet",
            "--operation", "predict",
            "--summary", "ADMET-AI predictions for one molecule list",
            "--primary", "admet_predictions.csv",
            "--presentation-kind", "admet-table",
            "--delivery-mode", delivery_mode,
        ]
        if public_base:
            delivery_argv.extend(("--public-base-url", public_base))
        steps.append(_step("emit-delivery", repository, delivery_argv, timeout=600))
        outputs.append("work/delivery")
    else:
        raise AdapterError(f"execution adapter is not implemented for {skill}:{operation}")

    return ExecutionPlan(
        skill=skill,
        operation=operation,
        steps=tuple(steps),
        fixtures=fixtures,
        expected_outputs=tuple(outputs),
        resolution=resolution,
    )


def write_private_plan(path: Path, plan: ExecutionPlan) -> None:
    value = {
        "schema": "spiral.fmmg.worker-plan.v1",
        "skill": plan.skill,
        "operation": plan.operation,
        "steps": [item.private_record() for item in plan.steps],
        "expected_outputs": list(plan.expected_outputs),
        "resolution": dict(plan.resolution),
    }
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
