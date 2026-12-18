"""Spiral-MD plans using the existing FMMG job, artifact and GPU machinery."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

SKILL = "spiral-md"
REGISTRATION = {
    "primary_tool": "spiral_md",
    "service": "molecular-dynamics-worker",
    "execution_class": "gpu",
    "operations": ["describe", "preflight", "simulate", "analyze", "status"],
    "mutating_operations": ["preflight", "simulate", "analyze"],
}


def placement_parameters(skill, parameters):
    # Reuse the broker's exclusive-device mode without adding it to scientific inputs.
    return {**parameters, "performance_mode": "latency"} if skill == SKILL else parameters


def public_contracts():
    inputs = ["prepared_system", "target_profile"]
    return {
        "status": {"adapter": "immediate", "required": ["job_id"], "optional": []},
        "preflight": {
            "adapter": "worker", "required": inputs, "optional": ["delivery"],
            "artifact_uri_fields": inputs,
            "notes": "CPU-only engine/TPR inspection; not chemical preparation or equilibration.",
        },
        "simulate": {
            "adapter": "worker", "required": inputs + ["duration_ns"],
            "optional": ["gpus", "gpu_devices", "delivery"],
            "artifact_uri_fields": inputs,
            "notes": "One local GPU; prepared TPR and registered native profile only. No fallback.",
        },
        "analyze": {
            "adapter": "worker", "required": ["simulation"],
            "optional": ["selection", "stride", "delivery"],
            "artifact_uri_fields": ["simulation"],
            "notes": "Aligned RMSD/RMSF from a COMPLETE simulation receipt; not binding affinity.",
        },
    }


def build_md_plan(repository, job_directory, operation, parameters, artifacts):
    # Import here: execution imports this module to expose contracts during startup.
    from .execution import (
        AdapterError, ExecutionPlan, ExecutionStep, _artifact, _keys, _python,
        _script, _string, refuse_foreign_campaign,
    )
    from .state import FileStateStore

    contract = public_contracts().get(operation)
    if not contract or operation == "status":
        raise AdapterError(f"unsupported Spiral-MD worker operation: {operation}")
    _keys(parameters, set(contract["required"] + contract["optional"]), set(contract["required"]))
    work = job_directory.resolve() / "work"
    output = work / ("analysis" if operation == "analyze" else "md")
    fixture_path = work / "md_request.json"
    runner = _script(repository, ".agents/skills/spiral-md/scripts/md_worker.py")
    profiles_path = os.getenv("FMMG_MD_PROFILES")
    if not profiles_path or not Path(profiles_path).is_file():
        raise AdapterError("Spiral-MD engine profiles are not configured (FMMG_MD_PROFILES)")
    python = os.getenv("FMMG_MD_PYTHON", _python())
    payload = {"operation": operation, "job_id": job_directory.name, "output": str(output)}
    nested_refs = []
    resolution = {}

    if operation in {"preflight", "simulate"}:
        if any(not isinstance(parameters.get(key), str)
               or not parameters[key].startswith(("artifact://", "job://"))
               for key in ("prepared_system", "target_profile")):
            raise AdapterError("MD inputs must be registered artifact:// or job:// files")
        prepared_path = _artifact(artifacts, parameters, "prepared_system", required=True)
        target_path = _artifact(artifacts, parameters, "target_profile", required=True)
        try:
            manifest = json.loads(Path(prepared_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise AdapterError("prepared_system must be a JSON manifest") from exc
        if not isinstance(manifest, dict) or manifest.get("schema") != "spiral.md.prepared-system.v1":
            raise AdapterError("prepared_system requires schema spiral.md.prepared-system.v1")
        if manifest.get("target_profile") != parameters["target_profile"]:
            raise AdapterError("prepared-system Target Profile does not match the requested reference")
        nested_refs = [manifest.get("tpr"), manifest["target_profile"]]
        if not isinstance(manifest.get("tpr"), str) or not manifest["tpr"].startswith(("artifact://", "job://")):
            raise AdapterError("prepared-system TPR must be a registered artifact:// or job:// file")
        try:
            tpr = str(artifacts.resolve(manifest["tpr"], require_file=True))
        except (KeyError, TypeError, ValueError) as exc:
            raise AdapterError("prepared-system TPR reference does not resolve") from exc
        duration = parameters.get("duration_ns")
        if operation == "simulate" and (
            isinstance(duration, bool) or not isinstance(duration, (float, int))
            or not math.isfinite(duration) or duration <= 0
        ):
            raise AdapterError("duration_ns must be a positive finite number")
        if parameters.get("gpus", 1) != 1 or isinstance(parameters.get("gpus", 1), bool):
            raise AdapterError("this Spiral-MD adapter supports exactly one local GPU")
        devices = parameters.get("gpu_devices")
        if devices is not None and (not isinstance(devices, str) or not devices.isdigit()):
            raise AdapterError("gpu_devices must identify one local GPU")
        payload.update({
            "manifest": manifest, "tpr_path": tpr, "target_path": target_path,
            "input_refs": {key: parameters[key] for key in ("prepared_system", "target_profile")},
            "duration_ns": duration, "gpu_devices": devices,
        })
    else:
        receipt_path = _artifact(artifacts, parameters, "simulation", required=True)
        uri = parameters["simulation"]
        if not uri.startswith("job://"):
            raise AdapterError("analysis requires a job:// simulation receipt")
        source_id = uri[6:].split("/", 1)[0]
        state = FileStateStore(artifacts.root.parent)
        source = state.get_job(source_id)
        if (source.get("skill"), source.get("operation"), source.get("status")) != (
            SKILL, "simulate", "COMPLETE"
        ):
            raise AdapterError("analysis requires a COMPLETE Spiral-MD simulation")
        if uri != f"job://{source_id}/md/md_receipt.json":
            raise AdapterError("analysis requires the simulation's canonical md_receipt.json")
        receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
        if receipt.get("schema") != "spiral.md.simulation.v1" or receipt.get("job_id") != source_id:
            raise AdapterError("simulation receipt identity mismatch")
        refs = receipt.get("output_refs", {})
        expected = {"tpr": f"job://{source_id}/md/run.tpr", "trajectory": f"job://{source_id}/md/run.xtc"}
        if any(refs.get(key) != value for key, value in expected.items()):
            raise AdapterError("simulation output lineage mismatch")
        stride = parameters.get("stride", 1)
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise AdapterError("stride must be a positive integer")
        selection = _string(parameters, "selection") or "protein and name CA"
        payload.update({
            "simulation": receipt, "stride": stride, "selection": selection,
            "tpr_path": str(artifacts.resolve(refs["tpr"], require_file=True)),
            "trajectory_path": str(artifacts.resolve(refs["trajectory"], require_file=True)),
        })
        nested_refs = [uri]

    # References inside a manifest must obey the same campaign isolation as top-level inputs.
    request_path = job_directory / "REQUEST.json"
    if request_path.is_file():
        request = json.loads(request_path.read_text(encoding="utf-8"))
        refuse_foreign_campaign(FileStateStore(artifacts.root.parent), job_directory.name,
                                {**request, "parameters": {"nested_refs": nested_refs}})
    if profiles_path:
        payload["profiles_path"] = str(Path(profiles_path).resolve())
    delivery = parameters.get("delivery", "url")
    if delivery not in {"url", "embedded", "both"}:
        raise AdapterError("delivery must be url, embedded or both")

    # CPU-only validation runs for a dry run too; no scientific compute is dispatched.
    import importlib.util
    spec = importlib.util.spec_from_file_location("spiral_md_worker", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        inspection = module.validate_request(payload)
    except (ValueError, OSError) as exc:
        raise AdapterError(str(exc)) from exc
    resolution.update(inspection)
    timeout = int(inspection.get("timeout_seconds", 1800))
    steps = [ExecutionStep("spiral-md-" + operation,
                           (python, runner, "--request", str(fixture_path)),
                           repository.resolve(), timeout_seconds=timeout + 120)]
    emit = _script(repository, ".agents/skills/spiral-fmmg-local-gallery/scripts/emit_delivery.py")
    argv = [python, emit, "--source-dir", str(output), "--work-root", str(work),
            "--output-dir", str(work / "delivery"), "--job-id", job_directory.name,
            "--skill", SKILL, "--operation", operation,
            "--summary", "Spiral-MD " + operation, "--primary", "report.html",
            "--presentation-kind", "molecular-dynamics", "--delivery-mode", delivery]
    if os.getenv("FMMG_PUBLIC_BASE_URL"):
        argv += ["--public-base-url", os.environ["FMMG_PUBLIC_BASE_URL"]]
    steps.append(ExecutionStep("emit-delivery", tuple(argv), repository.resolve(), timeout_seconds=600))
    return ExecutionPlan(SKILL, operation, tuple(steps),
                         {"work/md_request.json": (json.dumps(payload, indent=2) + "\n").encode()},
                         (f"work/{output.name}", "work/delivery"), resolution)
