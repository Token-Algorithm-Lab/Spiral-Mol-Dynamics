"""CPU-only MCP round trip on an isolated checkout, with real TPR inspection."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--gmx", type=Path, required=True)
    parser.add_argument("--tpr", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    args.state.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.repository.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "../skills/spiral-md/scripts"))
    from services.skill_gateway.app import create_app
    from services.skill_gateway.execution import GPU_OPERATIONS
    from fastapi.testclient import TestClient
    import md_worker

    gmx = args.gmx.resolve()
    links = subprocess.check_output(["ldd", str(gmx)], text=True)
    components = [{"role": "gmx", "path": str(gmx), "sha256": md_worker.sha256(gmx)}]
    for role, soname in (("libgromacs", "libgromacs.so.11"), ("esp_plugin", "libspiralesp.so"),
                         ("pairlist_plugin", "libspiralpairlist.so")):
        match = re.search(r"^\s*" + re.escape(soname) + r"\s+=>\s+(\S+)", links, re.M)
        absolute = re.search(r"^\s*(/\S*/" + re.escape(soname) + r")\s+\(", links, re.M)
        path = Path(match.group(1) if match else absolute.group(1)).resolve()
        components.append({"role": role, "path": str(path), "soname": soname,
                           "sha256": md_worker.sha256(path)})
    profile = {"enabled": True, "build_id": "3090-existing-build-diagnostic-only",
               "gmx": str(gmx), "components": components, "cpu_threads": 1,
               "max_steps": 50000, "timeout_seconds": 1800, "pme_orders": [6],
               "native_banner": "SPIRAL native: device coordinates",
               "environment": {"SPIRAL_GPU_NATIVE": "1", "SPIRAL_GPU_SHORT_RANGE": "1"}}
    profiles = args.state / "engine-profiles.json"
    md_worker.write_json(profiles, {"profiles": {"diagnostic-only": profile}})
    os.environ.update(FMMG_MD_PROFILES=str(profiles), FMMG_ENABLE_EXECUTION="1",
                      FMMG_EXECUTION_ALLOWLIST="spiral-md:preflight",
                      FMMG_WORKER_PYTHON=sys.executable, FMMG_MD_PYTHON=sys.executable,
                      FMMG_GPU_DEVICES="")
    app = create_app(args.repository.resolve(), args.state.resolve())
    client = TestClient(app)

    def mcp(method, params=None, allow_error=False):
        response = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1,
                                             "method": method, "params": params or {}})
        assert response.status_code == 200, response.text
        decoded = response.json()
        if allow_error and "error" in decoded:
            return {"rpc_error": decoded["error"]}
        assert "error" not in decoded, decoded
        return decoded["result"]

    def call(name, arguments):
        result = mcp("tools/call", {"name": name, "arguments": arguments})
        assert not result.get("isError"), result
        return result.get("structuredContent") or json.loads(result["content"][0]["text"])

    inventory = mcp("tools/list")
    assert "spiral_md" in {tool["name"] for tool in inventory["tools"]}
    started = call("fmmg_get_started", {"skill": "spiral-md"})
    description = call("fmmg_get_skill", {"name": "spiral-md"})
    assert "simulate" in description["operation_contracts"], description
    assert ("spiral-md", "simulate") in GPU_OPERATIONS
    assert ("spiral-md", "analyze") not in GPU_OPERATIONS
    resources = mcp("resources/list")["resources"]
    reference_uri = "skill://spiral-fmmg/spiral-md/references/prepared-system.md"
    assert reference_uri in {item["uri"] for item in resources}
    mcp("resources/read", {"uri": reference_uri})
    store = app.state.artifact_store
    artifact = store.create(kind="md-integration-fixture")
    artifact_id = artifact["artifact_id"]
    prefix = "artifact://" + artifact_id + "/"
    target_uri = prefix + "target_profile.json"
    tpr_uri = prefix + "input.tpr"
    store.put(artifact_id, "target_profile.json", json.dumps({
        "schema": "spiral.fmmg.target-profile.v1", "target_profile_id": "FcRn-integration-test"
    }).encode())
    store.put(artifact_id, "input.tpr", args.tpr.read_bytes())
    manifest = {"schema": "spiral.md.prepared-system.v1", "tpr": tpr_uri,
                "tpr_sha256": md_worker.sha256(args.tpr), "target_profile": target_uri,
                "engine_profile": "diagnostic-only", "coordinate_frame": "pre-existing-FcRn-benchmark",
                "candidate_ids": [], "preparation": {
                    "force_field": "pre-existing benchmark; diagnostic-only",
                    "protonation": "pre-existing benchmark; diagnostic-only",
                    "equilibration": "pre-existing benchmark; diagnostic-only"}}
    store.put(artifact_id, "prepared.json", json.dumps(manifest).encode())
    store.finalize(artifact_id)
    parameters = {"prepared_system": prefix + "prepared.json", "target_profile": target_uri}
    plan = call("spiral_md", {"action": "preflight", "dry_run": True,
                              "campaign": "MD-integration-test", "parameters": parameters})
    assert not plan["execution_dispatched"], plan
    planned_job = plan["job"]["job_id"]
    assert plan["job"]["status"] == "PLANNED", plan
    dispatched = call("spiral_md", {"action": "preflight", "dry_run": False,
                                    "campaign": "MD-integration-test", "parameters": parameters})
    assert dispatched["execution_dispatched"], dispatched
    completed_job = dispatched["job"]["job_id"]
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        status = call("fmmg_get_job", {"job_id": completed_job})
        if status["status"] in {"COMPLETE", "FAILED"}:
            break
        time.sleep(0.5)
    assert status["status"] == "COMPLETE", status
    assert status.get("delivery", {}).get("schema") == "spiral.fmmg.delivery.v1", status
    call("fmmg_list_job_files", {"job_id": completed_job})
    call("fmmg_fetch_delivery", {"job_id": completed_job})
    # A benchmark with disabled trajectory output must not become a user simulation.
    invalid = mcp("tools/call", {"name": "spiral_md", "arguments": {
        "action": "simulate", "campaign": "MD-integration-test", "dry_run": True,
        "parameters": {**parameters, "duration_ns": 0.1}}}, allow_error=True)
    assert invalid.get("rpc_error") or invalid.get("isError") or invalid.get("structuredContent", {}).get("job", {}).get("status") == "FAILED", invalid
    blocked = mcp("tools/call", {"name": "spiral_md", "arguments": {
        "action": "preflight", "dry_run": True, "campaign": "MD-integration-test",
        "parameters": {**parameters, "command": "not-accepted"}}}, allow_error=True)
    assert blocked.get("rpc_error") or blocked.get("isError") or blocked.get("structuredContent", {}).get("job", {}).get("status") == "FAILED", blocked
    receipt = {"schema": "spiral.md.mcp-integration-test.v1", "status": "PASS",
               "registry_version": app.state.registry.version, "tool_count": len(inventory["tools"]),
               "skills": len(app.state.registry.skills()), "preflight_job": completed_job,
               "preflight": json.loads((args.state / "jobs" / completed_job / "work/md/preflight.json").read_text()),
               "checks": ["tool discovery", "live operation contracts", "published reference",
                          "dry run does not dispatch", "CPU preflight worker COMPLETE",
                          "delivery manifest", "job file listing", "delivery fetch",
                          "trajectory-disabled TPR refused", "client command injection refused",
                          "simulate shares GPU admission; analysis does not reserve GPU"],
               "gpu_compute_dispatched": False, "public_service_modified": False}
    md_worker.write_json(args.receipt, receipt)
    print(json.dumps({key: value for key, value in receipt.items() if key != "preflight"}, indent=2))


if __name__ == "__main__":
    main()
