"""Install the MD extension into an explicit FMMG checkout; never restart services."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

from md_adapter import REGISTRATION

HOOK_CONTRACT = '''    if skill == "spiral-md":
        from .md_adapter import public_contracts
        return public_contracts()
'''
HOOK_PLAN = '''    if skill == "spiral-md":
        from .md_adapter import build_md_plan
        return build_md_plan(repository, job_directory, operation, parameters, artifacts)
'''


def extend_execution(source):
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    additions = []
    for name, hook in (("public_operation_contracts", HOOK_CONTRACT), ("build_plan", HOOK_PLAN)):
        function = functions.get(name)
        if function is None or "skill" not in {arg.arg for arg in function.args.args}:
            raise ValueError(f"incompatible gateway: missing {name}(skill=...)")
        segment = ast.get_source_segment(source, function)
        if "from .md_adapter import" in segment:
            if hook.strip() not in segment:
                raise ValueError("a different MD extension is already installed")
            continue
        first = function.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            first = function.body[1]
        additions.append((first.lineno - 1, hook))
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "GPU_OPERATIONS" for target in node.targets)]
    if len(assignments) != 1 or not isinstance(assignments[0].value, ast.Set):
        raise ValueError("incompatible gateway GPU operation registry")
    registry = assignments[0]
    original = ast.get_source_segment(source, registry)
    expected = '("spiral-md", "simulate")'
    replacement = original
    values = ast.literal_eval(registry.value)
    if ("spiral-md", "simulate") not in values:
        replacement = original[:-1] + ", " + expected + "}"
    lines = source.splitlines(keepends=True)
    start = registry.lineno - 1
    stop = registry.end_lineno
    lines[start:stop] = [replacement + "\n"]
    # The live registry assignment occupies one line. Refuse rather than shifting hooks.
    if stop - start != 1:
        raise ValueError("GPU registry formatting changed; review the gateway hook manually")
    for position, hook in sorted(additions, reverse=True):
        lines.insert(position, hook)
    patched = "".join(lines)
    ast.parse(patched)
    return patched


def extend_placement(source, role):
    replacements = {
        "runtime.py": ("place(parameters, self.state)",
                       "place(placement_parameters(record.name, parameters), self.state)"),
        "scheduler.py": ("place(parameters, self.state)",
                         'place(placement_parameters(str(request.get("skill")), parameters), self.state)'),
        "gpu.py": ("exclusive[device] = exclusive[device] or _exclusive(parameters)",
                   'exclusive[device] = exclusive[device] or request.get("skill") == "spiral-md" or _exclusive(parameters)'),
    }
    old, new = replacements[role]
    if new in source:
        return source
    if source.count(old) != 1:
        raise ValueError(f"GPU admission hook changed; review {role} manually")
    source = source.replace(old, new, 1)
    if role != "gpu.py":
        anchor = "from __future__ import annotations\n"
        if source.count(anchor) != 1:
            raise ValueError(f"unexpected module header: {role}")
        source = source.replace(anchor, anchor + "\nfrom .md_adapter import placement_parameters\n", 1)
    ast.parse(source)
    return source


def install(repository, apply=False):
    repository = Path(repository).resolve(strict=True)
    gateway = repository / "services/skill_gateway"
    execution = gateway / "execution.py"
    registry = repository / ".agents/skills/_shared/spiral-fmmg/v1/service-registry.json"
    source = execution.read_text(encoding="utf-8")
    patched = extend_execution(source)
    placement_patches = {}
    for role in ("runtime.py", "scheduler.py", "gpu.py"):
        original = (gateway / role).read_text(encoding="utf-8")
        placement_patches[role] = extend_placement(original, role)
    config = json.loads(registry.read_text(encoding="utf-8"))
    existing = config["skills"].get("spiral-md")
    if existing is not None and existing != REGISTRATION:
        raise ValueError("existing spiral-md registration differs; refusing overwrite")
    if existing is None:
        config["skills"]["spiral-md"] = REGISTRATION
        major, minor, patch = config["version"].split(".")
        config["version"] = f"{major}.{minor}.{int(patch) + 1}"
    root = Path(__file__).resolve().parent
    skill = root.parents[1] / "skills/spiral-md"
    if not (skill / "SKILL.md").is_file():
        raise ValueError("integration package does not contain its Skill")
    skill_target = repository / ".agents/skills/spiral-md"
    module_target = gateway / "md_adapter.py"
    # New capabilities stay in new files. Only the two dispatch hooks and registry are shared.
    for src, dst in [(root / "md_adapter.py", module_target)] + [
        (path, skill_target / path.relative_to(skill)) for path in skill.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    ]:
        if dst.exists() and dst.read_bytes() != src.read_bytes():
            raise ValueError(f"existing destination differs; refusing overwrite: {dst}")
    result = {"repository": str(repository), "applied": apply,
              "registry_version": config["version"],
              "execution_before_sha256": hashlib.sha256(source.encode()).hexdigest(),
              "execution_after_sha256": hashlib.sha256(patched.encode()).hexdigest(),
              "tool": "spiral_md", "operations": REGISTRATION["operations"]}
    if apply:
        if patched != source:
            execution.write_text(patched, encoding="utf-8")
        if existing is None:
            registry.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for role, value in placement_patches.items():
            if (gateway / role).read_text(encoding="utf-8") != value:
                (gateway / role).write_text(value, encoding="utf-8")
        shutil.copyfile(root / "md_adapter.py", module_target)
        shutil.copytree(skill, skill_target, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(install(args.repository, args.apply), indent=2))
