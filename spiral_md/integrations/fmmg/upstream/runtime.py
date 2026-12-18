from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
import socket
import subprocess
import sys
import threading
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import ArtifactError, ArtifactStore
from .execution import (
    GPU_OPERATIONS,
    AdapterError,
    build_plan,
    plan_alias,
    public_operation_contracts,
    refuse_foreign_campaign,
    validate_generation_gpu_parameters,
)
from .gpu import PlacementError, place, queue_depth, queued_reason
from .registry import RegistryError, SkillRecord, SkillRegistry
from .state import FileStateStore, StateError, normalize_campaign


class ToolError(ValueError):
    pass


# Quotas are OFF by default and stay off until someone turns them on with FMMG_QUOTA_ENABLED=1.
# During evaluation a limit only hides the problem being looked for, so the default has to be
# "no budget" rather than "a generous budget". When it is on it stops a runaway loop, not
# normal work: the defaults are far above what one client does in an hour, and an operator only
# lowers them deliberately (env or the quota file).
QUOTA_DEFAULTS = {"max_running": 4, "max_jobs_per_hour": 200, "max_plans_per_hour": 600}


def _quota_enabled() -> bool:
    return (os.getenv("FMMG_QUOTA_ENABLED") or "").strip().lower() in {"1", "true", "yes", "on"}


def _worker_runtime_probe(worker_python: str) -> dict[str, Any]:
    """Probe the interpreter that actually runs Skill scripts, once, by asking it directly.

    The gateway process is not the interpreter the Skills run under, and a config file can lie -
    the env file already pins a source commit that is no longer HEAD, and the worker's RDKit is
    older than FlowR declares. The only thing that cannot lie is the interpreter answering for
    itself, so that is what the environment reports.
    """
    probe = (
        "import json, sys\n"
        "out = {'python': sys.version.split()[0], 'executable': sys.executable}\n"
        "for name in ('rdkit', 'torch', 'gemmi', 'biotite', 'lightning', 'pydantic'):\n"
        "    try:\n"
        "        mod = __import__(name)\n"
        "        out[name] = getattr(mod, '__version__', 'unknown')\n"
        "    except Exception:\n"
        "        out[name] = None\n"
        "try:\n"
        "    import torch\n"
        "    out['cuda_available'] = bool(torch.cuda.is_available())\n"
        "    out['gpu_count'] = int(torch.cuda.device_count())\n"
        "    out['gpu_names'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]\n"
        "except Exception:\n"
        "    pass\n"
        "print(json.dumps(out))\n"
    )
    try:
        completed = subprocess.run(
            [worker_python, "-c", probe],
            check=True, capture_output=True, text=True, timeout=180,
        )
    except Exception as exc:  # noqa: BLE001 - report the failure, do not crash the gateway
        return {"interpreter": worker_python, "error": f"{type(exc).__name__}: {exc}"}
    for line in reversed(completed.stdout.strip().splitlines()):
        if line.lstrip().startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                pass
    return {"interpreter": worker_python, "error": "no JSON in probe output"}


def _quota_limits(caller: dict[str, Any]) -> dict[str, int]:
    limits = dict(QUOTA_DEFAULTS)
    for key, env in (("max_running", "FMMG_QUOTA_MAX_RUNNING"),
                     ("max_jobs_per_hour", "FMMG_QUOTA_MAX_JOBS_PER_HOUR"),
                     ("max_plans_per_hour", "FMMG_QUOTA_MAX_PLANS_PER_HOUR")):
        raw = (os.getenv(env) or "").strip()
        if raw.isdigit():
            limits[key] = int(raw)
    try:
        table = json.loads(
            Path(os.getenv("FMMG_QUOTA_FILE", "/etc/spiral-fmmg/quotas.json"))
            .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return limits
    if not isinstance(table, dict):
        return limits
    # Most specific wins: the caller's own name, then its id, then the "*" default.
    for key in (caller.get("name"), caller.get("id"), "*"):
        entry = table.get(key) if isinstance(key, str) else None
        if isinstance(entry, dict):
            for name, value in entry.items():
                if name in limits and isinstance(value, int) and not isinstance(value, bool):
                    limits[name] = value
    return limits


# The chains that actually exist, written as calls rather than as prose. Each recipe is the
# minimum that works, so a client can copy one, change the identifiers, and be right.
RECIPES: tuple[dict[str, Any], ...] = (
    {
        "goal": "从一个靶点结构号到一批分子",
        "when": "还没有任何输入，只有 RCSB 结构号",
        "steps": [
            {"tool": "spiral_fmmg_target_qualify", "action": "qualify", "dry_run": False,
             "campaign": "6VGL-onboarding", "parameters": {"pdb_id": "6VGL", "ligand_ccd": "RXT",
                                                      "receptor_chains": "A", "pocket_cutoff": 6.0, "k": 16}},
            {"tool": "spiral_flowr_generate", "action": "generate", "dry_run": False,
             "campaign": "6VGL-onboarding",
             "parameters": {"target_profile": "job://<qualify-job-id>/qualify/target_profile.json",
                            "sample_count": 16, "delivery": "url"}},
        ],
        "result": "第二步先把 <qualify-job-id> 换成第一步返回的 job_id；同战役引用无需 allow_foreign_campaign。交付里的 delivery.presentation.url 是分子图库。",
    },
    {
        "goal": "把生成作业的分子直接做官方化学初筛",
        "when": "Spiral-FlowR 生成作业已完成，想把其 unique 3D 分子送入 MCP 化学初筛",
        "steps": [
            {"tool": "spiral_fmmg_chem_screen", "action": "screen", "dry_run": False,
             "campaign": "6VGL-onboarding",
             "parameters": {"input": "job://<generation-job-id>/delivery/molecules.sdf",
                            "target_profile": "job://<qualify-job-id>/qualify/target_profile.json",
                            "target_id": "6VGL-RXT", "stop_after": "screened", "delivery": "url"}},
        ],
        "result": "替换两个 job_id，保持同一 campaign；跨战役引用才需 allow_foreign_campaign。正式初筛由 MCP 服务端运行，不用先下载到本地 RDKit。若 Target Profile 没有靶点硬窗，结果是宽松默认筛查；专家残基偏好需另行确认后再加 interaction_queries。",
    },
    {
        "goal": "把一批分子做廉价筛选",
        "when": "手上已有一批 SMILES，想做可行性与成药性过滤",
        "steps": [
            {"tool": "spiral_fmmg_chem_screen", "action": "screen", "dry_run": False,
             "campaign": "screening-example",
             "parameters": {"input": "artifact://<id>/molecules.smi", "stop_after": "screened"}},
        ],
        "result": "把 <id> 换成已 finalize 的 artifact id；无需预先创建 db 或 config。结果含 screened 队列、全漏斗理由码和指标页。",
    },
    {
        "goal": "保留母核设计类似物",
        "when": "有一个已知先导，想换取代基而不是换骨架",
        "steps": [
            {"tool": "spiral_fmmg_local_lead_optimize", "action": "optimize", "dry_run": False,
             "campaign": "lead-example",
             "parameters": {"spec": "artifact://<id>/spec.json", "parent_smiles": "CCc1ccccc1",
                            "delivery": "url"}},
        ],
        "result": "枚举出的类似物矩阵；spec 里的 example 可在技能 references 里取到",
    },
    {
        "goal": "对一个靶点做对接",
        "when": "已有受体与配体文件",
        "steps": [
            {"tool": "spiral_schrodinger_glide", "action": "preflight", "dry_run": False,
             "campaign": "docking-example", "parameters": {}},
            {"tool": "spiral_schrodinger_glide", "action": "prepare-receptor", "dry_run": False,
             "campaign": "docking-example",
             "parameters": {"run_id": "r1", "input": "artifact://<id>/receptor.pdb"}},
            {"tool": "spiral_schrodinger_glide", "action": "prepare-ligands", "dry_run": False,
             "campaign": "docking-example",
             "parameters": {"run_id": "r1", "input": "artifact://<id>/ligands.sdf"}},
            {"tool": "spiral_schrodinger_glide", "action": "grid", "dry_run": False,
             "campaign": "docking-example",
             "parameters": {"run_id": "r1", "receptor": "job://<prepare-receptor-job-id>/prepare-receptor/receptor_prep.maegz",
                            "center": [56.78, -5.61, 24.14]}},
            {"tool": "spiral_schrodinger_glide", "action": "dock", "dry_run": False,
             "campaign": "docking-example",
             "parameters": {"run_id": "r1", "grid": "job://<job>/...", "ligands": "job://<job>/..."}},
            {"tool": "spiral_schrodinger_glide", "action": "collect", "dry_run": False,
             "campaign": "docking-example",
             "parameters": {"run_id": "r1", "pose_viewer": "job://<job>/..."}},
        ],
        "result": "grid 的示例中心仅适用于 6VGL，其他受体必须从同一坐标系的观测配体计算中心；各 job:// 用上一步实际交付路径替换。输出 poses.sdf 与 GlideScore 排序。",
    },
    {
        "goal": "看一个候选的 PBPK 暴露曲线",
        "when": "需要一个 PK-Sim 模型（或用自带的 Aciclovir 示例试跑）",
        "steps": [
            {"tool": "spiral_fmmg_pbpk", "action": "simulate", "dry_run": False,
             "campaign": "pbpk-example",
             "parameters": {"label": "candidate-1", "delivery": "url"}},
        ],
        "result": "浓度-时间曲线 + PK 摘要（Cmax/Tmax/AUC/t½）+ 模型哈希与引擎版本",
    },
    {
        "goal": "一批分子的相对暴露筛查",
        "when": "已有含 midazolam 参照物的 ADMET 表，想按相对暴露排序",
        "steps": [
            {"tool": "spiral_fmmg_pbpk", "action": "screen", "dry_run": False,
             "campaign": "pbpk-screen-example",
             "parameters": {"admet_table": "job://<admet-job-id>/admet/admet_predictions.csv", "scenario": 20,
                            "label": "batch", "delivery": "url"}},
        ],
        "result": "先用 spiral-fmmg-admet:predict 生成含 midazolam 参照物的表，并把 <admet-job-id> 换成其 job_id；PBPK 不会重复运行 ADMET-AI。报告按机制是否自洽分色。",
    },
    {
        "goal": "把分子做成可浏览的图库",
        "when": "已有 SMILES 清单，想给别人看",
        "steps": [
            {"tool": "spiral_fmmg_local_gallery", "action": "build", "dry_run": False,
             "campaign": "gallery-example",
             "parameters": {"target_id": "8TXY", "smiles_file": "artifact://<id>/molecules.smi",
                            "delivery": "url"}},
        ],
        "result": "自包含 HTML 图库，带专家评价回流",
    },
)

CAMPAIGN_CONVENTION = (
    "真跑必须带 campaign：每个执行请求都要写明它属于哪一项工作（例如 campaign=\"SIK2-C1\"）。"
    "campaign 是作业身份的一部分，所以一个请求只可能重放到同一项工作的作业上——这是为了防止"
    "网关自身的幂等把别的旧作业交回给调用方。服务端会自动把每次执行写进 "
    "state/campaigns/<campaign>/ledger.jsonl，不需要调用方维护。fmmg_list_jobs 不带 campaign 时列最近所有作业；"
    "传 campaign 可限到该战役。跨战役引用 job:// 必须显式传 allow_foreign_campaign=true，并记录复用原因。"
)

PROGRESS_CONVENTION = (
    "长任务自己报进度，调用方一拿到非终态回执就开始显示：generate 在作业状态的 `progress` 块里"
    "给出 phase / percent / batch / batches_total / sampled_molecules / requested_molecules / "
    "eta_s，派发回执另外带 `watch`（该轮询哪个调用、间隔几秒、哪些字段要渲染）。开始显示进度条"
    "不需要用户开口，也不是第二次操作。percent=100 只代表采样结束，交付与图库还在后面。不要解析 "
    "work/logs 下的 stdout（重定向后块缓冲）或 stderr（那是 tqdm，分母是 batch 不是分子）。"
)

PERFORMANCE_CONVENTION = (
    "生成的 performance_mode 默认为 throughput（batch_cost=8，可共享 GPU）；当用户优先要求单次作业尽快完成，"
    "且该靶点/设备已有小样本 smoke 证据时，可显式选 latency（默认 batch_cost=32，独占 GPU）。"
    "显式 batch_cost>8 也独占。网关会核对实际空闲显存；排队后轮询同一 job，不要重复提交。"
    "完成状态的 result.steps 给各阶段秒数，result.performance 给原始生成速率；K 是 raw 尝试数，"
    "不是 unique 交付数。"
)

CONVENTIONS: tuple[str, ...] = (
    "dry_run 默认是 true：只出执行计划、不真跑。要真跑必须显式传 dry_run: false。",
    "相同请求会返回同一个作业（幂等）。改一个参数才会产生新作业；重试不会重复消耗算力。",
    "输入引用只有三种：artifact://（你上传的、不可变、带哈希）、local://（服务器上的路径，"
    "必须落在运维设定的白名单目录内）、job://（某个作业的产出）。越界会被明确拒绝。",
    "本机文件先用 fmmg_create_artifact → fmmg_put_artifact_file → fmmg_finalize_artifact 上传，"
    "再以 artifact:// 引用。服务器不能写你的磁盘。",
    "交付有三档：delivery=url（默认，给可点击地址与下载索引页）、embedded（字节随回复到达）、"
    "both。结果页在 delivery.presentation.url，打开即可，不需要再去翻服务器目录。",
    "生成类操作会优先在服务端找输入（已鉴定的靶点），调用方自带输入会被记为 override 并出现在计划里。",
    PERFORMANCE_CONVENTION,
    "只有白名单放行的操作能真跑；其余返回 execution is not allowed。describe 里 executable=false 即此类。",
    "从图片转 SMILES 是调用方（有视觉能力的一侧）的活，服务端只做反渲染校验。",
    "作业是审计记录（谁在什么时候按什么参数跑过）；artifact 可以删。",
    "拿不准就先调 describe 看契约，或读该技能的 SKILL.md 资源——不要靠试错探参数。",
)

# Only advertised when the switch is on: a convention about a limit that is not applied is
# exactly the kind of stale prose that makes a client distrust the live document.
QUOTA_CONVENTION = (
    "每个调用方有自己的配额（默认宽松，只为拦住失控的循环）；超出会被明确拒绝并报出当前用量，"
    "重复同一个请求不计数。"
)


TEXT_SUFFIXES = {
    ".txt", ".json", ".jsonl", ".csv", ".tsv", ".sdf", ".mol", ".smi", ".smiles",
    ".pdb", ".cif", ".mmcif", ".log", ".md", ".yaml", ".yml", ".in", ".sh", ".py",
    ".xml", ".html", ".mae",
}
TEXT_MIMES = {"application/json", "application/x-yaml", "application/yaml"}
TERMINAL_STATUSES = {"COMPLETE", "FAILED", "BLOCKED", "SKIPPED"}


def _is_text(mime: str, suffix: str) -> bool:
    return mime.startswith("text/") or mime in TEXT_MIMES or suffix.lower() in TEXT_SUFFIXES


MAX_INLINE_BYTES = 4194304


def _decode_payload(arguments: dict[str, Any], *, key_text: str = "text", key_base64: str = "base64") -> bytes:
    text = arguments.get(key_text)
    encoded = arguments.get(key_base64)
    if (text is None) == (encoded is None):
        raise ToolError(f"provide exactly one of {key_text} or {key_base64}")
    if text is not None:
        if not isinstance(text, str):
            raise ToolError(f"{key_text} must be a string")
        return text.encode("utf-8")
    if not isinstance(encoded, str):
        raise ToolError(f"{key_base64} must be a string")
    try:
        return base64.b64decode(encoded, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"{key_base64} is not valid base64") from exc


def _payload_record(path, payload: bytes, max_bytes: int) -> dict[str, Any]:
    """Common text-or-base64 envelope for returning a stored file to a client."""
    chunk = payload[:max_bytes]
    suffix = path.suffix.lower()
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    record: dict[str, Any] = {
        "name": path.name,
        "size": len(payload),
        "returned_bytes": len(chunk),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "mime_type": mime,
        "truncated": len(payload) > max_bytes,
    }
    if _is_text(mime, suffix):
        record["encoding"] = "utf-8"
        record["text"] = chunk.decode("utf-8", errors="replace")
    else:
        record["encoding"] = "base64"
        record["base64"] = base64.b64encode(chunk).decode("ascii")
    return record


# The code that decides a job's identity: the gateway and the Skill tree. Model weights and
# third-party trees are deliberately out of scope - they are data, not the code under change.
CODE_ROOTS = ("services/skill_gateway", ".agents/skills")


def _deployed_code_digest(repository: Path) -> str:
    """A fingerprint of the code that is about to run.

    Not a git hash: `FMMG_SOURCE_COMMIT` pinned one, the deployment tree then drifted - Skills
    added, deleted and edited - and every job kept claiming the pinned commit. That is how a
    request that failed on a bug produced the same job id after the bug was fixed, and was
    therefore never re-run.
    """
    digest = hashlib.sha256()
    for root in CODE_ROOTS:
        for path in sorted((repository / root).rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            digest.update(str(path.relative_to(repository)).encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()[:12]


def _git_head(repository: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return completed.stdout.strip()


def _git_clean(repository: Path) -> bool:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repository), "status", "--porcelain", "--", *CODE_ROOTS],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return not completed.stdout.strip()


def _parse_allowlist_text(text: str) -> set[str]:
    """One `skill:action` per line; `#` starts a comment; blank lines are ignored."""
    entries: set[str] = set()
    for line in text.splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry:
            entries.add(entry)
    return entries


def source_commit(repository: Path) -> str:
    """What actually ran, told truthfully.

    `FMMG_SOURCE_COMMIT` names the commit a release came from, and a deployment is entitled to
    pin that. But the tree drifts after the deploy - Skills added, deleted and edited - and every
    job kept claiming the pinned commit, so a request that failed on a bug produced the same job
    id after the bug was fixed and was therefore never re-run. A drifted tree is now named by its
    base plus a fingerprint of the code actually present, which is what closes that gap.
    """
    # HEAD is what is actually on disk; the pin only speaks when git cannot.
    head = _git_head(repository)
    pinned = (os.getenv("FMMG_SOURCE_COMMIT") or "").strip()
    base = head or pinned or "nogit"
    if head and _git_clean(repository):
        return base
    return f"{base}-dirty.{_deployed_code_digest(repository)}"


class ToolRuntime:
    def __init__(self, registry: SkillRegistry, state: FileStateStore):
        self.registry = registry
        self.state = state
        self.artifacts = ArtifactStore(state.root / "artifacts")
        self.commit = source_commit(registry.repository)
        self._environment_cache: dict[str, Any] | None = None
        # The file-backed job create is atomic, but placement used to run before that
        # lock: two concurrent calls could both reserve the same last GPU slot.
        # The scheduler shares this lock with submission in the one gateway process.
        self._gpu_admission_lock = threading.RLock()

    def _describe(self, record: SkillRecord) -> dict[str, Any]:
        return {
            "skill": record.name,
            "description": record.description,
            "skill_uri": record.uri,
            "primary_tool": record.primary_tool,
            "service": record.service,
            "execution_class": record.execution_class,
            "operations": list(record.operations),
            "mutating_operations": list(record.mutating_operations),
            "source_commit": self.commit,
            "registry_version": self.registry.version,
            "operation_contracts": {
                name: contract
                for name, contract in public_operation_contracts(record.name).items()
                if name in record.operations
            },
        }

    def call(self, tool_name: str, arguments: dict[str, Any] | None,
             caller: dict[str, Any] | None = None) -> dict[str, Any]:
        arguments = arguments or {}
        # Validated for every tool, not only the executing ones: a malformed campaign should be
        # rejected where it is written, not silently ignored until it matters.
        try:
            normalize_campaign(arguments.get("campaign"))
        except StateError as exc:
            raise ToolError(str(exc)) from exc
        if tool_name == "fmmg_list_skills":
            return {"skills": [self._describe(item) for item in self.registry.skills()]}
        if tool_name == "fmmg_get_started":
            return self._getting_started(
                arguments.get("skill"), caller=caller,
                include_callers=bool(arguments.get("include_callers")),
            )
        if tool_name == "fmmg_get_skill":
            name = arguments.get("name")
            if not isinstance(name, str):
                raise ToolError("name is required")
            return self._describe(self.registry.get_skill(name))
        if tool_name == "fmmg_get_job":
            job_id = arguments.get("job_id")
            if not isinstance(job_id, str):
                raise ToolError("job_id is required")
            job = self.state.get_job(job_id)
            # A completed generation job is the authority for the Target Profile it used.
            # Publish only an MCP-resolvable input URI, never the whole request (which can
            # include local paths, placement, or other caller-supplied parameters).
            if job.get("skill") == "spiral-flowr-generate" and job.get("operation") == "generate":
                try:
                    request = self.state.get_request(job_id)
                except (StateError, ValueError):
                    request = {}
                parameters = request.get("parameters")
                profile = parameters.get("target_profile") if isinstance(parameters, dict) else None
                if isinstance(profile, str) and re.fullmatch(
                    r"(?:artifact|job)://[A-Za-z0-9][A-Za-z0-9._-]{0,127}/[^\s]+", profile
                ):
                    job["input_refs"] = {"target_profile": profile}
            # Who asked, when the transport could tell - diagnostic only, never an identity.
            caller_record = self.state.caller_of(job_id)
            if caller_record:
                job["caller"] = caller_record
            if job.get("status") in TERMINAL_STATUSES:
                try:
                    job["files"] = self.state.list_job_files(job_id, limit=200, hashes=False)
                except StateError:
                    job["files"] = []
            # A client has to poll this to know when a job finished, so the progress travels with
            # the status instead of behind a second call: a progress bar that appears because
            # someone remembered to ask is not a progress bar. Generation is the only long
            # operation; its worker writes work/generation/progress.json once per sampling batch.
            return self._with_delivery(attach_progress(self.state, job))
        if tool_name == "fmmg_list_jobs":
            # Discovery for client-side tooling: "what finished recently, and which of those
            # have something to hand me?" Without this a client can only poll ids it already
            # knows, which is useless for a delivery plugin.
            skill_filter = arguments.get("skill")
            operation_filter = arguments.get("operation")
            status_filter = arguments.get("status")
            for name, value in (("skill", skill_filter), ("operation", operation_filter),
                                ("status", status_filter)):
                if value is not None and not isinstance(value, str):
                    raise ToolError(f"{name} must be a string")
            limit = arguments.get("limit", 20)
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
                raise ToolError("limit must be an integer from 1 to 200")
            # History is scoped to a campaign by default. Listing everything is possible, but it
            # has to be asked for: the failure this guards against is a run quietly reading a
            # result that belongs to a different piece of work.
            campaign_value = arguments.get("campaign")
            if campaign_value is not None and not isinstance(campaign_value, str):
                raise ToolError("campaign must be a string")
            list_all = campaign_value is None or bool(arguments.get("all_campaigns")) or campaign_value == "*"
            campaign_filter = None if list_all else normalize_campaign(campaign_value)
            hidden = 0
            jobs_root = self.state.jobs
            if not jobs_root.is_dir():
                return {"jobs": [], "count": 0}
            candidates = sorted(
                (item for item in jobs_root.iterdir() if item.is_dir()),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )[:200]
            records: list[dict[str, Any]] = []
            for job_dir in candidates:
                try:
                    job = self.state.get_job(job_dir.name)
                except StateError:
                    continue
                if not list_all:
                    job_campaign = job.get("campaign")
                    if campaign_filter is None:
                        if job_campaign:
                            hidden += 1
                            continue
                    elif job_campaign != campaign_filter:
                        hidden += 1
                        continue
                if skill_filter and job.get("skill") != skill_filter:
                    continue
                if operation_filter and job.get("operation") != operation_filter:
                    continue
                if status_filter and job.get("status") != status_filter:
                    continue
                delivery = self._load_delivery(job_dir.name)
                caller_record = self.state.caller_of(job_dir.name)
                entry = {
                    "job_id": job_dir.name,
                    "campaign": job.get("campaign"),
                    "skill": job.get("skill"),
                    "operation": job.get("operation"),
                    "status": job.get("status"),
                    "created_at": job.get("created_at"),
                    "updated_at": job.get("updated_at"),
                    "caller": caller_record.get("id") or caller_record.get("address"),
                    "caller_name": caller_record.get("name"),
                    "has_delivery": delivery is not None,
                    "delivery_summary": (delivery or {}).get("summary"),
                    "manifest_uri": (delivery or {}).get("manifest_uri"),
                }
                # A list is how a client finds what is alive; an alive run carries its progress,
                # so the list can show it without a second call per job.
                records.append(self._with_gpu_placement(attach_progress(self.state, entry)))
                if len(records) >= limit:
                    break
            payload = {"jobs": records, "count": len(records),
                       "campaign": campaign_filter, "listing": "all" if list_all else "this campaign"}
            if hidden:
                payload["hidden"] = hidden
                payload["note"] = (
                    f"{hidden} job(s) from other campaigns are not listed. Pass "
                    "campaign=<id> to read one campaign history, or campaign=* "
                    "to read all of it deliberately. Every job reports the campaign it belongs to."
                )
            return payload
        if tool_name == "fmmg_list_job_files":
            job_id = arguments.get("job_id")
            if not isinstance(job_id, str):
                raise ToolError("job_id is required")
            subdir = arguments.get("subdir")
            if subdir is not None and not isinstance(subdir, str):
                raise ToolError("subdir must be a string")
            limit = arguments.get("limit", 500)
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5000:
                raise ToolError("limit must be an integer from 1 to 5000")
            hashes = arguments.get("hashes", True)
            if not isinstance(hashes, bool):
                raise ToolError("hashes must be boolean")
            job = self.state.get_job(job_id)
            return {
                "job_id": job_id,
                "skill": job.get("skill"),
                "operation": job.get("operation"),
                "status": job.get("status"),
                "files": self.state.list_job_files(job_id, subdir=subdir, limit=limit, hashes=hashes),
            }
        if tool_name == "fmmg_read_job_file":
            job_id = arguments.get("job_id")
            relative = arguments.get("path")
            if not isinstance(job_id, str) or not isinstance(relative, str):
                raise ToolError("job_id and path are required")
            max_bytes = arguments.get("max_bytes", 1048576)
            if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 1 <= max_bytes <= MAX_INLINE_BYTES:
                raise ToolError(f"max_bytes must be an integer from 1 to {MAX_INLINE_BYTES}")
            resolved, payload = self.state.read_job_file(job_id, relative)
            relative_path = resolved.relative_to(self.state.job_work_root(job_id).resolve()).as_posix()
            record = _payload_record(resolved, payload, max_bytes)
            record["job_id"] = job_id
            record["path"] = relative_path
            record["uri"] = f"job://{job_id}/{relative_path}"
            if record["truncated"]:
                record["note"] = (
                    f"truncated to {max_bytes} bytes; fetch the complete file over HTTP at "
                    f"/api/v1/jobs/{job_id}/artifacts/{record['path']}"
                )
            return record
        # ---- artifact surface: the client's own upload channel ----------------------
        # Generation accepts artifact:// inputs, but until now that scheme was reachable
        # only over HTTP. A client that speaks nothing but MCP therefore had no legal way
        # to bring its own receptor or ligand into the system.
        if tool_name == "fmmg_create_artifact":
            kind = arguments.get("kind")
            if not isinstance(kind, str) or not kind.strip():
                raise ToolError("kind is required")
            metadata = arguments.get("metadata") or {}
            if not isinstance(metadata, dict):
                raise ToolError("metadata must be an object")
            manifest = self.artifacts.create(kind=kind, metadata=metadata)
            return {
                "artifact_id": manifest["artifact_id"],
                "kind": manifest["kind"],
                "status": manifest["status"],
                "note": "put files with fmmg_put_artifact_file, then fmmg_finalize_artifact; "
                        "a FROZEN artifact is accepted as an artifact:// input by every operation",
            }
        if tool_name == "fmmg_put_artifact_file":
            artifact_id = arguments.get("artifact_id")
            relative = arguments.get("path")
            if not isinstance(artifact_id, str) or not isinstance(relative, str):
                raise ToolError("artifact_id and path are required")
            append = arguments.get("append", False)
            if not isinstance(append, bool):
                raise ToolError("append must be boolean")
            payload = _decode_payload(arguments)
            if len(payload) > MAX_INLINE_BYTES:
                raise ToolError(
                    f"a single call carries at most {MAX_INLINE_BYTES} bytes; "
                    f"send larger files in chunks with append=true"
                )
            return self.artifacts.put(artifact_id, relative, payload, append=append)
        if tool_name == "fmmg_finalize_artifact":
            artifact_id = arguments.get("artifact_id")
            if not isinstance(artifact_id, str):
                raise ToolError("artifact_id is required")
            return self.artifacts.finalize(artifact_id)
        if tool_name == "fmmg_read_artifact_file":
            artifact_id = arguments.get("artifact_id")
            relative = arguments.get("path")
            if not isinstance(artifact_id, str) or not isinstance(relative, str):
                raise ToolError("artifact_id and path are required")
            max_bytes = arguments.get("max_bytes", 1048576)
            if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 1 <= max_bytes <= MAX_INLINE_BYTES:
                raise ToolError(f"max_bytes must be an integer from 1 to {MAX_INLINE_BYTES}")
            resolved = self.artifacts.read(artifact_id, relative)
            payload = resolved.read_bytes()
            record = _payload_record(resolved, payload, max_bytes)
            record["artifact_id"] = artifact_id
            record["path"] = relative
            record["uri"] = f"artifact://{artifact_id}/{relative}"
            record["http_path"] = f"/api/v1/artifacts/{artifact_id}/files/{relative}"
            return record
        # ---- hand the delivered bytes to the client, in the reply -------------------
        # Server-side files cannot be written to a client's disk by the server. The only
        # thing the server can do is put the bytes into the reply as MCP embedded
        # resources, which is what fmmg_fetch_delivery does; the client platform then
        # decides to persist them.
        if tool_name == "fmmg_fetch_delivery":
            job_id = arguments.get("job_id")
            if not isinstance(job_id, str):
                raise ToolError("job_id is required")
            include = arguments.get("include")
            if include is not None and not isinstance(include, list):
                raise ToolError("include must be a list of file names")
            offset = arguments.get("offset", 0)
            if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                raise ToolError("offset must be a non-negative integer")
            max_bytes = arguments.get("max_bytes", 4194304)
            if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 1 <= max_bytes <= 16777216:
                raise ToolError("max_bytes must be an integer from 1 to 16777216")
            manifest = self._load_delivery(job_id)
            if manifest is None:
                raise ToolError(f"job {job_id} has no delivery manifest")
            wanted = {str(item).strip() for item in include if str(item).strip()} if include else None
            unmatched = set(wanted or ())
            resources: list[dict[str, Any]] = []
            delivered: list[dict[str, Any]] = []
            skipped: list[dict[str, Any]] = []
            for entry in manifest.get("files", []):
                name = str(entry.get("name") or "")
                uri = str(entry.get("uri") or "")
                relative_name = uri.removeprefix(f"job://{job_id}/")
                aliases = {name, relative_name, uri}
                if wanted is not None:
                    matches = aliases & wanted
                    if not matches:
                        continue
                    unmatched -= matches
                relative = str(entry.get("uri", ""))[len(f"job://{job_id}/"):]
                try:
                    resolved, payload = self.state.read_job_file(job_id, relative)
                except StateError as exc:
                    skipped.append({"name": name, "reason": str(exc)})
                    continue
                # Chunked delivery: any file size can be handed over inside MCP replies, so
                # the client never needs a second network path (HTTP) to receive the bytes.
                chunk = payload[offset : offset + max_bytes]
                if not chunk:
                    skipped.append({"name": name,
                                    "reason": f"offset {offset} is past the end of the file"})
                    continue
                next_offset = offset + len(chunk)
                complete = next_offset >= len(payload)
                mime_type = entry.get("media_type") or "application/octet-stream"
                suffix = resolved.suffix.lower()
                resource: dict[str, Any] = {"uri": entry.get("uri"), "mimeType": mime_type}
                # Only a whole, text-shaped payload travels as text; a partial chunk must be
                # base64 so that reassembly is byte-exact across the chunk boundary.
                if offset == 0 and complete and _is_text(mime_type, suffix):
                    resource["text"] = chunk.decode("utf-8")
                else:
                    resource["blob"] = base64.b64encode(chunk).decode("ascii")
                resources.append({"type": "resource", "resource": resource})
                delivered.append({
                    "name": name,
                    "bytes": len(chunk),
                    "total_bytes": len(payload),
                    "offset": offset,
                    "next_offset": None if complete else next_offset,
                    "complete": complete,
                    "sha256": entry.get("sha256"),
                    "uri": entry.get("uri"),
                    "encoding": "text" if "text" in resource else "base64",
                })
            for requested in sorted(unmatched):
                skipped.append({"name": requested, "reason": "not present in delivery manifest"})
            return {
                "schema": "spiral.fmmg.delivery-fetch.v1",
                "job_id": job_id,
                "summary": manifest.get("summary"),
                "manifest_uri": manifest.get("manifest_uri"),
                "delivered": delivered,
                "skipped": skipped,
                "note": "Each delivered chunk is attached to this reply as an MCP embedded "
                        "resource: persist it on the client side, because the server cannot write "
                        "your disk. Nothing but this MCP endpoint is required - when a file is "
                        "larger than max_bytes, call again with offset=next_offset and concatenate.",
                "_resources": resources,
            }

        record = self.registry.get_skill_by_tool(tool_name)
        action = arguments.get("action")
        if not isinstance(action, str) or action not in record.operations:
            raise ToolError(f"action must be one of: {', '.join(record.operations)}")
        # `plan` is a dry run of the operation it plans, so a caller that asks for a plan gets the
        # plan instead of being told to configure an Agent runtime it cannot configure.
        alias = plan_alias(record.name, action)
        if alias is not None and alias in record.operations:
            action = alias
            arguments = {**arguments, "action": alias, "dry_run": True}
        if action == "describe":
            return self._describe(record)
        if action == "status":
            job_id = arguments.get("job_id")
            if not isinstance(job_id, str):
                raise ToolError("job_id is required for status")
            return self._with_delivery(attach_progress(self.state, self.state.get_job(job_id)))

        contract = public_operation_contracts(record.name).get(action, {})
        if contract.get("adapter") == "agent-required":
            # Say what to use instead when the caller plainly wanted something available. These
            # are advertised in the action enum and always refused, so the message has to carry
            # the way forward rather than only the reason.
            alternative = ""
            if "plan" in record.operations and action in {"resume", "aggregate", "start"}:
                alternative = (f"; to see the execution plan use action=plan")
            raise ToolError(
                f"{record.name}:{action} requires a configured server-side Agent runtime"
                f"{alternative}"
            )

        dry_run = bool(arguments.get("dry_run", True))
        if not dry_run and not normalize_campaign(arguments.get("campaign")):
            raise ToolError(
                "campaign is required to execute: name the piece of work this run belongs to "
                '(for example campaign="SIK2-C1"). It is part of the job identity, so a request '
                "can only ever replay a job from the same campaign - without it the gateway's own "
                "idempotency will hand back a job from some earlier piece of work."
            )
        if not dry_run:
            if os.getenv("FMMG_ENABLE_EXECUTION") != "1":
                raise ToolError("execution is disabled; set FMMG_ENABLE_EXECUTION=1 on an authorized worker")
            if not self._execution_allowed(record.name, action):
                raise ToolError(f"execution is not allowed for {record.name}:{action}")
        # Budgets are off unless switched on (evaluation first: a limit that fires during a test
        # hides the bug being tested). When they are on, they are per caller and counted from the
        # job directories, which already are the record of what ran. A repeat of an identical
        # request maps onto an existing job and therefore costs nothing - charging for it would
        # punish exactly the retry that the idempotent job id exists to make free.
        replay = self.state.job_exists(self.state.job_id_for(
            skill=record.name, operation=action, arguments=arguments,
            source_commit=self.commit, registry_version=self.registry.version))
        quota_report: dict[str, Any] = {"enabled": False, "replay": replay}
        if _quota_enabled():
            caller_id = (caller or {}).get("id") or "(unknown)"
            limits = _quota_limits(caller or {})
            usage = self.state.caller_usage(caller_id)
            quota_report = {"enabled": True, "replay": replay, **limits, **usage}
            if not replay:
                if dry_run:
                    if usage["plans_in_window"] >= limits["max_plans_per_hour"]:
                        raise ToolError(
                            f"plan quota reached for this caller: {usage['plans_in_window']}/"
                            f"{limits['max_plans_per_hour']} plans in the last hour")
                else:
                    if usage["running"] >= limits["max_running"]:
                        raise ToolError(
                            f"concurrency quota reached for this caller: {usage['running']}/"
                            f"{limits['max_running']} jobs in flight")
                    if usage["jobs_in_window"] >= limits["max_jobs_per_hour"]:
                        raise ToolError(
                            f"hourly quota reached for this caller: {usage['jobs_in_window']}/"
                            f"{limits['max_jobs_per_hour']} jobs in the last hour")
        # Placement is decided before the job exists. A device with room is used now; a busy
        # deployment parks the job and the scheduler dispatches it when a slot frees, so a
        # request that arrives during a burst waits instead of failing. Either way the decision
        # rides beside the request identity, so replay stays intact.
        placement: dict[str, Any] | None = None
        queued_ahead: int | None = None
        gpu_operation = (record.name, action) in GPU_OPERATIONS
        if gpu_operation:
            gpu_parameters = arguments.get("parameters") or {}
            if not isinstance(gpu_parameters, dict):
                raise ToolError("parameters must be an object")
            try:
                validate_generation_gpu_parameters(gpu_parameters)
            except AdapterError as exc:
                raise ToolError(str(exc)) from exc
        with (self._gpu_admission_lock if gpu_operation else nullcontext()):
            # Plans and completed/running replays do not consume a new GPU slot.
            # Admission and file-backed creation must be one gateway-side transaction.
            job_id = self.state.job_id_for(
                skill=record.name, operation=action, arguments=arguments,
                source_commit=self.commit, registry_version=self.registry.version,
            )
            # Recheck inside the admission lock: another request may have created
            # this same job after the quota/replay snapshot above.
            existing = self.state.get_job(job_id) if self.state.job_exists(job_id) else None
            needs_gpu = gpu_operation and not dry_run and (
                existing is None or existing.get("status") == "FAILED")
            if needs_gpu:
                parameters = arguments.get("parameters")
                if parameters is None:
                    parameters = {}
                if not isinstance(parameters, dict):
                    raise ToolError("parameters must be an object")
                try:
                    device, status = place(parameters, self.state)
                except PlacementError as exc:
                    raise ToolError(str(exc)) from exc
                if status == "placed":
                    placement = {"gpu_devices": device}
                elif status == "queued":
                    queued_ahead = queue_depth(self.state)
            job, created = self.state.create_job(
                skill=record.name,
                operation=action,
                arguments=arguments,
                source_commit=self.commit,
                registry_version=self.registry.version,
                caller=caller or {},
                placement=placement,
            )
            if not created and job.get("status") == "FAILED" and needs_gpu:
                self.state.set_placement(
                    job["job_id"], placement or {},
                    base_parameters=dict(arguments.get("parameters") or {}),
                )
        dispatched = False
        worker_pid = None
        # `created` is false for a request that maps onto an existing job - but "same request"
        # is not "already handled": a FAILED job has not been handled, and returning its old
        # failure to a caller who just fixed the bug is a lie about work that never ran.
        retrying = (not created) and job.get("status") == "FAILED"
        # A dry run must stay re-runnable: if planning failed last time, the job record was
        # left without a plan, and repeating the identical request used to return that empty
        # record forever instead of planning again after the caller fixed their inputs.
        needs_plan = created or (
            job.get("status") in {"PLANNED", "FAILED"}
            and (not job.get("result") or job.get("reason_code") == "PLAN_FAILED")
        )
        if dry_run and needs_plan:
            try:
                # The same refusal the worker will make, from the same stored request, so a
                # plan cannot promise a run that execution then refuses.
                refuse_foreign_campaign(
                    self.state, job["job_id"], self.state.get_request(job["job_id"])
                )
                plan = build_plan(
                    self.registry.repository,
                    self.state.job_directory(job["job_id"]),
                    record.name,
                    action,
                    dict(arguments.get("parameters") or {}),
                    self.artifacts,
                    run_id=arguments.get("run_id"),
                )
            except AdapterError as exc:
                self.state.update_job(
                    job["job_id"],
                    status="FAILED",
                    reason_code="PLAN_FAILED",
                    result={"error": str(exc)},
                )
                raise
            job = self.state.update_job(
                job["job_id"], status="PLANNED", result={"plan": plan.public_record()}
            )
        elif not dry_run and retrying and queued_ahead is not None:
            # A failed replay may now have to wait for its device. Leave it in
            # QUEUED/unplaced state so the scheduler can pick it up, not FAILED.
            job = self.state.update_job(job["job_id"], status="QUEUED",
                                        reason_code=None, result=None, worker_pid=None)
        elif not dry_run and (created or retrying) and queued_ahead is None:
            if retrying:
                # Clear the stale failure before dispatching, so nobody reads FAILED while the
                # worker is already running again.
                job = self.state.update_job(job["job_id"], status="QUEUED",
                                            reason_code=None, result=None)
            worker_pid = self._dispatch(job["job_id"])
            dispatched = True
            job = self.state.get_job(job["job_id"])
        # The reply that starts a run also shows it: phase queued/starting and the watch that
        # says how to follow it, so the first progress line does not wait for the first poll.
        job = attach_progress(self.state, job)
        result = {
            "job": self._with_delivery(job),
            "created": created,
            "retried": retrying,
            "execution_dispatched": dispatched,
            "worker_pid": worker_pid,
            "quota": quota_report,
        }
        if queued_ahead is not None:
            result["queue"] = {
                "state": "WAITING_FOR_GPU",
                "ahead_of_you": queued_ahead,
                "note": (queued_reason(self.state) +
                         "; the gateway will dispatch it automatically - do not resubmit, "
                         "poll fmmg_get_job or fmmg_list_jobs"),
            }
        watch = progress_watch(job)
        if watch:
            # Handed over in the reply that started the run: a caller should not have to already
            # know that the status carries progress in order to see one.
            result["watch"] = watch
        return result

    def _getting_started(self, skill_filter: Any = None,
                         caller: dict[str, Any] | None = None,
                         include_callers: bool = False) -> dict[str, Any]:
        """Assemble the onboarding payload from the live registry.

        Generated rather than written: a hand-maintained guide described two Skills nine days
        after the gateway had ten, and a client that trusts it will call the wrong tool. Every
        field here already exists in the registry or the operation contracts.
        """
        if skill_filter is not None and not isinstance(skill_filter, str):
            raise ToolError("skill must be a string")
        inventory = []
        for record in self.registry.skills():
            if skill_filter and record.name != skill_filter:
                continue
            contracts = public_operation_contracts(record.name)
            operations = []
            for action in record.operations:
                contract = contracts.get(action) or {}
                operations.append({
                    "action": action,
                    "executable": action in {"describe", "status"}
                                  or self._execution_allowed(record.name, action),
                    "required": contract.get("required", []),
                    "required_any_of": contract.get("required_any_of", []),
                    "optional": contract.get("optional", []),
                    "artifact_uri_fields": contract.get("artifact_uri_fields", []),
                    "notes": contract.get("notes"),
                })
            inventory.append({
                "skill": record.name,
                "tool": record.primary_tool,
                "description": record.description,
                "skill_document": record.uri,
                "operations": operations,
            })
        if skill_filter and not inventory:
            available = ", ".join(item.name for item in self.registry.skills())
            raise ToolError(f"unknown Skill: {skill_filter}; available: {available}")
        target_tool = inventory[0]["tool"] if skill_filter else None
        recipes = [item for item in RECIPES
                   if not target_tool or any(step["tool"] == target_tool for step in item["steps"])]
        return {
            "schema": "spiral.fmmg.getting-started.v1",
            "server": {
                "name": self.registry.server_name,
                "source_commit": self.commit,
                "registry_version": self.registry.version,
                "skills": len(self.registry.skills()),
                "endpoint": "/mcp",
            },
            "how_to_call": {
                "transport": "MCP over HTTP: POST /mcp with JSON-RPC 2.0",
                "shape": {
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "<tool>", "arguments": {
                        "action": "<action>", "dry_run": False, "parameters": {}}},
                },
                "discovery": ["fmmg_get_started", "fmmg_list_skills", "fmmg_get_skill",
                              "<skill tool> with action=describe"],
            },
            "conventions": (list(CONVENTIONS) + [CAMPAIGN_CONVENTION, PROGRESS_CONVENTION]
                            + ([QUOTA_CONVENTION] if _quota_enabled() else [])),
            "quota": self._quota_status(caller),
            "environment": self._environment(),
            "recipes": recipes,
            "skills": inventory,
            "tools": {
                "job": ["fmmg_get_job", "fmmg_list_jobs", "fmmg_list_job_files",
                        "fmmg_read_job_file"],
                "artifact": ["fmmg_create_artifact", "fmmg_put_artifact_file",
                             "fmmg_finalize_artifact", "fmmg_read_artifact_file"],
                "delivery": ["fmmg_fetch_delivery"],
            },
            **({"callers": self.state.caller_summary()} if include_callers else {}),
        }

    def _quota_status(self, caller: dict[str, Any] | None) -> dict[str, Any]:
        """What this caller may still do. Nothing is scanned while the switch is off."""
        if not _quota_enabled():
            return {
                "enabled": False,
                "note": "No budget is applied on this deployment; quotas are off by default "
                        "(an operator turns them on with FMMG_QUOTA_ENABLED=1).",
            }
        return {
            "enabled": True,
            "note": "Budgets are per caller, keyed on the connection the request arrives from. "
                    "They only stop a runaway loop; repeating an identical request is free and "
                    "planning is counted separately from running.",
            "limits": _quota_limits(caller or {}),
            "this_caller": self.state.caller_usage((caller or {}).get("id") or "(unknown)"),
        }

    def _environment(self) -> dict[str, Any]:
        if self._environment_cache is None:
            self._environment_cache = self._build_environment()
        # Everything else in this block is a probe of the machine and is cached; the policy is
        # read live, because _execution_allowed reads it live. A cached policy would let the
        # answer to "what may run here" disagree with what actually runs - the same quiet
        # mismatch this file exists to remove, one layer up.
        entries, source = self._allowlist_source()
        policy = dict(self._environment_cache.get("policy") or {})
        policy["execution_allowlist"] = sorted(entries)
        policy["execution_allowlist_source"] = source
        return {**self._environment_cache, "policy": policy}

    def _build_environment(self) -> dict[str, Any]:
        """The live work environment, in one versioned object, probed from the machine.

        The server is the only authority for this. It is measured, not read from a config file:
        the config has already drifted (a stale source commit, an older worker RDKit than FlowR
        declares). A client must consume this and never hard-code versions or paths; any failure
        report should carry this block so the operator sees exactly what ran.
        """
        worker_python = os.getenv("FMMG_WORKER_PYTHON", sys.executable)
        checkpoint = os.getenv("FMMG_DEFAULT_CHECKPOINT", "").strip()
        checkpoint_info: dict[str, Any] = {"path": checkpoint or None}
        if checkpoint and Path(checkpoint).is_file():
            path = Path(checkpoint)
            checkpoint_info.update(
                bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        roots = [item for item in (os.getenv("FMMG_LOCAL_PATH_ROOTS", "") or "").split(":") if item.strip()]
        structure_roots = [item for item in (os.getenv("FMMG_STRUCTURE_ROOTS", "") or "").split(":") if item.strip()]
        return {
            "schema": "spiral.fmmg.environment.v1",
            "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "identity": {
                "server_name": self.registry.server_name,
                "host_id": socket.gethostname(),
                "registry_version": self.registry.version,
                "source_commit": self.commit,
            },
            "runtime": {
                "gateway_python": {"executable": sys.executable, "version": sys.version.split()[0]},
                "worker": _worker_runtime_probe(worker_python),
            },
            "resources": {
                "checkpoint": checkpoint_info,
                "state_root": str(self.state.root),
                "structure_roots": structure_roots,
                "local_path_roots": roots,
                "public_base_url": os.getenv("FMMG_PUBLIC_BASE_URL", "").strip(),
                "schrodinger_root": os.getenv("FMMG_SCHRODINGER_ROOT", "").strip(),
            },
            "policy": {
                "execution_enabled": os.getenv("FMMG_ENABLE_EXECUTION") == "1",
                # Filled in by _environment() on every call, never served from the cache:
                # enforcement reads the policy live, so a cached copy here would let the
                # reported list disagree with the one in force.
                "execution_allowlist": None,
                "execution_allowlist_source": None,
                "quota_enabled": _quota_enabled(),
            },
        }

    # ---- execution policy ---------------------------------------------------------
    # Which operations may run is policy, and policy belongs in the repository: widening
    # or narrowing it is then a commit that says who, when and why. It used to live only
    # in /etc/spiral-fmmg/gateway.run.env, where a change left nothing behind but another
    # gateway.run.env.bak-<timestamp> file beside it.
    DEFAULT_ALLOWLIST_RELATIVE = "deploy/execution-allowlist.txt"

    def _allowlist_source(self) -> tuple[set[str], str]:
        """The `skill:action` entries that may execute, and where they were read from.

        Precedence: an explicitly named file, then the environment variable, then the
        repository default. The source travels with the environment block so "which list
        is actually in force" is answerable without reading the deployment.
        """
        explicit = (os.getenv("FMMG_EXECUTION_ALLOWLIST_FILE") or "").strip()
        if explicit:
            path = Path(explicit)
            if not path.is_file():
                raise RuntimeError(f"FMMG_EXECUTION_ALLOWLIST_FILE does not exist: {path}")
            return _parse_allowlist_text(path.read_text(encoding="utf-8")), str(path)

        from_environment = os.getenv("FMMG_EXECUTION_ALLOWLIST")
        if from_environment is not None and from_environment.strip():
            entries = {item.strip() for item in from_environment.split(",") if item.strip()}
            return entries, "FMMG_EXECUTION_ALLOWLIST"

        path = self.registry.repository / self.DEFAULT_ALLOWLIST_RELATIVE
        if path.is_file():
            return _parse_allowlist_text(path.read_text(encoding="utf-8")), str(path)
        return set(), "none: no allowlist is configured, so nothing may execute"

    def _execution_allowed(self, skill: str, action: str) -> bool:
        entries, _ = self._allowlist_source()
        return f"{skill}:{action}" in entries or f"*:{action}" in entries

    # ---- client delivery ----------------------------------------------------------
    # A Skill owns what its caller receives; the gateway only transports it. A finished
    # job therefore carries the Skill's own delivery manifest (with the small payloads
    # already inlined) so a client never has to discover or open server files to learn
    # the headline result.

    def _load_delivery(self, job_id: str) -> dict[str, Any] | None:
        try:
            files = self.state.list_job_files(job_id, limit=5000, hashes=False)
        except StateError:
            return None
        candidates = sorted(
            (item["path"] for item in files if item["path"].endswith("delivery.json")),
            key=lambda item: (item.count("/"), len(item)),
        )
        if not candidates:
            return None
        relative = candidates[0]
        try:
            _, payload = self.state.read_job_file(job_id, relative)
            manifest = json.loads(payload.decode("utf-8"))
        except (StateError, ValueError, UnicodeDecodeError):
            return None
        if not isinstance(manifest, dict) or manifest.get("schema") != "spiral.fmmg.delivery.v1":
            return None
        manifest["manifest_uri"] = f"job://{job_id}/{relative}"
        return manifest

    def _with_gpu_placement(self, job: dict[str, Any]) -> dict[str, Any]:
        if (job.get("skill"), job.get("operation")) not in GPU_OPERATIONS:
            return job
        job_id = job.get("job_id")
        if not isinstance(job_id, str):
            return job
        placement = self.state.get_placement(job_id)
        devices = placement.get("gpu_devices")
        if not isinstance(devices, str):
            return job
        return {**job, "gpu_placement": {
            "gpu_devices": devices,
            "evidence": "gateway admission record; not a GPU-utilization measurement",
        }}

    def _with_delivery(self, job: dict[str, Any]) -> dict[str, Any]:
        job = self._with_gpu_placement(job)
        if job.get("status") not in TERMINAL_STATUSES:
            return job
        job_id = job.get("job_id")
        if not isinstance(job_id, str):
            return job
        delivery = self._load_delivery(job_id)
        return {**job, "delivery": _summarise_delivery(delivery)} if delivery is not None else job

    def _dispatch(self, job_id: str) -> int:
        job_directory = self.state.job_directory(job_id)
        stdout = (job_directory / "worker-bootstrap.stdout.log").open("ab")
        stderr = (job_directory / "worker-bootstrap.stderr.log").open("ab")
        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "services.skill_gateway.worker",
                    "--repository",
                    str(self.registry.repository),
                    "--state-root",
                    str(self.state.root),
                    "--job-id",
                    job_id,
                ],
                cwd=self.registry.repository,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                close_fds=True,
                start_new_session=os.name != "nt",
            )
            # Reap the worker as soon as it exits. Nothing else calls wait() on it, so
            # without this every finished worker lingers as a zombie until the gateway
            # itself restarts.
            threading.Thread(
                target=process.wait, name=f"reap-{process.pid}", daemon=True
            ).start()
        finally:
            stdout.close()
            stderr.close()
        return process.pid


# A long run's progress belongs to the job record, not to a second call. The generation worker
# writes work/generation/progress.json once per sampling batch; every path that reads a job back
# - fmmg_get_job, this tool's action=status, fmmg_list_jobs, the HTTP status snapshot - attaches
# it, so a caller that shows a progress bar does not have to know which one the worker used.
PROGRESS_SCHEMA = "spiral.fmmg.generation-progress.v1"
PROGRESS_POLL_SECONDS = int(os.getenv("FMMG_PROGRESS_POLL_SECONDS", "15"))


def attach_progress(state: FileStateStore, job: dict[str, Any]) -> dict[str, Any]:
    """Put a running job's own progress on its record.

    Read from the job's work directory rather than kept in memory, so a restarted gateway can
    still report a run it did not start. Nothing is invented: when no record exists the phase
    says only what is known, because a run in its first batch and a run that predates progress
    reporting look exactly alike from here.
    """
    if not isinstance(job, dict) or "progress" in job:
        return job
    if job.get("status") in TERMINAL_STATUSES:
        return job
    job_id = job.get("job_id")
    record = state.read_job_progress(job_id) if isinstance(job_id, str) else None
    if record is not None:
        job["progress"] = record
        return job
    if job.get("skill") != "spiral-flowr-generate" or job.get("status") not in {"QUEUED", "RUNNING"}:
        return job
    if job.get("status") == "RUNNING":
        transcript = tqdm_progress(state, job_id)
        if transcript is not None:
            job["progress"] = transcript
            return job
    job["progress"] = {
        "schema": PROGRESS_SCHEMA,
        "phase": "queued" if job.get("status") == "QUEUED" else "starting",
        "percent": 0.0,
        "note": ("no sampling batch has been recorded yet: the worker is still importing, "
                 "loading the checkpoint or inside its first batch, and a run that started "
                 "before progress reporting existed looks the same from here. The step's own "
                 "stderr log (work/logs/step-01-generate-flowr.stderr.log) carries the tqdm bar "
                 "meanwhile."),
    }
    return job


# The step prints tqdm to stderr, so a run that started before the worker wrote progress.json
# still has numbers - but only in a carriage-return transcript. Reading it here, once, is what
# keeps an in-flight run from showing phase=starting for an hour; a caller is still told not to
# parse the log itself, because two readers of one transcript is how they disagree.
TQDM_SEGMENT = re.compile(
    r"(?P<label>[^\r\n:]{0,40}?):?\s*(?P<percent>\d{1,3})%\|"
    r"[^\r\n]*?\|\s*(?P<batch>\d+)/(?P<total>\d+)\s*\[(?P<timing>[^\]]*)\]"
)
GENERATE_STDERR = ("logs", "step-01-generate-flowr.stderr.log")


def _seconds(token: str) -> float | None:
    """tqdm's hh:mm:ss or mm:ss, as seconds."""
    parts = token.strip().split(":")
    if not 1 <= len(parts) <= 3:
        return None
    try:
        values = [float(part) for part in parts]
    except ValueError:
        return None
    total = 0.0
    for value in values:
        total = total * 60 + value
    return round(total, 1)


def tqdm_progress(state: FileStateStore, job_id: str) -> dict[str, Any] | None:
    """The step's own sampling bar, read out of its stderr transcript.

    Only the tail is read: tqdm rewrites one line with carriage returns, so the last segment is
    the live one and everything before it is history. Numbers the bar cannot carry - how many
    molecules one batch is - come from the request that started the job.
    """
    try:
        path = state.job_work_root(job_id).joinpath(*GENERATE_STDERR)
        if not path.is_file():
            return None
        tail = path.read_bytes()[-16384:].decode("utf-8", errors="replace")
    except (OSError, StateError):
        return None
    latest = None
    for segment in tail.split("\r"):
        match = TQDM_SEGMENT.search(segment.strip())
        if match:
            latest = (segment.strip(), match)
    if latest is None:
        return None
    segment, match = latest
    batch = int(match.group("batch"))
    total = int(match.group("total"))
    timing = [item.strip() for item in match.group("timing").split(",")]
    payload: dict[str, Any] = {
        "schema": PROGRESS_SCHEMA,
        "phase": "sampling",
        "source": "step-stderr-tqdm",
        "bar": segment,
        "percent": float(match.group("percent")),
        "batch": batch,
        "batches_total": total,
        "elapsed_s": _seconds(timing[0].split("<")[0]) if timing else None,
        "eta_s": _seconds(timing[0].split("<")[1]) if len(timing) > 1 and "<" in timing[0] else None,
        "note": ("the step's own sampling bar, taken from its stderr transcript because this run "
                 "has no structured progress record (it started before the worker wrote one). "
                 "Read `percent`, `batch`/`batches_total` and the molecule counts; the bar text "
                 "itself is quoted for a human."),
    }
    if len(timing) > 1:
        try:
            payload["seconds_per_batch"] = float(timing[1].split("s/")[0])
        except ValueError:
            pass
    try:
        parameters = state.get_request(job_id).get("parameters") or {}
    except (StateError, ValueError):
        parameters = {}
    batch_cost = parameters.get("batch_cost")
    if isinstance(batch_cost, int) and not isinstance(batch_cost, bool) and batch_cost > 0:
        payload["batch_cost"] = batch_cost
        payload["sampled_molecules"] = batch * batch_cost
    requested = parameters.get("sample_count")
    if isinstance(requested, int) and not isinstance(requested, bool) and requested > 0:
        payload["requested_molecules"] = requested
    return payload


def progress_watch(job: dict[str, Any]) -> dict[str, Any] | None:
    """How to follow a run that is still going, said out loud instead of left to be guessed.

    A caller that has just started a six-minute run is handed the way to watch it in the reply
    that started it: the call to repeat, how often, and which numbers to render. Without this
    the bar only appears for a caller who already knew that fmmg_get_job carries progress.
    """
    job_id = job.get("job_id")
    if not isinstance(job_id, str) or job.get("status") in TERMINAL_STATUSES:
        return None
    if job.get("skill") != "spiral-flowr-generate":
        return None
    return {
        "job_id": job_id,
        "tool": "fmmg_get_job",
        "arguments": {"job_id": job_id},
        "poll_seconds": PROGRESS_POLL_SECONDS,
        "until": sorted(TERMINAL_STATUSES),
        "read": ("the `progress` block of each status reply; when its `source` is step-stderr-tqdm the run predates structured progress and the bar is the step's own"),
        "render": ("one line per poll: percent, batch/batches_total, sampled_molecules/"
                   "requested_molecules and eta_s. Batches are not molecules (one batch is "
                   "batch_cost molecules), and percent=100 is the end of sampling, not the end "
                   "of the job - the delivery and the gallery follow it."),
        "do_not": ("do not parse work/logs/*.stdout.log (block-buffered when redirected) or "
                   "work/logs/*.stderr.log (a tqdm bar written with carriage returns)"),
    }


# How much delivery payload a status read may carry. A delivery record is a description of
# bytes; the bytes are what fmmg_fetch_delivery is for. Measured 2026-10-08: a K=256 generation
# delivery is 377,585 B, and returning it whole made fmmg_get_job a 886,000-character reply that
# clients truncated - while the same job's HTTP status snapshot is 1,360 B.
# A status reply may carry a little payload - a small delivery is convenient to read in place -
# but not the molecules themselves. Measured 2026-10-08: the K=256 delivery inlines ~150 KB, and
# carrying it made the status 182 KB; 64 KB keeps a small job's delivery readable in place
# (the round-1 job's is 26 KB) and pushes anything larger to fmmg_fetch_delivery.
STATUS_INLINE_MAX = int(os.getenv("FMMG_STATUS_INLINE_MAX_BYTES", str(64 << 10)))
STATUS_FILES_MAX = int(os.getenv("FMMG_STATUS_FILES_MAX", "20"))


def _summarise_delivery(delivery: dict[str, Any] | None) -> dict[str, Any] | None:
    """Drop the inline bytes from a delivery when there are too many of them to be a status.

    Everything that identifies the delivery stays: schema, summary, counts, files, hashes,
    download index and the presentation URL. What goes is the base64/text payload, which the
    caller can ask for by name with fmmg_fetch_delivery.
    """
    if not isinstance(delivery, dict):
        return delivery
    out = dict(delivery)
    # The file list is the larger half: a K=256 generation lists 468 files at roughly 800 bytes
    # each, so the manifest alone is ~374 KB of a status reply. Keep enough to identify the
    # delivery, say how many there are, and point at fmmg_list_job_files for the rest.
    files = out.get("files")
    if isinstance(files, list) and len(files) > STATUS_FILES_MAX:
        out["files"] = files[:STATUS_FILES_MAX]
        out["files_withheld"] = {
            "total": len(files),
            "shown": STATUS_FILES_MAX,
            "how_to_get": "fmmg_list_job_files with this job_id lists every produced file",
        }
    delivery = out
    inline = delivery.get("inline") or []
    total = sum(int(item.get("bytes") or 0) for item in inline if isinstance(item, dict))
    if total <= STATUS_INLINE_MAX:
        return delivery
    trimmed = {k: v for k, v in delivery.items() if k != "inline"}
    trimmed["inline"] = [
        {k: v for k, v in item.items() if k not in {"text", "blob"}} if isinstance(item, dict)
        else item
        for item in inline
    ]
    trimmed["inline_withheld"] = {
        "reason": (f"this delivery inlines {total} bytes, over the {STATUS_INLINE_MAX}-byte budget "
                   f"for a status reply"),
        "how_to_get": "fmmg_fetch_delivery with this job_id, or GET the file's http_path",
        "names": [item.get("name") for item in inline if isinstance(item, dict)][:50],
    }
    return trimmed


def tool_result(value: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    """Wrap a tool value as MCP content.

    A tool may attach `_resources`: a list of MCP embedded-resource content blocks
    ({"type": "resource", "resource": {"uri", "mimeType", "text"|"blob"}}). Those carry the
    actual bytes of a delivered file to the client, instead of only naming a URI the client
    then has to fetch. Whether the bytes land on disk is the client platform's decision, but
    without this the payload never reaches the client at all.
    """
    payload = dict(value)
    resources = payload.pop("_resources", []) or []
    content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]
    content.extend(item for item in resources if isinstance(item, dict))
    return {
        "content": content,
        "structuredContent": payload,
        "isError": is_error,
    }


TOOL_EXCEPTIONS = (ToolError, RegistryError, StateError, AdapterError, ArtifactError)
