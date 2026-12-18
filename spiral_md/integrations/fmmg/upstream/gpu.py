"""Per-device admission for GPU steps.

Measured 2026-10-08 on one RTX 3090, K=8, batch_cost=8, PYTORCH_CUDA_ALLOC_CONF=
expandable_segments:True, target 3RLJ (a large pocket):

    one generate job      4,319 MiB resident
    five concurrent      21,055 MiB   all five completed
    six concurrent       25,300 MiB   the sixth died with CUDA out of memory

A global "jobs in flight" cap cannot express that. Nothing used to set CUDA_VISIBLE_DEVICES
unless the caller passed gpu_devices, so every defaulted job landed on device 0 - eight of them
ask for twice the card. Placement is decided here instead, from the jobs actually in flight,
and a caller who pins a device is refused with the counts rather than allowed to push the card
over.

Scheduling is opt-in: with FMMG_GPU_DEVICES unset this module returns None and the gateway
behaves exactly as before, so an operator has to name the devices the gateway owns.
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Any

from .execution import GPU_OPERATIONS

DEVICES_ENV = "FMMG_GPU_DEVICES"
CAP_ENV = "FMMG_MAX_JOBS_PER_GPU"
# The measured ceiling is 5 per card; 4 is the default because a larger pocket or a job that
# also does interaction recovery needs more room than the 4,319 MiB sample, and the fifth job
# left only ~2.5 GiB free.
CAP_DEFAULT = 4
IN_FLIGHT = {"QUEUED", "RUNNING"}
SCAN_LIMIT = 2000


class PlacementError(ValueError):
    """No room on the requested device(s)."""


def configured_devices() -> list[str]:
    raw = os.getenv(DEVICES_ENV, "")
    return [part.strip() for part in raw.split(",") if part.strip().isdigit()]


def max_jobs_per_gpu() -> int:
    try:
        value = int(os.getenv(CAP_ENV, str(CAP_DEFAULT)))
    except ValueError:
        return CAP_DEFAULT
    return value if value >= 1 else CAP_DEFAULT


def _requested_devices(parameters: dict[str, Any]) -> list[str]:
    raw = parameters.get("gpu_devices")
    if raw is None:
        return []
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def _positive_int(value: Any, fallback: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if parsed > 0 else fallback


def _batch_cost(parameters: dict[str, Any]) -> int:
    default = 32 if parameters.get("performance_mode") == "latency" else 8
    return _positive_int(parameters.get("batch_cost"), default)


def _exclusive(parameters: dict[str, Any]) -> bool:
    # A larger batch buys single-job latency by using more of the card. Do not admit
    # other jobs alongside it based on the small-batch concurrency measurement.
    return parameters.get("performance_mode") == "latency" or _batch_cost(parameters) > 8


def _required_free_mib(parameters: dict[str, Any]) -> int:
    """Conservative admission bound from the measured large-pocket 3090 curve.

    This is a *guard*, not a claim about the job's actual peak. The effective first batch
    cannot exceed K. Add 2 GiB of headroom to the historical 1,650 + 314 MiB/sample curve;
    small batches require at least 6 GiB free. A pocket-specific smoke remains necessary.
    """
    effective = min(_batch_cost(parameters),
                    _positive_int(parameters.get("sample_count"), 1))
    return max(6144, 1650 + 314 * effective + 2048)


def device_memory_mib() -> dict[str, tuple[int, int]]:
    """Physical free/total memory by GPU index; fail closed when it cannot be read."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PlacementError(f"cannot verify GPU free memory: {exc}") from exc
    if result.returncode != 0:
        raise PlacementError("cannot verify GPU free memory with nvidia-smi")
    memory: dict[str, tuple[int, int]] = {}
    try:
        for line in result.stdout.splitlines():
            index, free, total = [item.strip() for item in line.split(",")]
            memory[index] = (int(free), int(total))
    except (ValueError, TypeError) as exc:
        raise PlacementError("cannot parse nvidia-smi GPU memory result") from exc
    if not memory:
        raise PlacementError("nvidia-smi returned no GPUs")
    return memory


def _active_load(state) -> tuple[dict[str, int], dict[str, bool]]:
    """Count only booked jobs, never a pinned request that is still waiting.

    The directories already are the record of what is running, and a counter kept in memory
    would need its own consistency story across restarts - the same reason the caller quota is
    counted this way.
    """
    counts = {device: 0 for device in configured_devices()}
    exclusive = {device: False for device in counts}
    if not counts:
        return counts, exclusive
    for job_dir in state._recent_job_dirs(SCAN_LIMIT):
        try:
            status = json.loads((job_dir / "STATUS.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if status.get("status") not in IN_FLIGHT:
            continue
        try:
            request = state.get_request(job_dir.name)
        except Exception:
            continue
        if (request.get("skill"), request.get("operation")) not in GPU_OPERATIONS:
            continue
        parameters = request.get("parameters") or {}
        placement = request.get("placement") or {}
        if placement:
            devices = _requested_devices(placement)
        elif status.get("status") == "RUNNING" or status.get("worker_pid"):
            # Legacy jobs predating recorded placement may still occupy a pinned card.
            devices = _requested_devices(parameters)
        else:
            continue
        for device in devices:
            if device in counts:
                counts[device] += 1
                exclusive[device] = exclusive[device] or _exclusive(parameters)
    return counts, exclusive


def occupancy(state) -> dict[str, int]:
    """Booked GPU jobs per owned device, excluding unplaced queued requests."""
    return _active_load(state)[0]


def place(parameters: dict[str, Any], state) -> tuple[str | None, str]:
    """Where this job should run now, as (device, status).

    status is one of:
      "disabled" - the gateway owns no devices; behave exactly as before.
      "placed"   - run it on `device`.
      "queued"   - every eligible device is at its cap; park the job and let the scheduler
                   dispatch it when a slot frees. A request that arrives during a burst is
                   accepted rather than refused, which is the whole point of a queue: the
                   caller does not have to retry, and a retry loop from N clients cannot form.

    A device the gateway does not own is still a hard error: that is a bad request, not a
    busy one, and queueing it would only hide the mistake until it ran.
    """
    devices = configured_devices()
    if not devices:
        if parameters.get("performance_mode") == "latency":
            raise PlacementError(
                "performance_mode=latency requires FMMG_GPU_DEVICES so exclusive "
                "device admission can be enforced")
        return None, "disabled"
    cap = max_jobs_per_gpu()
    counts, exclusive_running = _active_load(state)
    memory = device_memory_mib()
    needed = _required_free_mib(parameters)
    wants_exclusive = _exclusive(parameters)
    wanted = _requested_devices(parameters)
    if wanted:
        for device in wanted:
            if device not in devices:
                raise PlacementError(
                    f"gpu_devices asks for device {device}, which this gateway does not own; "
                    f"it owns {', '.join(devices)} ({DEVICES_ENV})")
        if wants_exclusive and len(wanted) > 1:
            raise PlacementError("a latency or batch_cost>8 job must select one GPU")
    candidates = wanted or devices
    for device in candidates:
        if device not in memory:
            raise PlacementError(f"configured GPU {device} is absent from nvidia-smi")
    if all(needed > memory[device][1] for device in candidates):
        raise PlacementError(
            f"batch_cost needs at least {needed} MiB by the conservative admission bound; "
            "reduce batch_cost or run a smaller smoke on an eligible device")

    def eligible(device: str) -> bool:
        free, _ = memory[device]
        return (counts[device] < cap and not exclusive_running[device]
                and (not wants_exclusive or counts[device] == 0)
                and free >= needed)

    if wanted:
        if not all(eligible(device) for device in wanted):
            return None, "queued"
        return ",".join(wanted), "placed"
    available = [device for device in devices if eligible(device)]
    if not available:
        return None, "queued"
    chosen = min(available, key=lambda device: (counts[device], int(device)))
    return chosen, "placed"


def queued_reason(state) -> str:
    devices = configured_devices()
    counts = occupancy(state)
    try:
        memory = device_memory_mib()
        free = ", ".join(f"{d}={memory[d][0]} MiB free" for d in devices if d in memory)
    except PlacementError:
        free = "free memory unavailable"
    return ("queued: no owned GPU currently has admission capacity "
            f"(cap {max_jobs_per_gpu()} jobs/GPU; "
            f"{', '.join(f'{d}={counts.get(d, 0)}' for d in devices)}; {free})")


def queue_depth(state) -> int:
    """Jobs already parked ahead of a new one. Fairness is oldest-first, so this is the wait."""
    depth = 0
    for job_dir in state._recent_job_dirs(SCAN_LIMIT):
        try:
            status = json.loads((job_dir / "STATUS.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if status.get("status") != "QUEUED" or status.get("worker_pid"):
            continue
        try:
            if state.get_placement(job_dir.name):
                continue
        except Exception:
            pass
        depth += 1
    # The request being placed is not in the store yet, so this is already "ahead of you".
    return depth
