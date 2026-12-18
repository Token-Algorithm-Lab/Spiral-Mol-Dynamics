"""Dispatch GPU jobs that were parked because every device was busy.

Measured 2026-10-08 on one RTX 3090 (K=8, batch_cost=8): four generate jobs of 4,319 MiB fill
17,265 MiB; the fifth leaves about 2.5 GiB free and the sixth dies with CUDA out of memory. A
cap is therefore necessary - but refusing a request that arrives during a burst pushes the
problem onto the caller: every client retries, and the retries are what keep the device full.
A queue turns that into a wait the gateway owns.

Only jobs with no recorded placement are picked up, so a job that is already running cannot be
dispatched twice, and a job whose caller pinned a device keeps that device. Oldest first, so a
burst cannot starve the request that arrived while it was running.
"""
from __future__ import annotations

import os
import threading

from .execution import GPU_OPERATIONS
from .gpu import PlacementError, configured_devices, place
from .reconcile import reconcile_orphaned_jobs


class GpuScheduler:
    def __init__(self, state, runtime, interval: float | None = None):
        self.state = state
        self.runtime = runtime
        if interval is None:
            try:
                interval = float(os.getenv("FMMG_SCHEDULER_INTERVAL", "5"))
            except ValueError:
                interval = 5.0
        self.interval = max(interval, 1.0)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> bool:
        """Start the loop. Returns False when this deployment schedules nothing."""
        if not configured_devices():
            return False
        if os.getenv("FMMG_ENABLE_EXECUTION") != "1":
            return False
        if self._thread is not None:
            return True
        self._thread = threading.Thread(target=self._loop, name="fmmg-gpu-scheduler", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.tick()
            except Exception:
                # A scheduler that dies on one malformed record stops the whole queue, so it
                # keeps going and the next tick tries again.
                continue

    def tick(self) -> list[str]:
        """One pass: reclaim orphans, then dispatch as many waiting jobs as fit."""
        # Submitters use the same lock while placing and creating a job. Without it,
        # a concurrent request can see the last slot before this tick records it.
        with self.runtime._gpu_admission_lock:
            return self._tick_locked()

    def _tick_locked(self) -> list[str]:
        try:
            reconcile_orphaned_jobs(self.state)
        except Exception:
            pass
        dispatched: list[str] = []
        for job_id in self.state.queued_unplaced():
            try:
                request = self.state.get_request(job_id)
                # Only GPU steps are rationed against a device. CPU work (chemistry,
                # qualification, galleries, PBPK, patent ingest/SAR) must be left alone: it is
                # dispatched immediately by runtime.call, and touching it here would both inject a
                # spurious gpu_devices parameter the CPU adapters do not accept and spawn a second
                # worker for a job that is already running.
                if (request.get("skill"), request.get("operation")) not in GPU_OPERATIONS:
                    continue
                parameters = request.get("parameters") or {}
                device, status = place(parameters, self.state)
            except PlacementError:
                continue
            except Exception:
                continue
            if status != "placed":
                # Oldest first and the same rule for everyone: if the head of the queue does not
                # fit, a younger job must not jump it.
                break
            try:
                self.state.set_placement(job_id, {"gpu_devices": device})
                self.runtime._dispatch(job_id)
            except Exception:
                continue
            dispatched.append(job_id)
        return dispatched
