from __future__ import annotations

import asyncio
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import get_hardware_info


@dataclass
class JobRecord:
    id: str
    kind: str  # "enhance" | "arena" | "batch" | "download"
    status: str = "queued"  # "queued" | "running" | "done" | "error" | "cancelled"
    progress: float = 0.0
    message: str = "Queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress": round(self.progress, 4),
            "message": self.message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "result": self.result,
            "meta": self.meta,
        }


class JobManager:
    """In-memory job runner with WebSocket broadcasting and GPU-safe single-worker queue."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fovara-gpu")
        self._dl_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fovara-dl")
        self._ws_clients: set[asyncio.Queue[dict[str, Any]]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def register_ws(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        self._ws_clients.add(q)
        return q

    def unregister_ws(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._ws_clients.discard(q)

    def broadcast(self, event: dict[str, Any]) -> None:
        if not self._loop or not self._ws_clients:
            return

        def _push() -> None:
            for q in list(self._ws_clients):
                try:
                    if q.full():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    q.put_nowait(event)
                except Exception:
                    pass

        try:
            self._loop.call_soon_threadsafe(_push)
        except RuntimeError:
            pass

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]
            return [j.to_dict() for j in items]

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            job.cancel_event.set()
            if job.status == "queued":
                job.status = "cancelled"
                job.message = "Cancelled"
                job.finished_at = time.time()
            self.broadcast({"type": "job_update", "job": job.to_dict()})
            return True

    def submit(
        self,
        kind: str,
        fn: Callable[[JobRecord, Callable[[float, str], None]], dict[str, Any]],
        *,
        meta: dict[str, Any] | None = None,
        lane: str = "gpu",
    ) -> JobRecord:
        jid = uuid.uuid4().hex[:12]
        job = JobRecord(id=jid, kind=kind, meta=meta or {})
        with self._lock:
            self._jobs[jid] = job
            # Keep memory bounded
            if len(self._jobs) > 200:
                oldest = sorted(self._jobs.values(), key=lambda j: j.created_at)
                for old in oldest[: len(self._jobs) - 200]:
                    if old.status in ("done", "error", "cancelled"):
                        self._jobs.pop(old.id, None)

        self.broadcast({"type": "job_update", "job": job.to_dict()})

        def _worker() -> None:
            if job.cancel_event.is_set():
                job.status = "cancelled"
                job.message = "Cancelled"
                job.finished_at = time.time()
                self.broadcast({"type": "job_update", "job": job.to_dict()})
                return

            job.status = "running"
            job.started_at = time.time()
            job.message = "Starting..."
            self.broadcast({"type": "job_update", "job": job.to_dict()})

            last_emit = [0.0]

            def _progress(frac: float, msg: str) -> None:
                job.progress = max(0.0, min(1.0, float(frac)))
                job.message = msg
                now = time.monotonic()
                if now - last_emit[0] >= 0.08 or frac >= 1.0 or frac <= 0.05:
                    last_emit[0] = now
                    hw = get_hardware_info()
                    self.broadcast(
                        {
                            "type": "job_update",
                            "job": job.to_dict(),
                            "vram_used_mb": hw.vram_used_mb,
                            "vram_total_mb": hw.vram_total_mb,
                        }
                    )

            try:
                res = fn(job, _progress)
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    job.message = "Cancelled"
                else:
                    job.status = "done"
                    job.progress = 1.0
                    job.result = res or {}
                    if not job.message or job.message == "Starting...":
                        job.message = "Completed"
            except InterruptedError:
                job.status = "cancelled"
                job.message = "Cancelled"
            except Exception as exc:
                job.status = "error"
                job.error = str(exc)
                job.message = f"Error: {exc}"
            finally:
                job.finished_at = time.time()
                hw = get_hardware_info()
                self.broadcast(
                    {
                        "type": "job_update",
                        "job": job.to_dict(),
                        "vram_used_mb": hw.vram_used_mb,
                        "vram_total_mb": hw.vram_total_mb,
                    }
                )

        executor = self._dl_executor if lane == "download" else self._gpu_executor
        executor.submit(_worker)
        return job

    def shutdown(self) -> None:
        self._gpu_executor.shutdown(wait=False)
        self._dl_executor.shutdown(wait=False)
