"""Background garment capture queue — never block the live camera lane."""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

logger = logging.getLogger("VestirAI.LiveScanCaptureQueue")


@dataclass(frozen=True)
class CaptureJob:
    job_id: str
    track_id: int
    capture_id: str


CaptureHandler = Callable[[CaptureJob], None]


class LiveScanCaptureQueue:
    def __init__(self) -> None:
        self._queues: dict[str, queue.Queue[Optional[CaptureJob]]] = {}
        self._threads: dict[str, threading.Thread] = {}

    def start_worker(self, job_id: str, handler: CaptureHandler) -> None:
        if job_id in self._threads and self._threads[job_id].is_alive():
            return
        q: queue.Queue[Optional[CaptureJob]] = queue.Queue()
        self._queues[job_id] = q

        def _run() -> None:
            while True:
                job = q.get()
                try:
                    if job is None:
                        break
                    handler(job)
                except Exception as exc:
                    logger.exception(
                        "Capture worker failed job=%s track=%s: %s",
                        job.job_id if job else "?",
                        job.track_id if job else "?",
                        exc,
                    )
                finally:
                    q.task_done()

        thread = threading.Thread(
            target=_run,
            daemon=True,
            name=f"live-scan-capture-{job_id[:8]}",
        )
        self._threads[job_id] = thread
        thread.start()

    def enqueue(self, job_id: str, track_id: int, *, capture_id: str | None = None) -> str:
        q = self._queues.get(job_id)
        if q is None:
            raise RuntimeError(f"Capture worker not started for job {job_id}")
        cid = capture_id or f"cap_{track_id}_{uuid.uuid4().hex[:8]}"
        q.put(CaptureJob(job_id=job_id, track_id=track_id, capture_id=cid))
        return cid

    def stop_worker(self, job_id: str) -> None:
        q = self._queues.pop(job_id, None)
        if q is not None:
            q.put(None)
        thread = self._threads.pop(job_id, None)
        if thread is not None:
            thread.join(timeout=3.0)


capture_queue = LiveScanCaptureQueue()
