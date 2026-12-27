"""Bounded, single-process job manager.

CP-SAT work runs on a small thread pool so it never blocks the FastAPI event
loop. The interface is deliberately tiny (``submit`` / ``get`` / ``close``) so a
durable queue can replace it later without changing the HTTP contract.

Known limitation, by design: job records live in process memory. A restart or
redeploy loses queued, running and retained jobs. Run this service with exactly
one instance and one Uvicorn worker while that is true.

Memory is bounded on three sides: ``max_pending_jobs`` caps queued plus running
jobs, ``max_retained_jobs`` caps finished jobs kept for polling, and
``job_ttl_seconds`` expires them. Status transitions happen under one lock and are
idempotent, so a job can never be reported as two different terminal states and a
late worker cannot overwrite a finished record.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import Lock

from app import solver as solver_module
from app.schemas import JobError, JobStatus, SolveRequest, SolveResult

logger = logging.getLogger(__name__)

TERMINAL_STATUSES: frozenset[str] = frozenset({"completed", "failed"})


class JobCapacityError(RuntimeError):
    """The bounded job registry cannot accept another job right now."""


@dataclass(frozen=True)
class JobSnapshot:
    """Immutable view of a job, safe to hand to a response model."""

    job_id: str
    status: JobStatus
    created_at: str
    updated_at: str
    result: SolveResult | None = None
    error: JobError | None = None


@dataclass
class _JobRecord:
    job_id: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    problem: SolveRequest | None
    result: SolveResult | None = None
    error: JobError | None = None


class JobManager:
    """Submit solve requests, poll their state, expire old records."""

    def __init__(
        self,
        *,
        time_limit_seconds: float = 60.0,
        max_concurrent_jobs: int = 1,
        job_ttl_seconds: int = 3600,
        max_pending_jobs: int = 32,
        max_retained_jobs: int = 256,
        random_seed: int = 0,
        search_workers: int = 1,
        max_candidates: int = 1_500_000,
        solve_fn: Callable[..., SolveResult] | None = None,
    ) -> None:
        self._time_limit_seconds = time_limit_seconds
        self._job_ttl = timedelta(seconds=job_ttl_seconds)
        self._max_pending_jobs = max_pending_jobs
        self._max_retained_jobs = max_retained_jobs
        self._random_seed = random_seed
        self._search_workers = search_workers
        self._max_candidates = max_candidates
        self._solve = solve_fn or solver_module.solve
        self._jobs: dict[str, _JobRecord] = {}
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrent_jobs, thread_name_prefix="solver"
        )
        self._closed = False

    # -- public interface --------------------------------------------------

    def submit(self, problem: SolveRequest) -> str:
        """Register a job and start it in the background. Returns the job id."""
        with self._lock:
            if self._closed:
                raise JobCapacityError("the job manager is shutting down")
            self._purge_expired_locked()
            pending = sum(1 for job in self._jobs.values() if job.status not in TERMINAL_STATUSES)
            if pending >= self._max_pending_jobs:
                raise JobCapacityError(
                    f"{pending} jobs are already queued or running (limit {self._max_pending_jobs})"
                )
            job_id = uuid.uuid4().hex
            now = _utcnow()
            self._jobs[job_id] = _JobRecord(
                job_id=job_id,
                status="queued",
                created_at=now,
                updated_at=now,
                problem=problem,
            )
        try:
            self._executor.submit(self._run, job_id)
        except RuntimeError as exc:  # executor already shut down
            self._finish_locked(
                job_id,
                "failed",
                error=JobError(
                    code="shutting_down",
                    message="The service is shutting down. Resubmit the problem.",
                ),
            )
            raise JobCapacityError("the job manager is shutting down") from exc
        return job_id

    def get(self, job_id: str) -> JobSnapshot | None:
        """Return an immutable snapshot, or ``None`` when unknown or expired."""
        with self._lock:
            self._purge_expired_locked()
            record = self._jobs.get(job_id)
            if record is None:
                return None
            return JobSnapshot(
                job_id=record.job_id,
                status=record.status,
                created_at=record.created_at.isoformat(),
                updated_at=record.updated_at.isoformat(),
                result=record.result,
                error=record.error,
            )

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for job in self._jobs.values() if job.status not in TERMINAL_STATUSES)

    def close(self) -> None:
        """Stop accepting work. In-flight solves are abandoned, not killed."""
        with self._lock:
            self._closed = True
            self._jobs.clear()
        self._executor.shutdown(wait=False, cancel_futures=True)

    # -- internals ---------------------------------------------------------

    def _run(self, job_id: str) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None or record.status != "queued" or record.problem is None:
                # Already cancelled, finished or never registered: never re-run work.
                return
            record.status = "running"
            record.updated_at = _utcnow()
            problem = record.problem
            record.problem = None

        timer_limit = self._time_limit_seconds
        if problem.time_limit_seconds is not None:
            timer_limit = min(timer_limit, problem.time_limit_seconds)
        try:
            result = self._solve(
                problem,
                time_limit_seconds=timer_limit,
                random_seed=self._random_seed,
                num_search_workers=self._search_workers,
                max_candidates=self._max_candidates,
            )
        except Exception:  # noqa: BLE001 - never leak internals to the caller
            logger.exception("solver job %s failed", job_id)
            self._finish_locked(
                job_id,
                "failed",
                error=JobError(
                    code="internal_error",
                    message="The solver failed unexpectedly. The job can be resubmitted.",
                ),
            )
            return

        self._finish_locked(job_id, "completed", result=result)

    def _finish_locked(
        self,
        job_id: str,
        status: JobStatus,
        *,
        result: SolveResult | None = None,
        error: JobError | None = None,
    ) -> None:
        """Move a job to a terminal state exactly once.

        A record that is already terminal is left untouched, so duplicate or late
        worker callbacks can never contradict an answer the caller already saw.
        """
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None or record.status in TERMINAL_STATUSES:
                return
            record.status = status
            record.updated_at = _utcnow()
            record.result = result
            record.error = error
            record.problem = None
            self._evict_retained_locked()

    def _purge_expired_locked(self) -> None:
        if not self._jobs:
            return
        cutoff = _utcnow() - self._job_ttl
        expired = [
            job_id
            for job_id, record in self._jobs.items()
            if record.status in TERMINAL_STATUSES and record.updated_at < cutoff
        ]
        for job_id in expired:
            del self._jobs[job_id]

    def _evict_retained_locked(self) -> None:
        """Keep at most ``max_retained_jobs`` finished jobs, oldest first."""
        finished = sorted(
            (
                (record.updated_at, job_id)
                for job_id, record in self._jobs.items()
                if record.status in TERMINAL_STATUSES
            )
        )
        overflow = len(finished) - self._max_retained_jobs
        for _, job_id in finished[: max(overflow, 0)]:
            del self._jobs[job_id]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)
