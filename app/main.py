"""FastAPI application: public health/version, authenticated solve submission.

Routes (and nothing else) for this first deployment:

* ``GET  /health``        public liveness/readiness, never runs an optimization
* ``GET  /version``       public service and solver-model versions
* ``POST /solve``         bearer-authenticated, returns ``202`` with a job id
* ``GET  /jobs/{job_id}`` bearer-authenticated, queued/running/completed/failed

No CORS middleware exists on purpose: browsers must never call this service
directly, because the API key belongs to the calling backend.
"""

from __future__ import annotations

import hmac
import json
import logging
from contextlib import asynccontextmanager

import ortools
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import solver
from app.config import Settings
from app.jobs import JobCapacityError, JobManager
from app.schemas import (
    API_VERSION,
    SUPPORTED_RULE_TYPES,
    SUPPORTED_SCHEMA_VERSIONS,
    HealthResponse,
    JobResponse,
    SolveAcceptedResponse,
    SolveRequest,
    VersionResponse,
)

SERVICE_NAME = "classroomallocation-solver"

logger = logging.getLogger(__name__)

# Stable error codes for the calling backend, alongside FastAPI's ``detail``.
ERROR_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    422: "validation_error",
    429: "too_many_requests",
    500: "internal_error",
    503: "service_unavailable",
}


def _error_code(status_code: int) -> str:
    return ERROR_CODES.get(status_code, "error")


class _BodyTooLarge(Exception):
    """Raised internally when a request body passes the configured limit."""


class BodySizeLimitMiddleware:
    """Reject oversized request bodies before they are buffered in memory.

    The limit applies to the declared ``Content-Length`` and to the bytes actually
    received, so a chunked body cannot bypass it. This keeps one large request from
    consuming the memory of a 2 GB instance.
    """

    def __init__(self, app, max_bytes: int) -> None:  # noqa: ANN001 - ASGI app
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = _declared_content_length(scope)
        if declared is not None and declared > self.max_bytes:
            await _send_too_large(send, self.max_bytes)
            return

        received = 0
        started = False

        async def limited_receive():  # noqa: ANN202
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge
            return message

        async def tracked_send(message):  # noqa: ANN001, ANN202
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _BodyTooLarge:
            if not started:
                await _send_too_large(send, self.max_bytes)


def _declared_content_length(scope) -> int | None:  # noqa: ANN001
    for name, value in scope.get("headers", ()):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


async def _send_too_large(send, max_bytes: int) -> None:  # noqa: ANN001
    body = json.dumps(
        {
            "detail": f"Request body exceeds the {max_bytes} byte limit.",
            "code": "payload_too_large",
        }
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})

bearer_scheme = HTTPBearer(
    auto_error=False,
    description=(
        "Solver API key issued to the calling backend. Send "
        "`Authorization: Bearer <SOLVER_API_KEY>`. Browser clients must never hold it."
    ),
)


def require_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> None:
    """Constant-time API-key check for service-to-service calls."""
    expected = request.app.state.settings.solver_api_key
    supplied = credentials.credentials if credentials is not None else ""
    if not supplied or not hmac.compare_digest(
        supplied.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def create_app(
    settings: Settings | None = None, job_manager: JobManager | None = None
) -> FastAPI:
    """Build the application. ``SOLVER_API_KEY`` is required at startup."""
    resolved = settings or Settings.from_env()
    logging.basicConfig(level=logging.getLevelName(resolved.log_level))

    owns_manager = job_manager is None
    manager = job_manager or JobManager(
        time_limit_seconds=resolved.solver_time_limit_seconds,
        max_concurrent_jobs=resolved.solver_max_concurrent_jobs,
        job_ttl_seconds=resolved.job_ttl_seconds,
        max_pending_jobs=resolved.job_max_pending,
        max_retained_jobs=resolved.job_max_retained,
        random_seed=resolved.solver_random_seed,
        search_workers=resolved.solver_search_workers,
        max_candidates=resolved.solver_max_candidates,
    )
    logger.info(
        "starting %s: model=%s time_limit=%ss concurrency=%s pending=%s retained=%s "
        "max_request_bytes=%s max_candidates=%s",
        SERVICE_NAME,
        solver.MODEL_VERSION,
        resolved.solver_time_limit_seconds,
        resolved.solver_max_concurrent_jobs,
        resolved.job_max_pending,
        resolved.job_max_retained,
        resolved.max_request_bytes,
        resolved.solver_max_candidates,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if owns_manager:
            manager.close()

    app = FastAPI(
        title="ClassRoomAllocation Solver API",
        summary="Joint CP-SAT classroom allocation service",
        version=f"{API_VERSION} (model {solver.MODEL_VERSION})",
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.state.job_manager = manager
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=resolved.max_request_bytes)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        """Every error keeps ``detail`` and adds a stable ``code``."""
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "code": _error_code(exc.status_code)},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        """Compact, safe validation errors: type, location and message only.

        FastAPI's default also echoes the submitted value, which would send a
        multi-megabyte timetable back to the caller for one bad field.
        """
        detail = [
            {key: error[key] for key in ("type", "loc", "msg") if key in error}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(detail), "code": "validation_error"},
        )

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error.", "code": "internal_error"},
        )

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health() -> HealthResponse:
        """Liveness/readiness probe. Runs no optimization and exposes no config."""
        return HealthResponse(status="ok", service=SERVICE_NAME)

    @app.get("/version", response_model=VersionResponse, tags=["service"])
    def version() -> VersionResponse:
        """Service, API and solver-model versions."""
        return VersionResponse(
            service=SERVICE_NAME,
            api_version=API_VERSION,
            solver_model_version=solver.MODEL_VERSION,
            ortools_version=ortools.__version__,
            supported_schema_versions=list(SUPPORTED_SCHEMA_VERSIONS),
            supported_rule_types=list(SUPPORTED_RULE_TYPES),
        )

    @app.post(
        "/solve",
        response_model=SolveAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(require_api_key)],
        tags=["solve"],
    )
    def submit_solve(problem: SolveRequest) -> SolveAcceptedResponse:
        """Validate the problem, enqueue a solve job and return its id."""
        try:
            job_id = manager.submit(problem)
        except JobCapacityError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Solver capacity exhausted: {exc}",
                headers={"Retry-After": "5"},
            ) from exc
        return SolveAcceptedResponse(job_id=job_id, status="queued", status_url=f"/jobs/{job_id}")

    @app.get(
        "/jobs/{job_id}",
        response_model=JobResponse,
        dependencies=[Depends(require_api_key)],
        tags=["solve"],
        responses={404: {"description": "Unknown or expired job id"}},
    )
    def get_job(job_id: str) -> JobResponse:
        """Current job state; includes the solver result only when completed."""
        snapshot = manager.get(job_id)
        if snapshot is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Unknown or expired job id.",
            )
        return JobResponse(
            job_id=snapshot.job_id,
            status=snapshot.status,
            created_at=snapshot.created_at,
            updated_at=snapshot.updated_at,
            result=snapshot.result,
            error=snapshot.error,
        )

    return app


app = create_app()
