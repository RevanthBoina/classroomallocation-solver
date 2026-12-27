"""Environment configuration for the solver service.

Every value comes from the process environment. There is no ``.env`` loading and
no default secret: ``SOLVER_API_KEY`` must be supplied by the platform (Render
environment secret) or the local shell.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

ENV_API_KEY = "SOLVER_API_KEY"
ENV_TIME_LIMIT = "SOLVER_TIME_LIMIT_SECONDS"
ENV_MAX_CONCURRENT = "SOLVER_MAX_CONCURRENT_JOBS"
ENV_SEARCH_WORKERS = "SOLVER_SEARCH_WORKERS"
ENV_RANDOM_SEED = "SOLVER_RANDOM_SEED"
ENV_JOB_TTL = "JOB_TTL_SECONDS"
ENV_JOB_MAX_PENDING = "JOB_MAX_PENDING"
ENV_JOB_MAX_RETAINED = "JOB_MAX_RETAINED"
ENV_MAX_REQUEST_BYTES = "MAX_REQUEST_BYTES"
ENV_SOLVER_MAX_CANDIDATES = "SOLVER_MAX_CANDIDATES"
ENV_LOG_LEVEL = "LOG_LEVEL"

LOG_LEVELS = frozenset({"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"})


class Settings(BaseModel):
    """Validated runtime configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    solver_api_key: str = Field(min_length=1)
    solver_time_limit_seconds: float = Field(default=60.0, gt=0, le=3600)
    solver_max_concurrent_jobs: int = Field(default=1, ge=1, le=8)
    solver_search_workers: int = Field(default=1, ge=1, le=32)
    solver_random_seed: int = Field(default=0, ge=0)
    job_ttl_seconds: int = Field(default=3600, ge=1)
    job_max_pending: int = Field(default=32, ge=1)
    job_max_retained: int = Field(default=256, ge=1, le=100_000)
    max_request_bytes: int = Field(default=8 * 1024 * 1024, ge=1024, le=256 * 1024 * 1024)
    solver_max_candidates: int = Field(default=1_500_000, ge=1_000, le=50_000_000)
    log_level: str = Field(default="INFO")

    @field_validator("solver_api_key")
    @classmethod
    def _reject_blank_key(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(f"{ENV_API_KEY} must not be blank")
        return value

    @field_validator("log_level")
    @classmethod
    def _known_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in LOG_LEVELS:
            raise ValueError(f"{ENV_LOG_LEVEL} must be one of {sorted(LOG_LEVELS)}, got {value!r}")
        return level

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from environment variables, failing fast and clearly."""
        source = os.environ if env is None else env

        api_key = source.get(ENV_API_KEY)
        if api_key is None or not api_key.strip():
            raise RuntimeError(
                f"{ENV_API_KEY} is required and must be a non-empty secret. "
                "Set it in the shell for local runs and in Render's environment secrets "
                "for deployments. It must never be committed to Git."
            )

        try:
            return cls(
                solver_api_key=api_key,
                solver_time_limit_seconds=_float_env(source, ENV_TIME_LIMIT, 60.0),
                solver_max_concurrent_jobs=_int_env(source, ENV_MAX_CONCURRENT, 1),
                solver_search_workers=_int_env(source, ENV_SEARCH_WORKERS, 1),
                solver_random_seed=_int_env(source, ENV_RANDOM_SEED, 0),
                job_ttl_seconds=_int_env(source, ENV_JOB_TTL, 3600),
                job_max_pending=_int_env(source, ENV_JOB_MAX_PENDING, 32),
                job_max_retained=_int_env(source, ENV_JOB_MAX_RETAINED, 256),
                max_request_bytes=_int_env(source, ENV_MAX_REQUEST_BYTES, 8 * 1024 * 1024),
                solver_max_candidates=_int_env(source, ENV_SOLVER_MAX_CANDIDATES, 1_500_000),
                log_level=(source.get(ENV_LOG_LEVEL) or "INFO").upper(),
            )
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in error['loc']) or 'configuration'}: {error['msg']}"
                for error in exc.errors()
            )
            raise RuntimeError(f"invalid configuration: {problems}") from exc


def _float_env(source: Mapping[str, str], name: str, default: float) -> float:
    raw = source.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number, got {raw!r}") from exc


def _int_env(source: Mapping[str, str], name: str, default: int) -> int:
    raw = source.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc
