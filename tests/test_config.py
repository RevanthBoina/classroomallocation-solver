"""Configuration and startup-contract tests.

The Render deployment must fail fast and loudly on a missing secret or a bad
environment value, and must never fall back to a default API key.
"""

from __future__ import annotations

import pytest

from app.config import Settings


def test_missing_api_key_fails_closed():
    with pytest.raises(RuntimeError) as error:
        Settings.from_env({})

    assert "SOLVER_API_KEY" in str(error.value)
    assert "never be committed" in str(error.value)


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_api_key_fails_closed(value):
    with pytest.raises(RuntimeError) as error:
        Settings.from_env({"SOLVER_API_KEY": value})

    assert "SOLVER_API_KEY" in str(error.value)


def test_defaults_match_the_documented_deployment_limits():
    settings = Settings.from_env({"SOLVER_API_KEY": "k"})

    assert settings.solver_time_limit_seconds == 60
    assert settings.solver_max_concurrent_jobs == 1
    assert settings.solver_search_workers == 1
    assert settings.job_ttl_seconds == 3600
    assert settings.job_max_pending == 32
    assert settings.job_max_retained == 256
    assert settings.max_request_bytes == 8 * 1024 * 1024
    assert settings.solver_max_candidates == 1_500_000
    assert settings.log_level == "INFO"


def test_environment_values_are_parsed_and_normalised():
    settings = Settings.from_env(
        {
            "SOLVER_API_KEY": "k",
            "LOG_LEVEL": "debug",
            "SOLVER_TIME_LIMIT_SECONDS": "12.5",
            "SOLVER_MAX_CONCURRENT_JOBS": "2",
            "JOB_MAX_PENDING": "4",
            "JOB_MAX_RETAINED": "8",
            "MAX_REQUEST_BYTES": "2048",
            "SOLVER_MAX_CANDIDATES": "5000",
        }
    )

    assert settings.log_level == "DEBUG"
    assert settings.solver_time_limit_seconds == 12.5
    assert settings.solver_max_concurrent_jobs == 2
    assert settings.job_max_pending == 4
    assert settings.job_max_retained == 8
    assert settings.max_request_bytes == 2048
    assert settings.solver_max_candidates == 5000


@pytest.mark.parametrize(
    "env",
    [
        {"SOLVER_TIME_LIMIT_SECONDS": "soon"},
        {"SOLVER_MAX_CONCURRENT_JOBS": "many"},
        {"LOG_LEVEL": "chatty"},
        {"MAX_REQUEST_BYTES": "512"},
        {"SOLVER_MAX_CANDIDATES": "10"},
        {"JOB_MAX_RETAINED": "-1"},
    ],
)
def test_invalid_values_are_reported_as_startup_errors(env):
    with pytest.raises(RuntimeError):
        Settings.from_env({"SOLVER_API_KEY": "k", **env})


def test_settings_are_frozen_and_reject_unknown_fields():
    settings = Settings(solver_api_key="k")

    with pytest.raises(Exception):
        settings.log_level = "DEBUG"  # type: ignore[misc]
    with pytest.raises(Exception):
        Settings(solver_api_key="k", unknown_field=1)  # type: ignore[call-arg]


def test_importing_the_app_without_the_secret_fails_fast():
    """Render must never start with a default or empty API key."""
    import os
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {key: value for key, value in os.environ.items() if key != "SOLVER_API_KEY"}
    env["PYTHONPATH"] = root

    result = subprocess.run(
        [sys.executable, "-c", "import app.main"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode != 0
    assert "SOLVER_API_KEY" in result.stderr
