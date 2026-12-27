"""Static deployment contract for the Render Blueprint.

These tests fail if the deployment definition drifts away from what the service
actually needs: one instance, one worker, a ``0.0.0.0``/$PORT bind, a public
``/health`` check, no committed secret, pinned runtime dependencies and a Python
version that matches the supported runtime.
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
RENDER = (ROOT / "render.yaml").read_text(encoding="utf-8")
RUNTIME_REQUIREMENTS = (ROOT / "requirements.txt").read_text(encoding="utf-8")
DEV_REQUIREMENTS = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
PYTHON_VERSION = (ROOT / ".python-version").read_text(encoding="utf-8").strip()


def _env_keys() -> list[str]:
    return re.findall(r"^\s*- key: ([A-Z0-9_]+)\s*$", RENDER, flags=re.MULTILINE)


def test_start_command_binds_every_interface_on_the_injected_port():
    command = next(
        line.split("startCommand:", 1)[1].strip()
        for line in RENDER.splitlines()
        if line.strip().startswith("startCommand:")
    )

    assert "--host 0.0.0.0" in command
    assert "--port $PORT" in command
    assert "--workers 1" in command


def test_blueprint_pins_one_instance_and_checks_health():
    assert re.search(r"^\s*numInstances: 1\s*$", RENDER, flags=re.MULTILINE)
    assert re.search(r"^\s*healthCheckPath: /health\s*$", RENDER, flags=re.MULTILINE)
    assert re.search(r"^\s*runtime: python\s*$", RENDER, flags=re.MULTILINE)


def test_build_command_installs_runtime_requirements_only():
    assert "buildCommand: pip install --no-cache-dir -r requirements.txt" in RENDER
    assert "requirements-dev.txt" not in RENDER


def test_api_key_is_a_prompted_secret_and_never_a_literal_value():
    block = RENDER.split("- key: SOLVER_API_KEY", 1)[1].split("- key:", 1)[0]

    assert "sync: false" in block
    assert "value:" not in block


def test_every_blueprint_variable_is_a_documented_setting():
    known = {
        "SOLVER_API_KEY",
        "SOLVER_TIME_LIMIT_SECONDS",
        "SOLVER_MAX_CONCURRENT_JOBS",
        "SOLVER_SEARCH_WORKERS",
        "SOLVER_RANDOM_SEED",
        "JOB_TTL_SECONDS",
        "JOB_MAX_PENDING",
        "JOB_MAX_RETAINED",
        "MAX_REQUEST_BYTES",
        "SOLVER_MAX_CANDIDATES",
        "LOG_LEVEL",
    }

    keys = _env_keys()
    assert keys
    assert set(keys) <= known, set(keys) - known
    assert "SOLVER_API_KEY" in keys


def test_runtime_requirements_are_pinned_and_contain_no_test_tools():
    pinned = [
        line.strip()
        for line in RUNTIME_REQUIREMENTS.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    assert pinned
    for requirement in pinned:
        assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[0-9][^=;\s]*", requirement), requirement
    assert not {"pytest", "httpx"} & {item.split("==")[0].lower() for item in pinned}


def test_dev_requirements_extend_the_runtime_set():
    assert "-r requirements.txt" in DEV_REQUIREMENTS
    assert "pytest==" in DEV_REQUIREMENTS
    assert "httpx==" in DEV_REQUIREMENTS


def test_python_version_matches_the_supported_runtime():
    assert PYTHON_VERSION.startswith("3.12")


def test_blueprint_never_contains_a_plausible_secret_value():
    for line in RENDER.splitlines():
        if "value:" in line:
            value = line.split("value:", 1)[1].strip().strip('"')
            # Only numbers and log-level names are allowed as literal values.
            assert re.fullmatch(r"[0-9]+|info|debug|warning|error|critical", value), line


def test_env_template_documents_every_setting_without_a_secret():
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    values = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in template.splitlines()
        if line and not line.startswith("#") and "=" in line
    }

    assert values["SOLVER_API_KEY"] == ""
    assert set(values) == {
        "SOLVER_API_KEY",
        "LOG_LEVEL",
        "SOLVER_TIME_LIMIT_SECONDS",
        "SOLVER_MAX_CONCURRENT_JOBS",
        "SOLVER_SEARCH_WORKERS",
        "SOLVER_RANDOM_SEED",
        "JOB_TTL_SECONDS",
        "JOB_MAX_PENDING",
        "JOB_MAX_RETAINED",
        "MAX_REQUEST_BYTES",
        "SOLVER_MAX_CANDIDATES",
    }
    assert set(values) <= set(_env_keys()) | {
        "SOLVER_SEARCH_WORKERS",
        "SOLVER_RANDOM_SEED",
    }
