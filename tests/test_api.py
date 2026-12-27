"""Endpoint, authentication, job-lifecycle and error-contract tests."""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

import ortools

from app.config import Settings
from app.jobs import JobManager
from app.main import BodySizeLimitMiddleware, create_app
from app.solver import solve

API_KEY = "test-api-key"
AUTH = {"Authorization": f"Bearer {API_KEY}"}
TERMINAL = {"completed", "failed"}


@pytest.fixture
def settings() -> Settings:
    return Settings(
        solver_api_key=API_KEY,
        solver_time_limit_seconds=10,
        job_ttl_seconds=600,
        job_max_pending=4,
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def wait_for_job(client: TestClient, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}", headers=AUTH)
        assert response.status_code == 200
        body = response.json()
        if body["status"] in TERMINAL:
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


# ---------------------------------------------------------------------------
# Public routes
# ---------------------------------------------------------------------------


def test_health_is_public_and_exposes_no_configuration(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "classroomallocation-solver"}
    assert API_KEY not in response.text
    assert "assignments" not in response.json()


def test_version_is_public_and_reports_model_version(client):
    response = client.get("/version")

    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "classroomallocation-solver"
    assert body["api_version"] == "v1"
    assert body["solver_model_version"]
    assert body["ortools_version"] == ortools.__version__
    assert body["supported_schema_versions"] == ["1.0"]
    assert "travel_minimization" in body["supported_rule_types"]
    assert API_KEY not in response.text


def test_openapi_documents_bearer_security_and_only_the_contract_routes(client):
    schema = client.get("/openapi.json").json()

    schemes = schema["components"]["securitySchemes"]
    assert any(scheme["scheme"] == "bearer" for scheme in schemes.values())
    assert set(schema["paths"]) == {"/health", "/version", "/solve", "/jobs/{job_id}"}
    assert schema["paths"]["/solve"]["post"]["security"]


def test_no_browser_cors_headers_are_returned(client):
    response = client.get("/health", headers={"Origin": "https://example.test"})

    assert "access-control-allow-origin" not in {key.lower() for key in response.headers}


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-key"},
        {"Authorization": "Basic dGVzdDp0ZXN0"},
        {"Authorization": "Bearer "},
    ],
)
def test_solve_rejects_bad_credentials(client, problem_payload, headers):
    response = client.post("/solve", json=problem_payload, headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_job_lookup_requires_credentials(client):
    assert client.get("/jobs/anything").status_code == 401


# ---------------------------------------------------------------------------
# Job lifecycle
# ---------------------------------------------------------------------------


def test_solve_is_accepted_then_completes(client, problem_payload):
    response = client.post("/solve", json=problem_payload, headers=AUTH)

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["status_url"] == f"/jobs/{body['job_id']}"

    job = wait_for_job(client, body["job_id"])
    assert job["status"] == "completed"
    assert job["error"] is None
    result = job["result"]
    assert result["status"] in {"OPTIMAL", "FEASIBLE"}
    assert len(result["assignments"]) == len(problem_payload["sessions"])
    assert result["solver_metadata"]["model_version"]


def test_infeasible_problem_completes_with_an_explicit_result(client, problem_payload):
    problem_payload["sessions"][0]["room_requirements"]["minimum_capacity"] = 500

    response = client.post("/solve", json=problem_payload, headers=AUTH)
    job = wait_for_job(client, response.json()["job_id"])

    assert job["status"] == "completed"
    assert job["result"]["status"] == "INFEASIBLE"
    assert job["result"]["assignments"] == []
    assert job["result"]["objective_value"] is None
    assert job["result"]["diagnostics"]["issues"]


def test_unknown_job_id_returns_404(client):
    response = client.get("/jobs/does-not-exist", headers=AUTH)

    assert response.status_code == 404
    assert API_KEY not in response.text


def test_queue_capacity_returns_503_with_retry_after(problem_payload):
    release = threading.Event()

    def blocking_solve(problem, **kwargs):  # noqa: ANN001, ANN003, ARG001
        release.wait(timeout=10)
        return solve(problem, time_limit_seconds=10)

    manager = JobManager(
        max_concurrent_jobs=1,
        max_pending_jobs=1,
        job_ttl_seconds=600,
        solve_fn=blocking_solve,
    )
    app = create_app(Settings(solver_api_key=API_KEY), job_manager=manager)
    try:
        with TestClient(app) as client:
            first = client.post("/solve", json=problem_payload, headers=AUTH)
            assert first.status_code == 202

            second = client.post("/solve", json=problem_payload, headers=AUTH)
            assert second.status_code == 503
            assert second.headers["retry-after"] == "5"
            assert "capacity" in second.json()["detail"].lower()
    finally:
        release.set()
        manager.close()


def test_solver_crash_is_reported_as_failed_without_internals(problem_payload):
    def exploding_solve(problem, **kwargs):  # noqa: ANN001, ANN003, ARG001
        raise RuntimeError("secret internal detail")

    manager = JobManager(
        max_concurrent_jobs=1,
        max_pending_jobs=2,
        job_ttl_seconds=600,
        solve_fn=exploding_solve,
    )
    app = create_app(Settings(solver_api_key=API_KEY), job_manager=manager)
    try:
        with TestClient(app) as client:
            response = client.post("/solve", json=problem_payload, headers=AUTH)
            job = wait_for_job(client, response.json()["job_id"])

            assert job["status"] == "failed"
            assert job["result"] is None
            assert job["error"]["code"] == "internal_error"
            assert "secret internal detail" not in str(job)
    finally:
        manager.close()


def test_expired_job_is_not_returned(problem_payload):
    manager = JobManager(max_concurrent_jobs=1, job_ttl_seconds=1, max_pending_jobs=2)
    app = create_app(Settings(solver_api_key=API_KEY), job_manager=manager)
    try:
        with TestClient(app) as client:
            response = client.post("/solve", json=problem_payload, headers=AUTH)
            job_id = response.json()["job_id"]
            wait_for_job(client, job_id)

            time.sleep(1.2)
            assert client.get(f"/jobs/{job_id}", headers=AUTH).status_code == 404
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# Validation contract
# ---------------------------------------------------------------------------


def test_duplicate_ids_are_rejected(client, problem_payload):
    problem_payload["rooms"].append(dict(problem_payload["rooms"][0]))

    response = client.post("/solve", json=problem_payload, headers=AUTH)

    assert response.status_code == 422
    assert "duplicate" in response.text.lower()


def test_broken_reference_is_rejected(client, problem_payload):
    problem_payload["sessions"][0]["faculty_ids"] = ["missing-faculty"]

    response = client.post("/solve", json=problem_payload, headers=AUTH)

    assert response.status_code == 422
    assert "missing-faculty" in response.text


def test_unsupported_rule_type_is_rejected_with_its_name(client, problem_payload):
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "anything",
            "type": "preferred_room_magic",
            "classification": "soft",
            "weight": 1,
        }
    ]

    response = client.post("/solve", json=problem_payload, headers=AUTH)

    assert response.status_code == 422
    assert "preferred_room_magic" in response.text


def test_soft_rule_without_weight_is_rejected(client, problem_payload):
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "anything",
            "type": "series_same_room",
            "classification": "soft",
        }
    ]

    response = client.post("/solve", json=problem_payload, headers=AUTH)

    assert response.status_code == 422
    assert "weight" in response.text


def test_malformed_slot_range_is_rejected(client, problem_payload):
    problem_payload["time_slots"][0]["end_minute"] = 500

    response = client.post("/solve", json=problem_payload, headers=AUTH)

    assert response.status_code == 422
    assert "end_minute" in response.text


def test_version_lists_the_new_rule_types(client):
    body = client.get("/version").json()

    assert "room_continuity" in body["supported_rule_types"]
    assert "travel_time_feasibility" in body["supported_rule_types"]


def test_travel_rule_without_a_full_matrix_is_rejected(client, problem_payload):
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "movement",
            "type": "travel_minimization",
            "classification": "soft",
            "weight": 1,
        }
    ]

    response = client.post("/solve", json=problem_payload, headers=AUTH)

    assert response.status_code == 422
    assert "complete directed matrix" in response.text


def test_job_result_reports_tiers_and_objective_completeness(client, problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["constraints"] = [
        {
            "id": "tier-0",
            "category_id": "first",
            "type": "session_room_restriction",
            "classification": "soft",
            "weight": 1,
            "tier": 0,
            "parameters": {"room_ids": ["room-b"]},
        },
        {
            "id": "tier-1",
            "category_id": "second",
            "type": "session_room_restriction",
            "classification": "soft",
            "weight": 50,
            "tier": 1,
            "parameters": {"room_ids": ["room-a"]},
        },
    ]

    response = client.post("/solve", json=problem_payload, headers=AUTH)
    result = wait_for_job(client, response.json()["job_id"])["result"]

    assert result["status"] in {"OPTIMAL", "FEASIBLE"}
    assert result["objective_complete"] is True
    assert result["skipped_objectives"] == []
    assert [item["tier"] for item in result["tier_objectives"]] == [0, 1]
    assignment = result["assignments"][0]
    assert assignment["enrollment"] == 20
    assert assignment["required_capacity"] == 20


# ---------------------------------------------------------------------------
# Deployment-hardening contract
# ---------------------------------------------------------------------------


def test_error_bodies_carry_a_stable_code(client, problem_payload):
    unauthorized = client.post("/solve", json=problem_payload)
    assert unauthorized.status_code == 401
    assert unauthorized.json()["code"] == "unauthorized"
    assert unauthorized.json()["detail"]

    not_found = client.get("/jobs/missing", headers=AUTH)
    assert not_found.status_code == 404
    assert not_found.json()["code"] == "not_found"

    invalid = client.post("/solve", json={"schema_version": "1.0"}, headers=AUTH)
    assert invalid.status_code == 422
    assert invalid.json()["code"] == "validation_error"
    assert isinstance(invalid.json()["detail"], list)
    assert API_KEY not in invalid.text


def test_validation_errors_never_echo_the_submitted_payload(client, problem_payload):
    marker = "x" * 20_000
    problem_payload["sessions"][0]["faculty_ids"] = [marker]

    response = client.post("/solve", json=problem_payload, headers=AUTH)

    assert response.status_code == 422
    assert marker not in response.text
    assert len(response.text) < 5_000
    assert response.json()["detail"][0]["msg"]


def test_oversized_request_body_is_rejected_before_parsing(problem_payload):
    settings = Settings(solver_api_key=API_KEY, max_request_bytes=1024)
    app = create_app(settings, job_manager=JobManager(max_pending_jobs=1))
    try:
        with TestClient(app) as client:
            response = client.post("/solve", json=problem_payload, headers=AUTH)

            assert response.status_code == 413
            assert response.json()["code"] == "payload_too_large"
            assert client.get("/health").status_code == 200
    finally:
        app.state.job_manager.close()


def test_running_job_is_visible_and_health_stays_responsive(problem_payload):
    started = threading.Event()
    release = threading.Event()

    def slow_solve(problem, **kwargs):  # noqa: ANN001, ANN003
        started.set()
        release.wait(timeout=10)
        return solve(problem, time_limit_seconds=10)

    manager = JobManager(max_concurrent_jobs=1, max_pending_jobs=2, solve_fn=slow_solve)
    app = create_app(Settings(solver_api_key=API_KEY), job_manager=manager)
    try:
        with TestClient(app) as client:
            job_id = client.post("/solve", json=problem_payload, headers=AUTH).json()["job_id"]
            assert started.wait(timeout=10)

            running = client.get(f"/jobs/{job_id}", headers=AUTH).json()
            assert running["status"] == "running"
            assert running["result"] is None
            assert client.get("/health").status_code == 200

            release.set()
            assert wait_for_job(client, job_id)["status"] == "completed"
    finally:
        release.set()
        manager.close()


def test_retained_finished_jobs_are_capped(problem_payload):
    manager = JobManager(max_concurrent_jobs=1, max_pending_jobs=2, max_retained_jobs=2)
    app = create_app(Settings(solver_api_key=API_KEY), job_manager=manager)
    try:
        with TestClient(app) as client:
            job_ids = []
            for _ in range(3):
                response = client.post("/solve", json=problem_payload, headers=AUTH)
                job_id = response.json()["job_id"]
                wait_for_job(client, job_id)
                job_ids.append(job_id)

            assert client.get(f"/jobs/{job_ids[-1]}", headers=AUTH).status_code == 200
            assert client.get(f"/jobs/{job_ids[0]}", headers=AUTH).status_code == 404
    finally:
        manager.close()


def test_submitting_after_shutdown_is_refused(problem_payload):
    manager = JobManager(max_concurrent_jobs=1, max_pending_jobs=1)
    app = create_app(Settings(solver_api_key=API_KEY), job_manager=manager)
    manager.close()

    with TestClient(app) as client:
        response = client.post("/solve", json=problem_payload, headers=AUTH)

    assert response.status_code == 503
    assert response.json()["code"] == "service_unavailable"
    assert response.headers["retry-after"] == "5"


def test_job_timestamps_are_iso8601_and_ordered(client, problem_payload):
    response = client.post("/solve", json=problem_payload, headers=AUTH)
    job = wait_for_job(client, response.json()["job_id"])

    created = datetime.fromisoformat(job["created_at"])
    updated = datetime.fromisoformat(job["updated_at"])
    assert created.tzinfo is not None
    assert updated >= created
    assert set(job) == {"job_id", "status", "created_at", "updated_at", "result", "error"}


def test_a_tiny_time_limit_still_answers(client, problem_payload):
    problem_payload["time_limit_seconds"] = 0.1

    response = client.post("/solve", json=problem_payload, headers=AUTH)
    job = wait_for_job(client, response.json()["job_id"])

    assert job["status"] == "completed"
    assert job["result"]["status"] in {"OPTIMAL", "FEASIBLE", "UNKNOWN", "INFEASIBLE"}
    assert client.get("/health").status_code == 200


def test_chunked_body_without_a_content_length_is_still_capped():
    sent: list[dict] = []

    async def inner(scope, receive, send):  # noqa: ANN001, ANN202
        while True:
            message = await receive()
            if message["type"] == "http.request" and not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    chunks = [b"a" * 6, b"b" * 6]

    async def receive():  # noqa: ANN202
        if chunks:
            chunk = chunks.pop(0)
            return {"type": "http.request", "body": chunk, "more_body": bool(chunks)}
        return {"type": "http.disconnect"}

    async def send(message):  # noqa: ANN001, ANN202
        sent.append(message)

    asyncio.run(BodySizeLimitMiddleware(inner, max_bytes=10)({"type": "http", "headers": []}, receive, send))

    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413
    assert b"payload_too_large" in sent[1]["body"]
