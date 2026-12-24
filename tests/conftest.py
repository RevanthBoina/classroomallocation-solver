"""Shared test configuration and small, deterministic scheduling fixtures.

Every fixture is university-neutral: days, periods, rooms and rule categories are
invented here and carry no product meaning. Tests are run with
``python -m pytest``.
"""

from __future__ import annotations

import copy
import os

os.environ.setdefault("SOLVER_API_KEY", "test-api-key")
os.environ.setdefault("SOLVER_TIME_LIMIT_SECONDS", "10")

import pytest  # noqa: E402

BASE_PROBLEM: dict = {
    "schema_version": "1.0",
    "institution_id": "inst-1",
    "academic_term_id": "term-1",
    "policy_version": "policy-1",
    "time_slots": [
        {"id": "t1", "day_id": "day-1", "day_order": 1, "start_minute": 540, "end_minute": 600},
        {"id": "t2", "day_id": "day-1", "day_order": 1, "start_minute": 600, "end_minute": 660},
        {"id": "t3", "day_id": "day-2", "day_order": 2, "start_minute": 540, "end_minute": 600},
        {"id": "t4", "day_id": "day-2", "day_order": 2, "start_minute": 600, "end_minute": 660},
    ],
    "rooms": [
        {
            "id": "room-a",
            "capacity": 60,
            "room_type": "lecture",
            "equipment": ["projector"],
            "location_id": "block-1",
            "unavailable_slot_ids": [],
        },
        {
            "id": "room-b",
            "capacity": 30,
            "room_type": "lecture",
            "equipment": [],
            "location_id": "block-2",
            "unavailable_slot_ids": [],
        },
    ],
    "faculty": [{"id": "fac-1"}, {"id": "fac-2"}],
    "student_groups": [
        {"id": "grp-1", "student_count": 55},
        {"id": "grp-2", "student_count": 20},
    ],
    "sessions": [
        {
            "id": "ses-1",
            "series_id": "series-a",
            "course_id": "course-a",
            "faculty_ids": ["fac-1"],
            "student_group_ids": ["grp-1"],
            "duration_minutes": 60,
            "session_type": "theory",
            "room_requirements": {"minimum_capacity": 55, "allowed_room_types": ["lecture"]},
        },
        {
            "id": "ses-2",
            "course_id": "course-b",
            "faculty_ids": ["fac-2"],
            "student_group_ids": ["grp-2"],
            "duration_minutes": 60,
            "session_type": "theory",
            "room_requirements": {"minimum_capacity": 20},
        },
        {
            "id": "ses-3",
            "course_id": "course-c",
            "faculty_ids": ["fac-2"],
            "student_group_ids": ["grp-1"],
            "duration_minutes": 60,
            "session_type": "theory",
            "room_requirements": {"minimum_capacity": 55},
        },
    ],
    "fixed_reservations": [],
    "constraints": [],
    "travel_costs": [],
}


@pytest.fixture
def problem_payload() -> dict:
    """A deep copy of a small feasible problem that tests may mutate."""
    return copy.deepcopy(BASE_PROBLEM)


@pytest.fixture
def session_of():
    """Return a helper that finds a session dict by id inside a payload."""

    def lookup(payload: dict, session_id: str) -> dict:
        return next(session for session in payload["sessions"] if session["id"] == session_id)

    return lookup
