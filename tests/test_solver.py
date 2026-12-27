"""Deterministic CP-SAT fixtures: feasible, conflicting and infeasible problems."""

from __future__ import annotations

import copy
import time

import pytest
from ortools.sat.python import cp_model
from pydantic import ValidationError

from app.schemas import SolveRequest
from app.solver import (
    CP_STATUS_NAMES,
    MODEL_VERSION,
    _validated_model_error,
    _Index,
    _ModelBuilder,
    _build_candidates,
    _build_windows,
    solve,
)

SOLVED_STATUSES = {"OPTIMAL", "FEASIBLE"}


def _run(payload: dict):
    return solve(SolveRequest.model_validate(payload), time_limit_seconds=10)


def _assignment(result, session_id: str):
    return next(item for item in result.assignments if item.session_id == session_id)


def test_feasible_problem_places_every_session_once(problem_payload):
    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert {item.session_id for item in result.assignments} == {
        session["id"] for session in problem_payload["sessions"]
    }
    assert len(result.assignments) == len(problem_payload["sessions"])
    assert result.diagnostics.presolved_infeasible is False
    assert result.solver_metadata.model_version == MODEL_VERSION


def test_assignments_respect_rooms_faculty_and_groups(problem_payload):
    result = _run(problem_payload)
    rooms = {room["id"]: room for room in problem_payload["rooms"]}

    by_room_slot: dict[tuple[str, str], str] = {}
    by_faculty_slot: dict[tuple[str, str], str] = {}
    by_group_slot: dict[tuple[str, str], str] = {}
    for item in result.assignments:
        session = next(s for s in problem_payload["sessions"] if s["id"] == item.session_id)
        room = rooms[item.room_id]
        assert room["capacity"] >= session["room_requirements"]["minimum_capacity"]
        for slot_id in item.time_slot_ids:
            assert by_room_slot.setdefault((item.room_id, slot_id), item.session_id) == item.session_id
            for faculty_id in session["faculty_ids"]:
                assert by_faculty_slot.setdefault((faculty_id, slot_id), item.session_id) == item.session_id
            for group_id in session["student_group_ids"]:
                assert by_group_slot.setdefault((group_id, slot_id), item.session_id) == item.session_id


def test_double_period_session_uses_contiguous_slots(problem_payload):
    for session in problem_payload["sessions"]:
        session["duration_minutes"] = 120

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    for item in result.assignments:
        assert item.time_slot_ids in (["t1", "t2"], ["t3", "t4"])
        assert item.end_minute - item.start_minute == 120


def test_duration_without_contiguous_window_is_infeasible(problem_payload):
    problem_payload["time_slots"] = [
        {"id": "t1", "day_id": "day-1", "day_order": 1, "start_minute": 540, "end_minute": 600},
        {"id": "t2", "day_id": "day-1", "day_order": 1, "start_minute": 630, "end_minute": 690},
    ]
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["sessions"][0]["duration_minutes"] = 120

    result = _run(problem_payload)

    assert result.status == "INFEASIBLE"
    assert result.assignments == []
    assert result.diagnostics.presolved_infeasible is True
    assert any("ses-2" in issue for issue in result.diagnostics.issues)


def test_capacity_requirement_that_no_room_meets_is_infeasible(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][0]]
    problem_payload["sessions"][0]["room_requirements"]["minimum_capacity"] = 500

    result = _run(problem_payload)

    assert result.status == "INFEASIBLE"
    assert result.assignments == []
    assert any("capacity 500" in issue for issue in result.diagnostics.issues)


def test_required_equipment_filters_rooms(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["sessions"][0]["room_requirements"]["required_equipment"] = ["projector"]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.assignments[0].room_id == "room-a"


def test_fixed_reservation_can_make_the_problem_infeasible(problem_payload):
    # Both capacity-55 sessions need room-a; a reservation keeps it busy on day-1
    # and on the first period of day-2, so only t4 is left for two sessions.
    problem_payload["fixed_reservations"] = [
        {
            "id": "reservation-a",
            "room_id": "room-a",
            "faculty_ids": ["fac-1"],
            "student_group_ids": [],
            "time_slot_ids": ["t1", "t2", "t3"],
        }
    ]

    result = _run(problem_payload)

    assert result.status == "INFEASIBLE"
    assert result.assignments == []
    assert result.objective_value is None


def test_fixed_reservation_blocks_shared_faculty(problem_payload):
    # fac-1 teaches only ses-1; reserving fac-1 for every period removes it entirely.
    problem_payload["fixed_reservations"] = [
        {
            "id": "reservation-a",
            "room_id": "room-b",
            "faculty_ids": ["fac-1"],
            "student_group_ids": [],
            "time_slot_ids": ["t1", "t2", "t3", "t4"],
        }
    ]

    result = _run(problem_payload)

    assert result.status == "INFEASIBLE"
    assert result.assignments == []
    assert any("ses-1" in issue for issue in result.diagnostics.issues)


def test_overlapping_fixed_reservations_are_reported_as_infeasible(problem_payload):
    problem_payload["fixed_reservations"] = [
        {
            "id": "reservation-a",
            "room_id": "room-b",
            "faculty_ids": [],
            "student_group_ids": [],
            "time_slot_ids": ["t1"],
        },
        {
            "id": "reservation-b",
            "room_id": "room-b",
            "faculty_ids": [],
            "student_group_ids": [],
            "time_slot_ids": ["t1"],
        },
    ]

    result = _run(problem_payload)

    assert result.status == "INFEASIBLE"
    assert result.assignments == []
    assert any("reservation-a" in issue and "reservation-b" in issue for issue in result.diagnostics.issues)


def test_hard_room_restriction_rule_is_enforced(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "department-policy",
            "type": "session_room_restriction",
            "classification": "hard",
            "scope": {"session_ids": ["ses-2"]},
            "parameters": {"room_ids": ["room-b"]},
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.assignments[0].room_id == "room-b"


def test_unsatisfiable_hard_rule_returns_infeasible(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][0]]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "department-policy",
            "type": "session_room_restriction",
            "classification": "hard",
            "scope": {"session_ids": ["ses-1"]},
            "parameters": {"room_ids": ["room-b"]},
        }
    ]

    result = _run(problem_payload)

    assert result.status == "INFEASIBLE"
    assert result.assignments == []
    assert any("rule-1" in issue for issue in result.diagnostics.issues)


def test_hard_start_slot_restriction_rule_is_enforced(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "institution-policy",
            "type": "session_start_slot_restriction",
            "classification": "hard",
            "scope": {"course_ids": ["course-b"]},
            "parameters": {"slot_ids": ["t3"]},
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.assignments[0].time_slot_ids == ["t3"]


def test_hard_faculty_cap_spreads_sessions_across_days(problem_payload):
    problem_payload["sessions"] = [
        problem_payload["sessions"][1],
        problem_payload["sessions"][2],
    ]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "workload",
            "type": "faculty_max_sessions_per_day",
            "classification": "hard",
            "scope": {"faculty_ids": ["fac-2"]},
            "parameters": {"max_sessions": 1},
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    days = {item.session_id: item.day_id for item in result.assignments}
    assert days["ses-2"] != days["ses-3"]


def test_soft_preference_avoids_violation(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "room-preference",
            "type": "session_room_restriction",
            "classification": "soft",
            "scope": {"session_ids": ["ses-2"]},
            "parameters": {"room_ids": ["room-b"]},
            "weight": 3,
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.assignments[0].room_id == "room-b"
    assert result.objective_value == 0
    assert result.penalty_breakdown[0].violations == 0


def test_soft_preference_reports_violation_when_impossible(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][0]]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "room-preference",
            "type": "session_room_restriction",
            "classification": "soft",
            "scope": {"session_ids": ["ses-1"]},
            "parameters": {"room_ids": ["room-b"]},
            "weight": 3,
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.assignments[0].room_id == "room-a"
    assert result.objective_value == 3
    entry = result.penalty_breakdown[0]
    assert entry.rule_id == "rule-1"
    assert entry.weight == 3
    assert entry.violations == 1
    assert entry.weighted_penalty == 3


def test_category_id_is_metadata_only(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    rule = {
        "id": "rule-1",
        "category_id": "first-category",
        "type": "session_start_slot_restriction",
        "classification": "soft",
        "scope": {"session_ids": ["ses-2"]},
        "parameters": {"slot_ids": ["t1"]},
        "weight": 2,
    }
    problem_payload["constraints"] = [dict(rule)]
    first = _run(problem_payload)

    problem_payload["constraints"] = [dict(rule, category_id="second-category")]
    second = _run(problem_payload)

    assert first.status == second.status
    assert first.objective_value == second.objective_value
    assert first.penalty_breakdown[0].category_id == "first-category"
    assert second.penalty_breakdown[0].category_id == "second-category"


def test_series_same_room_preference_is_honoured(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    second = dict(problem_payload["sessions"][0])
    second.update(
        {
            "id": "ses-4",
            "series_id": "series-b",
            "course_id": "course-b",
            "faculty_ids": ["fac-2"],
            "student_group_ids": ["grp-2"],
            "room_requirements": {"minimum_capacity": 20},
        }
    )
    problem_payload["sessions"].append(second)
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "room-continuity",
            "type": "series_same_room",
            "classification": "soft",
            "weight": 4,
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    rooms = {item.room_id for item in result.assignments}
    assert rooms == {"room-a"} or rooms == {"room-b"}
    assert result.objective_value == 0


def test_travel_costs_penalise_location_changes(problem_payload):
    # room-a is in block-1 and room-b in block-2; both are unavailable in one period
    # so the student group must move between blocks on the same day.
    problem_payload["rooms"][0]["unavailable_slot_ids"] = ["t2"]
    problem_payload["rooms"][1]["unavailable_slot_ids"] = ["t1"]
    base = problem_payload["sessions"][1]
    problem_payload["sessions"] = [
        dict(base, id="ses-2", allowed_start_slot_ids=["t1"]),
        dict(base, id="ses-3", allowed_start_slot_ids=["t2"]),
    ]
    problem_payload["time_slots"] = [
        {"id": "t1", "day_id": "day-1", "day_order": 1, "start_minute": 540, "end_minute": 600},
        {"id": "t2", "day_id": "day-1", "day_order": 1, "start_minute": 600, "end_minute": 660},
    ]
    problem_payload["travel_costs"] = [
        {"from_location_id": "block-1", "to_location_id": "block-2", "cost": 7},
        {"from_location_id": "block-2", "to_location_id": "block-1", "cost": 7},
    ]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "travel",
            "type": "travel_minimization",
            "classification": "soft",
            "weight": 2,
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert {item.room_id for item in result.assignments} == {"room-a", "room-b"}
    assert result.objective_value == 14
    assert result.penalty_breakdown[0].violations == 7


def test_zero_travel_cost_between_rooms_keeps_objective_zero(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["travel_costs"] = [
        {"from_location_id": "block-1", "to_location_id": "block-2", "cost": 0},
        {"from_location_id": "block-2", "to_location_id": "block-1", "cost": 0},
    ]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "travel",
            "type": "travel_minimization",
            "classification": "soft",
            "weight": 2,
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.objective_value == 0


def test_room_capacity_waste_prefers_the_smaller_room(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "space-efficiency",
            "type": "room_capacity_waste",
            "classification": "soft",
            "weight": 1,
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.assignments[0].room_id == "room-b"
    assert result.objective_value == 10  # 30 seats available for a 20-seat session


def test_unavailable_slot_on_shared_group_is_respected(problem_payload):
    problem_payload["student_groups"][0]["unavailable_slot_ids"] = ["t1", "t2", "t3"]
    problem_payload["sessions"] = [problem_payload["sessions"][0]]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.assignments[0].time_slot_ids == ["t4"]


def test_unknown_rule_type_is_rejected_by_the_schema(problem_payload):
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "custom",
            "type": "optimise_happiness",
            "classification": "hard",
            "parameters": {},
        }
    ]

    with pytest.raises(ValidationError) as error:
        SolveRequest.model_validate(problem_payload)
    assert "optimise_happiness" in str(error.value)


def test_hard_rule_with_weight_is_rejected(problem_payload):
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "custom",
            "type": "series_same_room",
            "classification": "hard",
            "weight": 10,
        }
    ]

    with pytest.raises(ValidationError) as error:
        SolveRequest.model_validate(problem_payload)
    assert "must not declare a 'weight'" in str(error.value)


def test_hard_day_restriction_rule_is_enforced(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "campus-policy",
            "type": "session_day_restriction",
            "classification": "hard",
            "scope": {"session_ids": ["ses-2"]},
            "parameters": {"day_ids": ["day-2"]},
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.assignments[0].day_id == "day-2"


def test_hard_series_same_room_puts_a_series_in_one_room(problem_payload):
    first = dict(problem_payload["sessions"][1])
    first.update({"id": "ses-4", "series_id": "series-b"})
    second = dict(problem_payload["sessions"][1])
    second.update({"id": "ses-5", "series_id": "series-b"})
    problem_payload["sessions"] = [first, second]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "room-continuity",
            "type": "series_same_room",
            "classification": "hard",
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert len({item.room_id for item in result.assignments}) == 1


def test_hard_student_group_cap_spreads_sessions_across_days(problem_payload):
    first = dict(problem_payload["sessions"][1])
    first.update({"id": "ses-4"})
    second = dict(problem_payload["sessions"][1])
    second.update({"id": "ses-5"})
    problem_payload["sessions"] = [first, second]
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "student-workload",
            "type": "student_group_max_sessions_per_day",
            "classification": "hard",
            "parameters": {"max_sessions": 1},
        }
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert len({item.day_id for item in result.assignments}) == 2


def test_rule_with_unknown_parameter_is_rejected(problem_payload):
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "custom",
            "type": "series_same_room",
            "classification": "soft",
            "weight": 1,
            "parameters": {"room_ids": ["room-a"]},
        }
    ]

    with pytest.raises(ValidationError) as error:
        SolveRequest.model_validate(problem_payload)
    assert "invalid parameters" in str(error.value)


def test_rule_parameter_referencing_unknown_room_is_rejected(problem_payload):
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "custom",
            "type": "session_room_restriction",
            "classification": "hard",
            "parameters": {"room_ids": ["room-zzz"]},
        }
    ]

    with pytest.raises(ValidationError) as error:
        SolveRequest.model_validate(problem_payload)
    assert "room-zzz" in str(error.value)


# ---------------------------------------------------------------------------
# Authoritative enrollment and partially overlapping cohorts
# ---------------------------------------------------------------------------


def _set_members(payload: dict, group_id: str, size: int) -> None:
    group = next(item for item in payload["student_groups"] if item["id"] == group_id)
    group["student_ids"] = [f"{group_id}-s{number}" for number in range(size)]
    group["student_count"] = size


def test_room_capacity_uses_authoritative_enrollment(problem_payload):
    _set_members(problem_payload, "grp-1", 45)
    problem_payload["sessions"] = [problem_payload["sessions"][0]]
    problem_payload["sessions"][0]["room_requirements"] = {}

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assignment = result.assignments[0]
    assert assignment.enrollment == 45
    assert assignment.required_capacity == 45
    assert assignment.room_id == "room-a"  # room-b only holds 30


def test_declared_minimum_capacity_is_still_a_floor(problem_payload):
    _set_members(problem_payload, "grp-1", 10)
    problem_payload["sessions"] = [problem_payload["sessions"][0]]
    problem_payload["sessions"][0]["room_requirements"] = {"minimum_capacity": 200}

    result = _run(problem_payload)

    assert result.status == "INFEASIBLE"
    assert result.assignments == []
    message = next(item for item in result.diagnostics.issues if "ses-1" in item)
    assert "capacity 200" in message
    assert "10 enrolled students" in message


def test_membership_must_match_student_count(problem_payload):
    group = problem_payload["student_groups"][0]
    group["student_ids"] = ["x1", "x2"]
    group["student_count"] = 3

    with pytest.raises(ValidationError) as error:
        SolveRequest.model_validate(problem_payload)
    assert "student_count" in str(error.value)


def _cohort_payload(problem_payload, second_members: range) -> dict:
    _set_members(problem_payload, "grp-1", 50)
    problem_payload["student_groups"] = [
        problem_payload["student_groups"][0],
        {
            "id": "grp-2",
            "student_count": 50,
            "student_ids": [f"grp-1-s{number}" for number in second_members],
        },
    ]
    problem_payload["rooms"][1]["capacity"] = 60
    problem_payload["time_slots"] = [
        {"id": "t1", "day_id": "day-1", "day_order": 1, "start_minute": 540, "end_minute": 600}
    ]
    base = {
        "series_id": None,
        "course_id": "course-x",
        "duration_minutes": 60,
        "session_type": "elective",
        "room_requirements": {"minimum_capacity": 50},
    }
    problem_payload["sessions"] = [
        dict(base, id="ses-a", faculty_ids=["fac-1"], student_group_ids=["grp-1"]),
        dict(base, id="ses-b", course_id="course-y", faculty_ids=["fac-2"], student_group_ids=["grp-2"]),
    ]
    return problem_payload


def test_partially_overlapping_elective_cohorts_conflict(problem_payload):
    payload = _cohort_payload(problem_payload, range(40, 90))

    result = _run(payload)

    assert result.status == "INFEASIBLE"
    assert result.assignments == []
    assert any(
        "grp-1" in note and "grp-2" in note for note in result.diagnostics.cohort_overlaps
    )


def test_disjoint_cohorts_can_share_a_period(problem_payload):
    payload = _cohort_payload(problem_payload, range(50, 100))

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    rooms = {item.session_id: item.room_id for item in result.assignments}
    assert rooms["ses-a"] != rooms["ses-b"]


def test_shared_cohort_conflict_also_blocks_room_sharing(problem_payload):
    payload = _cohort_payload(problem_payload, range(40, 90))
    payload["time_slots"].append(
        {"id": "t2", "day_id": "day-1", "day_order": 1, "start_minute": 600, "end_minute": 660}
    )

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    slots = {item.session_id: item.time_slot_ids for item in result.assignments}
    assert slots["ses-a"] != slots["ses-b"]


# ---------------------------------------------------------------------------
# Travel transitions, gaps and separate feasibility / cost treatment
# ---------------------------------------------------------------------------


def _travel_payload(
    problem_payload: dict,
    *,
    second_slot: str,
    minutes: int = 15,
    cost: int = 5,
    with_time_rule: bool = False,
    with_cost_rule: bool = True,
) -> dict:
    problem_payload["time_slots"] = [
        {"id": "t1", "day_id": "day-1", "day_order": 1, "start_minute": 540, "end_minute": 600},
        {"id": "t2", "day_id": "day-1", "day_order": 1, "start_minute": 600, "end_minute": 660},
        {"id": "t3", "day_id": "day-1", "day_order": 1, "start_minute": 660, "end_minute": 720},
    ]
    problem_payload["rooms"][1]["capacity"] = 60
    problem_payload["sessions"] = [
        {
            "id": "ses-1",
            "course_id": "course-x",
            "faculty_ids": ["fac-1"],
            "student_group_ids": ["grp-1"],
            "duration_minutes": 60,
            "session_type": "theory",
            "room_requirements": {"minimum_capacity": 20},
            "allowed_start_slot_ids": ["t1"],
        },
        {
            "id": "ses-2",
            "course_id": "course-y",
            "faculty_ids": ["fac-2"],
            "student_group_ids": ["grp-1"],
            "duration_minutes": 60,
            "session_type": "theory",
            "room_requirements": {"minimum_capacity": 20},
            "allowed_start_slot_ids": [second_slot],
        },
    ]
    problem_payload["constraints"] = [
        {
            "id": "pin-room-a",
            "category_id": "space",
            "type": "session_room_restriction",
            "classification": "hard",
            "scope": {"session_ids": ["ses-1"]},
            "parameters": {"room_ids": ["room-a"]},
        },
        {
            "id": "pin-room-b",
            "category_id": "space",
            "type": "session_room_restriction",
            "classification": "hard",
            "scope": {"session_ids": ["ses-2"]},
            "parameters": {"room_ids": ["room-b"]},
        },
    ]
    if with_time_rule:
        problem_payload["constraints"].append(
            {
                "id": "travel-time",
                "category_id": "movement",
                "type": "travel_time_feasibility",
                "classification": "hard",
            }
        )
    if with_cost_rule:
        problem_payload["constraints"].append(
            {
                "id": "travel-cost",
                "category_id": "movement",
                "type": "travel_minimization",
                "classification": "soft",
                "weight": 1,
            }
        )
    problem_payload["travel_costs"] = [
        {
            "from_location_id": "block-1",
            "to_location_id": "block-2",
            "cost": cost,
            "minutes": minutes,
        },
        {
            "from_location_id": "block-2",
            "to_location_id": "block-1",
            "cost": cost,
            "minutes": minutes,
        },
    ]
    return problem_payload


def test_travel_time_feasibility_rejects_a_zero_gap_move(problem_payload):
    payload = _travel_payload(problem_payload, second_slot="t2", with_time_rule=True)

    result = _run(payload)

    assert result.status == "INFEASIBLE"
    assert result.assignments == []


def test_travel_time_feasibility_allows_a_long_enough_gap(problem_payload):
    payload = _travel_payload(problem_payload, second_slot="t3", with_time_rule=True)

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    assert len(result.assignments) == 2


def test_travel_time_feasibility_accounts_for_gaps(problem_payload):
    # 60 free minutes between the classes, but the walk takes 90.
    payload = _travel_payload(
        problem_payload, second_slot="t3", minutes=90, with_time_rule=True
    )

    result = _run(payload)

    assert result.status == "INFEASIBLE"


def test_travel_cost_is_charged_across_free_periods(problem_payload):
    payload = _travel_payload(problem_payload, second_slot="t3", cost=5)

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    entry = next(item for item in result.penalty_breakdown if item.rule_id == "travel-cost")
    assert entry.violations == 5
    assert result.objective_value == 5


def test_travel_cost_is_not_charged_twice_for_one_move(problem_payload):
    payload = _travel_payload(problem_payload, second_slot="t2", cost=3)

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    entry = next(item for item in result.penalty_breakdown if item.rule_id == "travel-cost")
    assert entry.violations == 3


def test_travel_rules_require_a_complete_matrix(problem_payload):
    payload = _travel_payload(problem_payload, second_slot="t3")
    payload["travel_costs"] = payload["travel_costs"][:1]

    with pytest.raises(ValidationError) as error:
        SolveRequest.model_validate(payload)
    assert "complete directed matrix" in str(error.value)


def test_travel_rules_require_room_locations(problem_payload):
    payload = _travel_payload(problem_payload, second_slot="t3")
    payload["rooms"][1]["location_id"] = None

    with pytest.raises(ValidationError) as error:
        SolveRequest.model_validate(payload)
    assert "no location_id" in str(error.value)


def test_skipped_objective_is_never_reported_as_optimised(problem_payload, monkeypatch):
    import app.solver as solver_module

    monkeypatch.setattr(solver_module, "MAX_TRAVEL_TABLE_ENTRIES", 0)
    payload = _travel_payload(problem_payload, second_slot="t3")

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    assert result.objective_complete is False
    assert result.skipped_objectives
    assert "travel-cost" in result.skipped_objectives[0]
    assert any("travel" in issue for issue in result.diagnostics.issues)


def test_skipped_hard_rule_makes_the_result_unverified(problem_payload, monkeypatch):
    import app.solver as solver_module

    monkeypatch.setattr(solver_module, "MAX_TRAVEL_TABLE_ENTRIES", 0)
    payload = _travel_payload(
        problem_payload, second_slot="t3", with_time_rule=True, with_cost_rule=False
    )

    result = _run(payload)

    assert result.status == "UNKNOWN"
    assert result.assignments == []
    assert result.objective_complete is False


# ---------------------------------------------------------------------------
# Lexicographic soft-constraint tiers
# ---------------------------------------------------------------------------


def test_tier_zero_wins_over_a_much_heavier_lower_tier(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["constraints"] = [
        {
            "id": "tier0-room-b",
            "category_id": "first-priority",
            "type": "session_room_restriction",
            "classification": "soft",
            "weight": 1,
            "tier": 0,
            "parameters": {"room_ids": ["room-b"]},
        },
        {
            "id": "tier1-room-a",
            "category_id": "second-priority",
            "type": "session_room_restriction",
            "classification": "soft",
            "weight": 1000,
            "tier": 1,
            "parameters": {"room_ids": ["room-a"]},
        },
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.assignments[0].room_id == "room-b"
    assert [(item.tier, item.weighted_penalty) for item in result.tier_objectives] == [
        (0, 0),
        (1, 1000),
    ]
    assert result.objective_value == 1000
    assert result.solver_metadata.tiers == 2


def test_weighted_sum_without_tiers_prefers_the_heavy_rule(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    problem_payload["constraints"] = [
        {
            "id": "light",
            "category_id": "first-priority",
            "type": "session_room_restriction",
            "classification": "soft",
            "weight": 1,
            "parameters": {"room_ids": ["room-b"]},
        },
        {
            "id": "heavy",
            "category_id": "second-priority",
            "type": "session_room_restriction",
            "classification": "soft",
            "weight": 1000,
            "parameters": {"room_ids": ["room-a"]},
        },
    ]

    result = _run(problem_payload)

    assert result.status in SOLVED_STATUSES
    assert result.assignments[0].room_id == "room-a"
    # The two preferences are mutually exclusive, so the best weighted total is 1:
    # satisfying the heavy rule costs one unit of the light rule.
    assert result.objective_value == 1


def test_hard_rule_must_not_declare_a_tier(problem_payload):
    problem_payload["constraints"] = [
        {
            "id": "rule-1",
            "category_id": "custom",
            "type": "series_same_room",
            "classification": "hard",
            "tier": 2,
        }
    ]

    with pytest.raises(ValidationError) as error:
        SolveRequest.model_validate(problem_payload)
    assert "tier" in str(error.value)


# ---------------------------------------------------------------------------
# Explicit room-continuity scopes
# ---------------------------------------------------------------------------


def _two_session_payload(problem_payload, *, slots: list[dict], starts: tuple[str, str]) -> dict:
    problem_payload["time_slots"] = slots
    problem_payload["rooms"][1]["capacity"] = 60
    base = {
        "series_id": "series-z",
        "course_id": "course-z",
        "faculty_ids": ["fac-1"],
        "student_group_ids": ["grp-2"],
        "duration_minutes": 60,
        "session_type": "theory",
        "room_requirements": {"minimum_capacity": 20},
    }
    problem_payload["sessions"] = [
        dict(base, id="ses-1", allowed_start_slot_ids=[starts[0]]),
        dict(base, id="ses-2", allowed_start_slot_ids=[starts[1]]),
    ]
    return problem_payload


TWO_DAYS = [
    {"id": "t1", "day_id": "day-1", "day_order": 1, "start_minute": 540, "end_minute": 600},
    {"id": "t2", "day_id": "day-1", "day_order": 1, "start_minute": 600, "end_minute": 660},
    {"id": "t3", "day_id": "day-2", "day_order": 2, "start_minute": 540, "end_minute": 600},
    {"id": "t4", "day_id": "day-2", "day_order": 2, "start_minute": 600, "end_minute": 660},
]


def test_room_continuity_same_day_keeps_a_group_in_one_room(problem_payload):
    payload = _two_session_payload(problem_payload, slots=TWO_DAYS, starts=("t1", "t2"))
    payload["constraints"] = [
        {
            "id": "day-continuity",
            "category_id": "space",
            "type": "room_continuity",
            "classification": "hard",
            "scope": {"student_group_ids": ["grp-2"]},
            "parameters": {"pattern": "same_day", "unit": "student_group"},
        }
    ]

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    rooms = {item.room_id for item in result.assignments}
    days = {item.day_id for item in result.assignments}
    assert len(rooms) == 1
    assert len(days) == 1


def test_room_continuity_consecutive_pins_back_to_back_classes(problem_payload):
    payload = _two_session_payload(problem_payload, slots=TWO_DAYS[:2], starts=("t1", "t2"))
    payload["rooms"][0]["unavailable_slot_ids"] = ["t2"]
    payload["constraints"] = [
        {
            "id": "back-to-back",
            "category_id": "space",
            "type": "room_continuity",
            "classification": "hard",
            "scope": {"student_group_ids": ["grp-2"]},
            "parameters": {"pattern": "consecutive", "unit": "student_group"},
        }
    ]

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    rooms = {item.session_id: item.room_id for item in result.assignments}
    assert rooms["ses-2"] == "room-b"  # room-a is unavailable in t2
    assert rooms["ses-1"] == "room-b"  # and continuity pins the first class there too


def test_unconstrained_consecutive_classes_may_switch_rooms(problem_payload):
    payload = _two_session_payload(problem_payload, slots=TWO_DAYS[:2], starts=("t1", "t2"))
    payload["rooms"][0]["unavailable_slot_ids"] = ["t2"]
    payload["rooms"][1]["unavailable_slot_ids"] = ["t1"]

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    rooms = {item.session_id: item.room_id for item in result.assignments}
    assert rooms["ses-1"] == "room-a"
    assert rooms["ses-2"] == "room-b"


def test_soft_room_continuity_reports_the_violation(problem_payload):
    payload = _two_session_payload(problem_payload, slots=TWO_DAYS[:2], starts=("t1", "t2"))
    payload["rooms"][0]["unavailable_slot_ids"] = ["t2"]
    payload["rooms"][1]["unavailable_slot_ids"] = ["t1"]
    payload["constraints"] = [
        {
            "id": "prefer-continuity",
            "category_id": "space",
            "type": "room_continuity",
            "classification": "soft",
            "weight": 2,
            "scope": {"student_group_ids": ["grp-2"]},
            "parameters": {"pattern": "consecutive", "unit": "student_group"},
        }
    ]

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    entry = result.penalty_breakdown[0]
    assert entry.rule_id == "prefer-continuity"
    assert entry.violations == 1
    assert entry.weighted_penalty == 2
    assert result.objective_value == 2


def test_room_continuity_series_pattern_spans_the_week(problem_payload):
    payload = _two_session_payload(problem_payload, slots=TWO_DAYS, starts=("t1", "t3"))
    payload["constraints"] = [
        {
            "id": "series-continuity",
            "category_id": "space",
            "type": "room_continuity",
            "classification": "hard",
            "scope": {"series_ids": ["series-z"]},
            "parameters": {"pattern": "series", "unit": "series"},
        }
    ]

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    assert len({item.room_id for item in result.assignments}) == 1


def test_room_continuity_consecutive_rejects_non_resource_units(problem_payload):
    payload = _two_session_payload(problem_payload, slots=TWO_DAYS, starts=("t1", "t3"))
    payload["constraints"] = [
        {
            "id": "bad",
            "category_id": "space",
            "type": "room_continuity",
            "classification": "hard",
            "parameters": {"pattern": "consecutive", "unit": "course"},
        }
    ]

    with pytest.raises(ValidationError) as error:
        SolveRequest.model_validate(payload)
    assert "consecutive" in str(error.value)


# ---------------------------------------------------------------------------
# Registry integrity
# ---------------------------------------------------------------------------


def test_rule_registry_and_schema_registry_agree():
    from app.schemas import RULE_CLASSIFICATIONS
    from app.solver import HARD_RULE_BUILDERS, SOFT_RULE_BUILDERS

    for rule_type, classifications in RULE_CLASSIFICATIONS.items():
        if "hard" in classifications:
            assert rule_type in HARD_RULE_BUILDERS, rule_type
        else:
            assert rule_type not in HARD_RULE_BUILDERS, rule_type
        if "soft" in classifications:
            assert rule_type in SOFT_RULE_BUILDERS, rule_type
        else:
            assert rule_type not in SOFT_RULE_BUILDERS, rule_type
    assert set(HARD_RULE_BUILDERS) | set(SOFT_RULE_BUILDERS) == set(RULE_CLASSIFICATIONS)


def test_travel_is_never_charged_across_days(problem_payload):
    payload = _travel_payload(problem_payload, second_slot="t3", cost=7)
    payload["time_slots"][2]["day_id"] = "day-2"
    payload["time_slots"][2]["day_order"] = 2

    result = _run(payload)

    assert result.status in SOLVED_STATUSES
    entry = next(item for item in result.penalty_breakdown if item.rule_id == "travel-cost")
    assert entry.violations == 0
    assert result.objective_value == 0


def test_a_day_with_one_class_needs_no_travel_model(problem_payload):
    payload = _travel_payload(problem_payload, second_slot="t3", cost=7)
    payload["time_slots"][2]["day_id"] = "day-2"
    payload["time_slots"][2]["day_order"] = 2

    request = SolveRequest.model_validate(payload)
    index = _Index(request)
    builder = _ModelBuilder(index, _build_candidates(index, _build_windows(index)))
    builder.build()
    result = _run(payload)

    # Two classes of one group on different days can never form a transition, so no
    # travel block is built and the objective contributes a constant zero.
    assert not any(builder.travel_blocks.values())
    assert result.status in SOLVED_STATUSES
    entry = next(item for item in result.penalty_breakdown if item.rule_id == "travel-cost")
    assert entry.violations == 0
    assert result.objective_value == 0
    assert result.objective_complete is True


def test_every_tier_reports_its_proven_status(problem_payload):
    payload = _travel_payload(problem_payload, second_slot="t3", cost=4)
    payload["constraints"].append(
        {
            "id": "waste",
            "category_id": "space",
            "type": "room_capacity_waste",
            "classification": "soft",
            "weight": 2,
            "tier": 1,
        }
    )

    result = _run(payload)

    assert result.status == "OPTIMAL"
    assert result.objective_complete is True
    assert [(item.tier, item.status) for item in result.tier_objectives] == [
        (0, "OPTIMAL"),
        (1, "OPTIMAL"),
    ]
    assert [item.rule_id for item in result.penalty_breakdown] == ["travel-cost", "waste"]
    assert all(item.rule_ids for item in result.tier_objectives)


# ---------------------------------------------------------------------------
# Deployment guards: model size, time limit and status reporting
# ---------------------------------------------------------------------------


def test_candidate_limit_refuses_an_oversized_problem(problem_payload):
    request = SolveRequest.model_validate(problem_payload)

    result = solve(request, max_candidates=2)

    assert result.status == "UNKNOWN"
    assert result.assignments == []
    assert result.objective_value is None
    assert result.solver_metadata.num_candidates == 2
    assert any("deployment limit" in issue for issue in result.diagnostics.issues)
    assert "SOLVER_MAX_CANDIDATES" in " ".join(result.diagnostics.issues)


def test_a_valid_model_passes_cp_sat_validation(problem_payload):
    request = SolveRequest.model_validate(problem_payload)
    index = _Index(request)
    builder = _ModelBuilder(index, _build_candidates(index, _build_windows(index)))
    builder.build()

    assert _validated_model_error(builder.model) == ""


def test_cp_sat_rejection_is_reported_as_model_invalid(problem_payload, monkeypatch):
    request = SolveRequest.model_validate(problem_payload)
    original = cp_model.CpSolver.Solve

    def rejecting_solve(self, model, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        original(self, model, *args, **kwargs)
        return cp_model.MODEL_INVALID

    monkeypatch.setattr(cp_model.CpSolver, "Solve", rejecting_solve)

    result = solve(request)

    assert result.status == "MODEL_INVALID"
    assert result.assignments == []
    assert result.objective_value is None
    assert result.diagnostics.solver_status == "MODEL_INVALID"


def test_only_contract_statuses_are_ever_reported():
    assert CP_STATUS_NAMES == {"OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN", "MODEL_INVALID"}


def test_time_limit_is_respected_even_when_it_is_tiny(problem_payload):
    request = SolveRequest.model_validate(problem_payload)

    started = time.perf_counter()
    result = solve(request, time_limit_seconds=0.05)
    elapsed = time.perf_counter() - started

    assert result.status in CP_STATUS_NAMES
    assert elapsed < 10
    assert (result.status in {"OPTIMAL", "FEASIBLE"}) or result.assignments == []


def test_hard_rules_are_constraints_not_penalties(problem_payload):
    problem_payload["sessions"] = [problem_payload["sessions"][1]]
    payload = _travel_payload(problem_payload, second_slot="t2", with_time_rule=True)

    result = _run(payload)

    # A violated hard rule can only be infeasible; it never becomes a soft penalty.
    assert result.status == "INFEASIBLE"
    assert result.objective_value is None
    assert result.penalty_breakdown == []
