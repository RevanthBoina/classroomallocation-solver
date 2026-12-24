"""Deterministic CP-SAT fixtures: feasible, conflicting and infeasible problems."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import SolveRequest
from app.solver import MODEL_VERSION, solve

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
        {"from_location_id": "block-1", "to_location_id": "block-2", "cost": 0}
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
