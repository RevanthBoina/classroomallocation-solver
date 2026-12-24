"""Pydantic models and the single structural/reference validation boundary.

Everything a caller can get wrong about the *shape* of a scheduling problem is
rejected here with HTTP 422 before a job is queued. A structurally valid problem
that simply cannot be scheduled is not a validation error: it becomes an
``INFEASIBLE`` solver result.

No university-specific value (day names, slot counts, lunch windows, room
codes, categories, priorities) is encoded in this module.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

SUPPORTED_SCHEMA_VERSIONS: tuple[str, ...] = ("1.0",)
API_VERSION = "v1"

Identifier = Annotated[str, StringConstraints(min_length=1, max_length=128, strip_whitespace=True)]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------


class TimeSlot(_Base):
    """One atomic weekly period as defined by the institution."""

    id: Identifier
    day_id: Identifier
    day_order: int = Field(ge=1, description="Institution-defined ordering of the day.")
    start_minute: int = Field(ge=0, le=1440, description="Minutes from the start of the day.")
    end_minute: int = Field(ge=1, le=1440, description="Minutes from the start of the day.")

    @model_validator(mode="after")
    def _nonzero_length(self) -> TimeSlot:
        if self.end_minute <= self.start_minute:
            raise ValueError(
                f"slot '{self.id}' has end_minute {self.end_minute} <= start_minute {self.start_minute}"
            )
        return self


class Room(_Base):
    id: Identifier
    capacity: int = Field(ge=0)
    room_type: Identifier
    equipment: list[Identifier] = Field(default_factory=list)
    location_id: Identifier | None = Field(
        default=None,
        description="Institution-defined location granularity used for travel costs.",
    )
    unavailable_slot_ids: list[Identifier] = Field(default_factory=list)


class Faculty(_Base):
    id: Identifier
    unavailable_slot_ids: list[Identifier] = Field(default_factory=list)


class StudentGroup(_Base):
    id: Identifier
    student_count: int = Field(ge=0)
    unavailable_slot_ids: list[Identifier] = Field(default_factory=list)


class RoomRequirements(_Base):
    """Data-driven room eligibility for one session."""

    minimum_capacity: int = Field(default=0, ge=0)
    allowed_room_types: list[Identifier] = Field(default_factory=list)
    required_equipment: list[Identifier] = Field(default_factory=list)


class Session(_Base):
    """One class meeting that must be placed exactly once."""

    id: Identifier
    series_id: Identifier | None = Field(
        default=None,
        description="Groups recurring meetings that may share a room under a policy.",
    )
    course_id: Identifier
    faculty_ids: list[Identifier] = Field(default_factory=list)
    student_group_ids: list[Identifier] = Field(default_factory=list)
    duration_minutes: int = Field(ge=1, le=1440)
    session_type: Identifier
    room_requirements: RoomRequirements = Field(default_factory=RoomRequirements)
    allowed_start_slot_ids: list[Identifier] = Field(
        default_factory=list,
        description="Empty means every period is an allowed start.",
    )


class FixedReservation(_Base):
    """An existing booking outside this problem that must be respected."""

    id: Identifier
    room_id: Identifier
    faculty_ids: list[Identifier] = Field(default_factory=list)
    student_group_ids: list[Identifier] = Field(default_factory=list)
    time_slot_ids: list[Identifier] = Field(min_length=1)


class TravelCost(_Base):
    """Directed travel cost between two institution-defined locations."""

    from_location_id: Identifier
    to_location_id: Identifier
    cost: int = Field(ge=0)


# ---------------------------------------------------------------------------
# University-defined rules
# ---------------------------------------------------------------------------


class RuleScope(_Base):
    """Which sessions/resources a rule applies to.

    Session selectors are a union: an empty selection set means "every session".
    Resource selectors narrow resource-targeted rules (for example a
    per-day cap applies only to the listed faculty).
    """

    session_ids: list[Identifier] = Field(default_factory=list)
    series_ids: list[Identifier] = Field(default_factory=list)
    course_ids: list[Identifier] = Field(default_factory=list)
    session_types: list[Identifier] = Field(default_factory=list)
    faculty_ids: list[Identifier] = Field(default_factory=list)
    student_group_ids: list[Identifier] = Field(default_factory=list)


class _NoParameters(_Base):
    pass


class _RoomIdsParameters(_Base):
    room_ids: list[Identifier] = Field(min_length=1)


class _SlotIdsParameters(_Base):
    slot_ids: list[Identifier] = Field(min_length=1)


class _DayIdsParameters(_Base):
    day_ids: list[Identifier] = Field(min_length=1)


class _MaxSessionsParameters(_Base):
    max_sessions: int = Field(ge=0)


# Executable rule types. ``category_id`` on a rule is institution-defined
# metadata and never changes solver behaviour; only ``type`` does.
_SPECS: dict[str, tuple[type[_Base], frozenset[str]]] = {
    # type -> (parameter model, supported classifications)
    "session_room_restriction": (_RoomIdsParameters, frozenset({"hard", "soft"})),
    "session_start_slot_restriction": (_SlotIdsParameters, frozenset({"hard", "soft"})),
    "session_day_restriction": (_DayIdsParameters, frozenset({"hard"})),
    "faculty_max_sessions_per_day": (_MaxSessionsParameters, frozenset({"hard"})),
    "student_group_max_sessions_per_day": (_MaxSessionsParameters, frozenset({"hard"})),
    "series_same_room": (_NoParameters, frozenset({"hard", "soft"})),
    "room_capacity_waste": (_NoParameters, frozenset({"soft"})),
    "travel_minimization": (_NoParameters, frozenset({"soft"})),
}

SUPPORTED_RULE_TYPES: tuple[str, ...] = tuple(sorted(_SPECS))


class Constraint(_Base):
    """A university-created hard or soft scheduling rule."""

    id: Identifier
    category_id: Identifier = Field(
        description="Institution-defined category metadata; does not affect behaviour."
    )
    type: str = Field(description=f"Executable rule type, one of: {', '.join(SUPPORTED_RULE_TYPES)}")
    classification: Literal["hard", "soft"]
    scope: RuleScope | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    weight: int | None = Field(
        default=None,
        description="Integer weight for soft rules; the objective is minimised.",
    )

    @field_validator("type")
    @classmethod
    def _known_type(cls, value: str) -> str:
        if value not in _SPECS:
            raise ValueError(
                f"unsupported rule type {value!r}; supported types: {', '.join(SUPPORTED_RULE_TYPES)}"
            )
        return value

    @model_validator(mode="after")
    def _check_rule(self) -> Constraint:
        param_model, classifications = _SPECS[self.type]
        if self.classification not in classifications:
            raise ValueError(
                f"rule type '{self.type}' does not support classification "
                f"'{self.classification}'; supported: {', '.join(sorted(classifications))}"
            )
        if self.classification == "soft":
            if self.weight is None or self.weight < 1:
                raise ValueError(f"soft rule '{self.id}' requires an integer 'weight' >= 1")
        elif self.weight is not None:
            raise ValueError(
                f"hard rule '{self.id}' must not declare a 'weight'; hard rules are enforced "
                "as constraints, never as objective penalties"
            )
        try:
            validated = param_model.model_validate(self.parameters)
        except Exception as exc:  # pydantic ValidationError -> compact message
            errors = getattr(exc, "errors", None)
            if errors:
                first = errors()[0]
                location = ".".join(str(part) for part in first["loc"])
                raise ValueError(
                    f"rule '{self.id}' has invalid parameters for type '{self.type}': "
                    f"{location}: {first['msg']}"
                ) from exc
            raise
        self.parameters = validated.model_dump(mode="python")
        return self


# ---------------------------------------------------------------------------
# Solve request
# ---------------------------------------------------------------------------


class SolveRequest(_Base):
    """A normalized, university-neutral weekly scheduling problem."""

    schema_version: str
    institution_id: Identifier
    academic_term_id: Identifier
    policy_version: Identifier
    time_slots: list[TimeSlot] = Field(min_length=1)
    rooms: list[Room] = Field(min_length=1)
    faculty: list[Faculty] = Field(default_factory=list)
    student_groups: list[StudentGroup] = Field(default_factory=list)
    sessions: list[Session] = Field(min_length=1)
    fixed_reservations: list[FixedReservation] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)
    travel_costs: list[TravelCost] = Field(default_factory=list)
    time_limit_seconds: float | None = Field(
        default=None,
        gt=0,
        le=3600,
        description="Optional per-request time limit; the service limit still caps it.",
    )

    @field_validator("schema_version")
    @classmethod
    def _supported_version(cls, value: str) -> str:
        if value not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"unsupported schema_version {value!r}; supported versions: "
                f"{', '.join(SUPPORTED_SCHEMA_VERSIONS)}"
            )
        return value

    @model_validator(mode="after")
    def _check_references(self) -> SolveRequest:
        slot_ids = _unique_ids(self.time_slots, "time_slots")
        room_ids = _unique_ids(self.rooms, "rooms")
        faculty_ids = _unique_ids(self.faculty, "faculty")
        group_ids = _unique_ids(self.student_groups, "student_groups")
        session_ids = _unique_ids(self.sessions, "sessions")
        _unique_ids(self.fixed_reservations, "fixed_reservations")
        _unique_ids(self.constraints, "constraints")

        for room in self.rooms:
            _require_subset(room.unavailable_slot_ids, slot_ids, f"room '{room.id}' unavailable slots")
        for member in self.faculty:
            _require_subset(member.unavailable_slot_ids, slot_ids, f"faculty '{member.id}' unavailable slots")
        for group in self.student_groups:
            _require_subset(group.unavailable_slot_ids, slot_ids, f"student group '{group.id}' unavailable slots")

        series_ids = {session.series_id for session in self.sessions if session.series_id is not None}
        course_ids = {session.course_id for session in self.sessions}
        session_types = {session.session_type for session in self.sessions}

        for session in self.sessions:
            _require_subset(session.faculty_ids, faculty_ids, f"session '{session.id}' faculty")
            _require_subset(session.student_group_ids, group_ids, f"session '{session.id}' student groups")
            _require_subset(
                session.allowed_start_slot_ids,
                slot_ids,
                f"session '{session.id}' allowed start slots",
            )

        for reservation in self.fixed_reservations:
            _require_subset([reservation.room_id], room_ids, f"fixed reservation '{reservation.id}' room")
            _require_subset(reservation.faculty_ids, faculty_ids, f"fixed reservation '{reservation.id}' faculty")
            _require_subset(
                reservation.student_group_ids,
                group_ids,
                f"fixed reservation '{reservation.id}' student groups",
            )
            _require_subset(
                reservation.time_slot_ids, slot_ids, f"fixed reservation '{reservation.id}' time slots"
            )

        day_ids = {slot.day_id for slot in self.time_slots}
        for rule in self.constraints:
            parameter_targets = {
                "room_ids": room_ids,
                "slot_ids": slot_ids,
                "day_ids": day_ids,
            }
            for field_name, allowed in parameter_targets.items():
                if field_name in rule.parameters:
                    _require_subset(
                        rule.parameters[field_name], allowed, f"rule '{rule.id}' {field_name}"
                    )
            scope = rule.scope
            if scope is None:
                continue
            _require_subset(scope.session_ids, session_ids, f"rule '{rule.id}' scope session_ids")
            _require_subset(scope.series_ids, series_ids, f"rule '{rule.id}' scope series_ids")
            _require_subset(scope.course_ids, course_ids, f"rule '{rule.id}' scope course_ids")
            _require_subset(scope.session_types, session_types, f"rule '{rule.id}' scope session_types")
            _require_subset(scope.faculty_ids, faculty_ids, f"rule '{rule.id}' scope faculty_ids")
            _require_subset(scope.student_group_ids, group_ids, f"rule '{rule.id}' scope student_group_ids")

        return self


def _unique_ids(items: list[Any], collection: str) -> set[str]:
    seen: set[str] = set()
    duplicates: list[str] = []
    for item in items:
        if item.id in seen:
            duplicates.append(item.id)
        seen.add(item.id)
    if duplicates:
        raise ValueError(f"{collection} contains duplicate ids: {', '.join(sorted(set(duplicates)))}")
    return seen


def _require_subset(values: list[str], allowed: set[str], label: str) -> None:
    unknown = sorted({value for value in values if value not in allowed})
    if unknown:
        raise ValueError(f"{label} reference unknown ids: {', '.join(unknown)}")


# ---------------------------------------------------------------------------
# Solver result
# ---------------------------------------------------------------------------

SolveStatus = Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN", "MODEL_INVALID"]
JobStatus = Literal["queued", "running", "completed", "failed"]


class Assignment(_Base):
    session_id: str
    room_id: str
    time_slot_ids: list[str]
    day_id: str
    start_minute: int
    end_minute: int
    faculty_ids: list[str]
    student_group_ids: list[str]


class PenaltyBreakdownEntry(_Base):
    rule_id: str
    rule_type: str
    category_id: str
    weight: int
    violations: int
    weighted_penalty: int


class Diagnostics(_Base):
    solver_status: str
    presolved_infeasible: bool = False
    issues: list[str] = Field(default_factory=list)


class SolverMetadata(_Base):
    model_version: str
    solver_status: str
    elapsed_seconds: float
    num_sessions: int
    num_candidates: int
    num_variables: int
    num_constraints: int
    branches: int | None = None
    conflicts: int | None = None
    wall_time_seconds: float | None = None


class SolveResult(_Base):
    status: SolveStatus
    assignments: list[Assignment] = Field(
        default_factory=list,
        description="Complete only for OPTIMAL and FEASIBLE; always empty otherwise.",
    )
    objective_value: int | None = None
    penalty_breakdown: list[PenaltyBreakdownEntry] = Field(default_factory=list)
    diagnostics: Diagnostics
    solver_metadata: SolverMetadata


class JobError(_Base):
    code: str
    message: str


class SolveAcceptedResponse(_Base):
    job_id: str
    status: JobStatus = "queued"
    status_url: str


class JobResponse(_Base):
    job_id: str
    status: JobStatus
    created_at: str
    updated_at: str
    result: SolveResult | None = None
    error: JobError | None = None


class HealthResponse(_Base):
    status: str
    service: str


class VersionResponse(_Base):
    service: str
    api_version: str
    solver_model_version: str
    ortools_version: str
    supported_schema_versions: list[str]
    supported_rule_types: list[str]
