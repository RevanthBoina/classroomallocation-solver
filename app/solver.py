"""The single joint CP-SAT model: build, solve, decode.

This module contains no HTTP, authentication, job-state or database code. It
takes a validated :class:`~app.schemas.SolveRequest` and returns a typed
:class:`~app.schemas.SolveResult`.

Model shape
-----------
One Boolean variable per (session, candidate window, eligible room). A window is
a contiguous run of periods on one day whose combined length equals the session
duration, so contiguity and exact duration hold by construction. Room
eligibility (capacity, type, equipment), unavailability and fixed reservations
are pruned by construction too. Everything that depends on more than one
decision - room, faculty and student-group non-overlap, hard rules, soft
penalties - is decided jointly by CP-SAT.

CP-SAT is the only allocator: there is no greedy, random, round-robin or
first-fit fallback. ``INFEASIBLE`` and ``UNKNOWN`` are honest outcomes and never
carry a partial timetable.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

from ortools.sat.python import cp_model

from app.schemas import (
    Assignment,
    Constraint,
    Diagnostics,
    PenaltyBreakdownEntry,
    Room,
    Session,
    SolveRequest,
    SolveResult,
    SolverMetadata,
    TimeSlot,
)

MODEL_VERSION = "1.0.0"

# Guard for the optional travel rule. Exceeding it disables only that soft rule
# and records a diagnostic; hard feasibility is never affected.
MAX_TRAVEL_TABLE_ENTRIES = 200_000


@dataclass(frozen=True)
class _Window:
    """A contiguous run of periods on one day."""

    slot_ids: tuple[str, ...]
    day_id: str
    start_minute: int
    end_minute: int

    @property
    def start_slot_id(self) -> str:
        return self.slot_ids[0]


@dataclass(frozen=True)
class _Candidate:
    """One feasible (window, room) placement of a session."""

    session_index: int
    window: _Window
    room_id: str


class _Index:
    """Lookup tables and the slot-overlap closure for one problem."""

    def __init__(self, problem: SolveRequest) -> None:
        self.problem = problem
        self.sessions: list[Session] = list(problem.sessions)
        self.rooms: dict[str, Room] = {room.id: room for room in problem.rooms}

        by_day: dict[str, list[TimeSlot]] = defaultdict(list)
        for slot in problem.time_slots:
            by_day[slot.day_id].append(slot)
        self.slots_by_day: dict[str, tuple[TimeSlot, ...]] = {
            day: tuple(sorted(slots, key=lambda s: (s.start_minute, s.end_minute, s.id)))
            for day, slots in by_day.items()
        }
        order = {slot.day_id: slot.day_order for slot in problem.time_slots}
        self.day_ids: tuple[str, ...] = tuple(
            sorted(self.slots_by_day, key=lambda day: (order[day], day))
        )

        # Two periods conflict when their minute ranges overlap on the same day.
        self.conflicts: dict[str, frozenset[str]] = {}
        for slots in self.slots_by_day.values():
            for slot in slots:
                self.conflicts[slot.id] = frozenset(
                    other.id
                    for other in slots
                    if other.start_minute < slot.end_minute and slot.start_minute < other.end_minute
                )

        self.room_unavailable = self._closure(
            {room.id: room.unavailable_slot_ids for room in problem.rooms}
        )
        self.faculty_unavailable = self._closure(
            {member.id: member.unavailable_slot_ids for member in problem.faculty}
        )
        self.group_unavailable = self._closure(
            {group.id: group.unavailable_slot_ids for group in problem.student_groups}
        )

        self.room_blocked: dict[str, frozenset[str]] = {}
        self.faculty_blocked: dict[str, frozenset[str]] = {}
        self.group_blocked: dict[str, frozenset[str]] = {}
        self.reservation_conflicts: list[str] = []
        self._index_reservations()

        location_ids = sorted({room.location_id for room in problem.rooms if room.location_id})
        self.location_index = {location: position + 1 for position, location in enumerate(location_ids)}
        self.travel: dict[tuple[str, str], int] = {
            (cost.from_location_id, cost.to_location_id): cost.cost for cost in problem.travel_costs
        }

    def _closure(self, unavailable: dict[str, list[str]]) -> dict[str, frozenset[str]]:
        return {
            key: frozenset().union(*(self.conflicts[slot_id] for slot_id in slot_ids))
            if slot_ids
            else frozenset()
            for key, slot_ids in unavailable.items()
        }

    def _index_reservations(self) -> None:
        slots_by_resource: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        room_blocked: dict[str, set[str]] = defaultdict(set)
        faculty_blocked: dict[str, set[str]] = defaultdict(set)
        group_blocked: dict[str, set[str]] = defaultdict(set)

        for reservation in self.problem.fixed_reservations:
            blocked = frozenset().union(
                *(self.conflicts[slot_id] for slot_id in reservation.time_slot_ids)
            )
            resources = [
                ("room", reservation.room_id, room_blocked),
                *(
                    ("faculty", faculty_id, faculty_blocked)
                    for faculty_id in reservation.faculty_ids
                ),
                *(
                    ("student group", group_id, group_blocked)
                    for group_id in reservation.student_group_ids
                ),
            ]
            for kind, resource_id, target in resources:
                target[resource_id].update(blocked)
                for slot_id in blocked:
                    slots_by_resource[(kind, resource_id, slot_id)].add(reservation.id)

        self.room_blocked = {key: frozenset(value) for key, value in room_blocked.items()}
        self.faculty_blocked = {key: frozenset(value) for key, value in faculty_blocked.items()}
        self.group_blocked = {key: frozenset(value) for key, value in group_blocked.items()}

        for (kind, resource_id, slot_id), reservation_ids in sorted(slots_by_resource.items()):
            if len(reservation_ids) > 1:
                self.reservation_conflicts.append(
                    f"fixed reservations {', '.join(sorted(reservation_ids))} overlap on "
                    f"{kind} '{resource_id}' at slot '{slot_id}'; they cannot both be honoured"
                )


class _ModelBuilder:
    """Builds the joint model for one problem."""

    def __init__(self, index: _Index, candidates: list[_Candidate]) -> None:
        self.index = index
        self.problem = index.problem
        self.sessions = index.sessions
        self.candidates = candidates
        self.model = cp_model.CpModel()
        self.issues: list[str] = []
        self.notes: list[str] = []
        self.soft_terms: list[tuple[Constraint, cp_model.IntVar]] = []
        self.x: list[cp_model.IntVar] = [
            self.model.NewBoolVar(f"place_{position}") for position in range(len(candidates))
        ]

        self.by_session: dict[int, list[int]] = defaultdict(list)
        self.by_session_room: dict[tuple[int, str], list[int]] = defaultdict(list)
        self.by_session_day: dict[tuple[int, str], list[int]] = defaultdict(list)
        self.by_room_slot: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.by_faculty_slot: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.by_group_slot: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.sessions_with_faculty: dict[str, list[int]] = defaultdict(list)
        self.sessions_with_group: dict[str, list[int]] = defaultdict(list)
        self.location_of: dict[int, int] = {}

        conflict_cache: dict[tuple[str, ...], frozenset[str]] = {}
        for position, candidate in enumerate(candidates):
            session = self.sessions[candidate.session_index]
            self.by_session[candidate.session_index].append(position)
            self.by_session_room[(candidate.session_index, candidate.room_id)].append(position)
            self.by_session_day[(candidate.session_index, candidate.window.day_id)].append(position)
            location = self.index.location_index.get(
                self.index.rooms[candidate.room_id].location_id or ""
            )
            if location is not None:
                self.location_of[position] = location

            occupied = conflict_cache.setdefault(
                candidate.window.slot_ids,
                frozenset().union(
                    *(index.conflicts[slot_id] for slot_id in candidate.window.slot_ids)
                ),
            )
            for slot_id in occupied:
                self.by_room_slot[(candidate.room_id, slot_id)].append(position)
                for faculty_id in session.faculty_ids:
                    self.by_faculty_slot[(faculty_id, slot_id)].append(position)
                for group_id in session.student_group_ids:
                    self.by_group_slot[(group_id, slot_id)].append(position)
            for faculty_id in session.faculty_ids:
                self.sessions_with_faculty[faculty_id].append(candidate.session_index)
            for group_id in session.student_group_ids:
                self.sessions_with_group[group_id].append(candidate.session_index)

        for values in self.sessions_with_faculty.values():
            values[:] = sorted(set(values))
        for values in self.sessions_with_group.values():
            values[:] = sorted(set(values))

    # -- shared primitives -------------------------------------------------

    def _terms(self, positions) -> list[cp_model.IntVar]:
        return [self.x[position] for position in positions]

    def _force_one(self, positions: list[int], origin: str, session: Session) -> None:
        if not positions:
            self.model.AddBoolOr([])
            self.issues.append(f"{origin} leaves session '{session.id}' with no allowed placement")
        else:
            self.model.Add(sum(self._terms(positions)) == 1)

    def _scope_session_indices(self, rule: Constraint) -> list[int]:
        scope = rule.scope
        if scope is None:
            return list(range(len(self.sessions)))
        session_ids = set(scope.session_ids)
        series_ids = set(scope.series_ids)
        course_ids = set(scope.course_ids)
        session_types = set(scope.session_types)
        if not (session_ids or series_ids or course_ids or session_types):
            return list(range(len(self.sessions)))
        return [
            position
            for position, session in enumerate(self.sessions)
            if session.id in session_ids
            or (session.series_id is not None and session.series_id in series_ids)
            or session.course_id in course_ids
            or session.session_type in session_types
        ]

    # -- model -------------------------------------------------------------

    def build(self) -> None:
        self._assign_every_session()
        self._prevent_overlaps()
        for rule in self.problem.constraints:
            if rule.classification == "hard":
                self._apply_hard_rule(rule)
            else:
                self._apply_soft_rule(rule)
        if self.soft_terms:
            self.model.Minimize(
                sum(rule.weight * penalty for rule, penalty in self.soft_terms)  # type: ignore[operator]
            )

    def _assign_every_session(self) -> None:
        for position in range(len(self.sessions)):
            self.model.Add(sum(self._terms(self.by_session[position])) == 1)

    def _prevent_overlaps(self) -> None:
        for table in (self.by_room_slot, self.by_faculty_slot, self.by_group_slot):
            for positions in table.values():
                if len(positions) > 1:
                    self.model.Add(sum(self._terms(positions)) <= 1)

    # -- hard rules --------------------------------------------------------

    def _apply_hard_rule(self, rule: Constraint) -> None:
        scoped = self._scope_session_indices(rule)
        if rule.type == "session_room_restriction":
            allowed = set(rule.parameters["room_ids"])
            for position in scoped:
                self._force_one(
                    [
                        item
                        for item in self.by_session[position]
                        if self.candidates[item].room_id in allowed
                    ],
                    f"hard rule '{rule.id}' (room restriction)",
                    self.sessions[position],
                )
        elif rule.type == "session_start_slot_restriction":
            allowed = set(rule.parameters["slot_ids"])
            for position in scoped:
                self._force_one(
                    [
                        item
                        for item in self.by_session[position]
                        if self.candidates[item].window.start_slot_id in allowed
                    ],
                    f"hard rule '{rule.id}' (start-slot restriction)",
                    self.sessions[position],
                )
        elif rule.type == "session_day_restriction":
            allowed = set(rule.parameters["day_ids"])
            for position in scoped:
                self._force_one(
                    [
                        item
                        for item in self.by_session[position]
                        if self.candidates[item].window.day_id in allowed
                    ],
                    f"hard rule '{rule.id}' (day restriction)",
                    self.sessions[position],
                )
        elif rule.type in ("faculty_max_sessions_per_day", "student_group_max_sessions_per_day"):
            self._apply_resource_cap(rule, scoped)
        elif rule.type == "series_same_room":
            self._apply_series_room_rule(rule, scoped, hard=True)
        else:  # pragma: no cover - schema rejects unknown types first
            raise ValueError(f"unsupported hard rule type {rule.type!r}")

    def _apply_resource_cap(self, rule: Constraint, scoped: list[int]) -> None:
        kind = "faculty" if rule.type == "faculty_max_sessions_per_day" else "student_group"
        collection = getattr(rule.scope, f"{kind}_ids") if rule.scope is not None else []
        members = collection or sorted(
            self.sessions_with_faculty if kind == "faculty" else self.sessions_with_group
        )
        session_map = self.sessions_with_faculty if kind == "faculty" else self.sessions_with_group
        limit = rule.parameters["max_sessions"]
        scoped_set = set(scoped)
        for member in members:
            positions = [index for index in session_map.get(member, []) if index in scoped_set]
            for day in self.index.day_ids:
                per_day = [
                    sum(self._terms(self.by_session_day[(index, day)]))
                    for index in positions
                    if self.by_session_day.get((index, day))
                ]
                if len(per_day) > limit:
                    self.model.Add(sum(per_day) <= limit)

    def _apply_series_room_rule(self, rule: Constraint, scoped: list[int], *, hard: bool) -> None:
        series: dict[str, list[int]] = defaultdict(list)
        for position in scoped:
            series_id = self.sessions[position].series_id
            if series_id is not None:
                series[series_id].append(position)

        distinct_terms: list[cp_model.IntVar] = []
        upper_bound = 0
        honoured_series = 0
        for series_id in sorted(series):
            positions = series[series_id]
            if len(positions) < 2:
                continue
            rooms = sorted(
                {
                    self.candidates[item].room_id
                    for position in positions
                    for item in self.by_session[position]
                }
            )
            used: list[cp_model.IntVar] = []
            for room_id in rooms:
                terms_by_session = [
                    self.by_session_room.get((position, room_id), []) for position in positions
                ]
                if not any(terms_by_session):
                    continue
                expressions = [sum(self._terms(terms)) for terms in terms_by_session]
                flag = self.model.NewBoolVar(f"series_{series_id}_room_{len(used)}")
                self.model.AddMaxEquality(flag, expressions)  # type: ignore[arg-type]
                used.append(flag)
            if hard and used:
                self.model.Add(sum(used) <= 1)
            elif used:
                # One extra distinct room means one extra violation for this series.
                distinct_terms.extend(used)
                honoured_series += 1
                upper_bound += len(used) - 1

        if hard:
            return
        penalty = self.model.NewIntVar(0, max(upper_bound, 0), f"penalty_series_{rule.id}")
        if distinct_terms:
            self.model.Add(penalty == sum(distinct_terms) - honoured_series)
        else:
            self.model.Add(penalty == 0)
        self.soft_terms.append((rule, penalty))

    # -- soft rules --------------------------------------------------------

    def _apply_soft_rule(self, rule: Constraint) -> None:
        scoped = self._scope_session_indices(rule)
        if rule.type in ("session_room_restriction", "session_start_slot_restriction"):
            by_room = rule.type == "session_room_restriction"
            allowed = set(rule.parameters["room_ids" if by_room else "slot_ids"])
            satisfied: list[cp_model.IntVar] = []
            for position in scoped:
                for item in self.by_session[position]:
                    candidate = self.candidates[item]
                    matches = (
                        candidate.room_id in allowed
                        if by_room
                        else candidate.window.start_slot_id in allowed
                    )
                    if matches:
                        satisfied.append(self.x[item])
            penalty = self.model.NewIntVar(0, len(scoped), f"penalty_{rule.id}")
            self.model.Add(penalty == len(scoped) - sum(satisfied))
            self.soft_terms.append((rule, penalty))
        elif rule.type == "series_same_room":
            self._apply_series_room_rule(rule, scoped, hard=False)
        elif rule.type == "room_capacity_waste":
            weighted: list[cp_model.LinearExpr] = []
            upper_bound = 0
            for position in scoped:
                needed = self.sessions[position].room_requirements.minimum_capacity
                for item in self.by_session[position]:
                    waste = max(self.index.rooms[self.candidates[item].room_id].capacity - needed, 0)
                    if waste:
                        weighted.append(waste * self.x[item])
                        upper_bound += waste
            penalty = self.model.NewIntVar(0, upper_bound, f"penalty_{rule.id}")
            self.model.Add(penalty == sum(weighted) if weighted else penalty == 0)
            self.soft_terms.append((rule, penalty))
        elif rule.type == "travel_minimization":
            penalty = self._travel_penalty(rule, scoped)
            if penalty is not None:
                self.soft_terms.append((rule, penalty))
        else:  # pragma: no cover - schema rejects unknown types first
            raise ValueError(f"unsupported soft rule type {rule.type!r}")

    def _travel_penalty(self, rule: Constraint, scoped: list[int]) -> cp_model.IntVar | None:
        if not self.problem.travel_costs or not self.index.location_index:
            self.notes.append(
                f"soft rule '{rule.id}' (travel_minimization) has no effect: no travel_costs "
                "or room location_id values were supplied"
            )
            return None

        # Travel is charged for student-group movement between consecutive periods on
        # the same day. Charging every participant as well would multiply one walk by
        # the number of faculty members present, which no policy weight can express.
        scoped_set = set(scoped)
        members = sorted({g for position in scoped for g in self.sessions[position].student_group_ids})

        boundaries: list[tuple[list[int], list[int]]] = []
        for member in members:
            for day in self.index.day_ids:
                slots = self.index.slots_by_day[day]
                for left, right in zip(slots, slots[1:]):
                    first = [
                        position
                        for position in self.by_group_slot.get((member, left.id), ())
                        if position in self.location_of
                        and self.candidates[position].session_index in scoped_set
                    ]
                    second = [
                        position
                        for position in self.by_group_slot.get((member, right.id), ())
                        if position in self.location_of
                        and self.candidates[position].session_index in scoped_set
                    ]
                    if first and second:
                        boundaries.append((first, second))

        estimated = 0
        for first, second in boundaries:
            left_values = {0} | {self.location_of[position] for position in first}
            right_values = {0} | {self.location_of[position] for position in second}
            estimated += 4 * len(left_values) * len(right_values)
        if estimated > MAX_TRAVEL_TABLE_ENTRIES:
            self.notes.append(
                f"soft rule '{rule.id}' (travel_minimization) was not applied: its transition "
                f"tables would need {estimated} entries (limit {MAX_TRAVEL_TABLE_ENTRIES})"
            )
            return None

        location_count = len(self.index.location_index)
        max_cost = max(self.index.travel.values(), default=0)
        boundary_penalties: list[cp_model.IntVar] = []
        for number, (first, second) in enumerate(boundaries):
            left_values = sorted({0} | {self.location_of[position] for position in first})
            right_values = sorted({0} | {self.location_of[position] for position in second})

            busy_left = self.model.NewBoolVar(f"busy_left_{number}")
            busy_right = self.model.NewBoolVar(f"busy_right_{number}")
            self.model.Add(busy_left == sum(self._terms(first)))
            self.model.Add(busy_right == sum(self._terms(second)))

            loc_left = self.model.NewIntVar(0, location_count, f"loc_left_{number}")
            loc_right = self.model.NewIntVar(0, location_count, f"loc_right_{number}")
            self.model.Add(
                loc_left == sum(self.location_of[position] * self.x[position] for position in first)
            )
            self.model.Add(
                loc_right == sum(self.location_of[position] * self.x[position] for position in second)
            )
            self.model.AddAllowedAssignments([loc_left], [[value] for value in left_values])
            self.model.AddAllowedAssignments([loc_right], [[value] for value in right_values])

            penalty = self.model.NewIntVar(0, max_cost, f"travel_{number}")
            tuples: list[list[int]] = []
            for left_busy in (0, 1):
                for right_busy in (0, 1):
                    for left_value in left_values:
                        for right_value in right_values:
                            cost = 0
                            if left_busy and right_busy:
                                from_name = next(
                                    (
                                        name
                                        for name, index in self.index.location_index.items()
                                        if index == left_value
                                    ),
                                    "",
                                )
                                to_name = next(
                                    (
                                        name
                                        for name, index in self.index.location_index.items()
                                        if index == right_value
                                    ),
                                    "",
                                )
                                cost = self.index.travel.get((from_name, to_name), 0)
                            tuples.append([left_busy, left_value, right_busy, right_value, cost])
            self.model.AddAllowedAssignments(
                [busy_left, loc_left, busy_right, loc_right, penalty], tuples
            )
            boundary_penalties.append(penalty)

        total = self.model.NewIntVar(
            0, max_cost * len(boundary_penalties), f"penalty_travel_{rule.id}"
        )
        self.model.Add(total == sum(boundary_penalties) if boundary_penalties else total == 0)
        return total


def _build_windows(index: _Index) -> dict[int, list[_Window]]:
    """Contiguous windows on one day whose combined length equals the duration."""
    windows: dict[int, list[_Window]] = defaultdict(list)
    for position, session in enumerate(index.sessions):
        allowed_starts = set(session.allowed_start_slot_ids)
        for day, slots in index.slots_by_day.items():
            for start, slot in enumerate(slots):
                if allowed_starts and slot.id not in allowed_starts:
                    continue
                total = 0
                chosen: list[TimeSlot] = []
                for candidate_slot in slots[start:]:
                    if chosen and candidate_slot.start_minute != chosen[-1].end_minute:
                        break
                    length = candidate_slot.end_minute - candidate_slot.start_minute
                    if total + length > session.duration_minutes:
                        break
                    chosen.append(candidate_slot)
                    total += length
                    if total == session.duration_minutes:
                        windows[position].append(
                            _Window(
                                slot_ids=tuple(item.id for item in chosen),
                                day_id=day,
                                start_minute=chosen[0].start_minute,
                                end_minute=chosen[-1].end_minute,
                            )
                        )
                        break
    return windows


def _room_eligible(room: Room, session: Session) -> bool:
    requirements = session.room_requirements
    if room.capacity < requirements.minimum_capacity:
        return False
    if requirements.allowed_room_types and room.room_type not in requirements.allowed_room_types:
        return False
    if requirements.required_equipment and not set(requirements.required_equipment) <= set(
        room.equipment
    ):
        return False
    return True


def _build_candidates(index: _Index, windows: dict[int, list[_Window]]) -> list[_Candidate]:
    """Prune (session, window, room) triples that can never be feasible."""
    conflict_cache: dict[tuple[str, ...], frozenset[str]] = {}
    candidates: list[_Candidate] = []
    for position, session in enumerate(index.sessions):
        faculty_unavailable = [
            index.faculty_unavailable.get(faculty_id, frozenset()) for faculty_id in session.faculty_ids
        ]
        group_unavailable = [
            index.group_unavailable.get(group_id, frozenset())
            for group_id in session.student_group_ids
        ]
        faculty_blocked = [
            index.faculty_blocked.get(faculty_id, frozenset()) for faculty_id in session.faculty_ids
        ]
        group_blocked = [
            index.group_blocked.get(group_id, frozenset()) for group_id in session.student_group_ids
        ]
        eligible_rooms = [room for room in index.problem.rooms if _room_eligible(room, session)]
        for window in windows.get(position, []):
            occupied = conflict_cache.setdefault(
                window.slot_ids,
                frozenset().union(
                    *(index.conflicts[slot_id] for slot_id in window.slot_ids)
                ),
            )
            if any(occupied & blocked for blocked in faculty_unavailable + group_unavailable):
                continue
            if any(occupied & blocked for blocked in faculty_blocked + group_blocked):
                continue
            for room in eligible_rooms:
                if occupied & index.room_unavailable.get(room.id, frozenset()):
                    continue
                if occupied & index.room_blocked.get(room.id, frozenset()):
                    continue
                candidates.append(_Candidate(position, window, room.id))
    return candidates


def _presolve_issues(
    index: _Index, windows: dict[int, list[_Window]], candidates: list[_Candidate]
) -> list[str]:
    """Problems that are impossible before CP-SAT runs."""
    issues = list(index.reservation_conflicts)
    placed = defaultdict(int)
    for candidate in candidates:
        placed[candidate.session_index] += 1

    for position, session in enumerate(index.sessions):
        if placed[position]:
            continue
        if not windows.get(position):
            suffix = (
                f" starting at one of {sorted(session.allowed_start_slot_ids)}"
                if session.allowed_start_slot_ids
                else ""
            )
            issues.append(
                f"session '{session.id}': no contiguous run of time slots on a single day has "
                f"exactly {session.duration_minutes} minutes{suffix}"
            )
            continue
        if not any(_room_eligible(room, session) for room in index.problem.rooms):
            requirements = session.room_requirements
            issues.append(
                f"session '{session.id}': no room satisfies capacity "
                f"{requirements.minimum_capacity}, types {requirements.allowed_room_types or 'any'} "
                f"and equipment {requirements.required_equipment or 'none'}"
            )
        else:
            issues.append(
                f"session '{session.id}': every eligible room/window combination is blocked by "
                "unavailability or by a fixed reservation"
            )
    return issues


def solve(
    problem: SolveRequest,
    *,
    time_limit_seconds: float = 60.0,
    random_seed: int = 0,
    num_search_workers: int = 1,
) -> SolveResult:
    """Build, solve and decode the single joint CP-SAT model."""
    started = time.perf_counter()
    index = _Index(problem)
    windows = _build_windows(index)
    candidates = _build_candidates(index, windows)
    issues = _presolve_issues(index, windows, candidates)

    if issues:
        return _result(
            index,
            status="INFEASIBLE",
            assignments=[],
            objective=None,
            breakdown=[],
            issues=issues,
            presolved=True,
            started=started,
            num_candidates=len(candidates),
            num_variables=0,
            num_constraints=0,
            solver=None,
        )

    builder = _ModelBuilder(index, candidates)
    builder.build()
    model = builder.model

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = num_search_workers
    solver.parameters.random_seed = random_seed
    status_name = solver.StatusName(solver.Solve(model)).upper()

    issues.extend(builder.issues)
    issues.extend(builder.notes)

    assignments: list[Assignment] = []
    breakdown: list[PenaltyBreakdownEntry] = []
    objective: int | None = None

    if status_name in ("OPTIMAL", "FEASIBLE"):
        objective = int(round(solver.ObjectiveValue())) if builder.soft_terms else 0
        assignments = _decode(problem, candidates, builder.by_session, builder.x, solver)
        breakdown = [
            PenaltyBreakdownEntry(
                rule_id=rule.id,
                rule_type=rule.type,
                category_id=rule.category_id,
                weight=int(rule.weight or 0),
                violations=int(solver.Value(penalty)),
                weighted_penalty=int(rule.weight or 0) * int(solver.Value(penalty)),
            )
            for rule, penalty in builder.soft_terms
        ]
        if len(assignments) != len(problem.sessions):
            issues.append(
                "the solver returned a solution that does not place every session exactly once; "
                "the assignment set was discarded"
            )
            assignments = []
            breakdown = []
            objective = None
            status_name = "UNKNOWN"

    return _result(
        index,
        status=status_name,
        assignments=assignments,
        objective=objective,
        breakdown=breakdown,
        issues=issues,
        presolved=False,
        started=started,
        num_candidates=len(candidates),
        num_variables=len(model.Proto().variables),
        num_constraints=len(model.Proto().constraints),
        solver=solver,
    )


def _decode(
    problem: SolveRequest,
    candidates: list[_Candidate],
    by_session: dict[int, list[int]],
    variables: list[cp_model.IntVar],
    solver: cp_model.CpSolver,
) -> list[Assignment]:
    assignments: list[Assignment] = []
    for position, session in enumerate(problem.sessions):
        for candidate_position in by_session[position]:
            if solver.Value(variables[candidate_position]):
                candidate = candidates[candidate_position]
                assignments.append(
                    Assignment(
                        session_id=session.id,
                        room_id=candidate.room_id,
                        time_slot_ids=list(candidate.window.slot_ids),
                        day_id=candidate.window.day_id,
                        start_minute=candidate.window.start_minute,
                        end_minute=candidate.window.end_minute,
                        faculty_ids=list(session.faculty_ids),
                        student_group_ids=list(session.student_group_ids),
                    )
                )
                break
    return assignments


def _result(
    index: _Index,
    *,
    status: str,
    assignments: list[Assignment],
    objective: int | None,
    breakdown: list[PenaltyBreakdownEntry],
    issues: list[str],
    presolved: bool,
    started: float,
    num_candidates: int,
    num_variables: int,
    num_constraints: int,
    solver: cp_model.CpSolver | None,
) -> SolveResult:
    return SolveResult(
        status=status,  # type: ignore[arg-type]
        assignments=assignments,
        objective_value=objective,
        penalty_breakdown=breakdown,
        diagnostics=Diagnostics(
            solver_status=status,
            presolved_infeasible=presolved,
            issues=issues,
        ),
        solver_metadata=SolverMetadata(
            model_version=MODEL_VERSION,
            solver_status=status,
            elapsed_seconds=round(time.perf_counter() - started, 4),
            num_sessions=len(index.sessions),
            num_candidates=num_candidates,
            num_variables=num_variables,
            num_constraints=num_constraints,
            branches=solver.NumBranches() if solver is not None else None,
            conflicts=solver.NumConflicts() if solver is not None else None,
            wall_time_seconds=round(solver.WallTime(), 4) if solver is not None else None,
        ),
    )
