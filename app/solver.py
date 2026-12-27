"""The single joint CP-SAT model: build, solve, decode.

This module contains no HTTP, authentication, job-state or database code. It
takes a validated :class:`~app.schemas.SolveRequest` and returns a typed
:class:`~app.schemas.SolveResult`.

Model shape
-----------
One Boolean variable per (session, candidate window, eligible room). A window is
a contiguous run of periods on one day whose combined length equals the session
duration, so contiguity and exact duration hold by construction. Room capacity
(from authoritative enrollment), room type, equipment, unavailability and fixed
reservations are pruned by construction too.

Everything that depends on more than one decision is decided jointly by CP-SAT:

* room, faculty and **student-cohort** non-overlap. Cohorts are atomic student
  sets derived from ``student_ids``, so partially overlapping elective cohorts
  conflict exactly instead of only when they share a group id;
* all hard rules, as genuine constraints;
* all soft rules, as measured integer penalties grouped into lexicographic tiers
  (tier 0 optimised first, then tier 1 with tier 0 frozen, and so on);
* travel: per student group and day, the model tracks the location of the
  previous class across free periods, charges the supplied travel cost and, when
  the hard travel-time rule is enabled, enforces the supplied travel minutes.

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
    RULE_CLASSIFICATIONS,
    SolverMetadata,
    TierObjective,
    TimeSlot,
)

MODEL_VERSION = "2.0.0"

# Size guards for the optional travel machinery. Exceeding a guard is reported:
# a soft objective is marked as not applied (never silently "optimised"), and a
# hard travel-feasibility rule makes the result UNKNOWN because it cannot be
# verified.
MAX_TRAVEL_TABLE_ENTRIES = 200_000
MAX_TRAVEL_BLOCKS = 5_000

# Above this model size the LP relaxation costs more than it saves on a one-vCPU
# deployment: CP-SAT's plain search finds and improves solutions faster. Small and
# medium models keep the default linearization because it proves optimality sooner.
LARGE_MODEL_VARIABLES = 20_000

# Default ceiling on (session, window, room) placements. Every candidate becomes a
# boolean, so this is the main memory lever of the service: a request that would
# exceed it is refused with an explicit UNKNOWN result instead of exhausting the
# instance. ``SOLVER_MAX_CANDIDATES`` overrides it.
MAX_CANDIDATES = 1_500_000

# CP-SAT status names that the API is allowed to report verbatim.
CP_STATUS_NAMES = frozenset({"OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN", "MODEL_INVALID"})


class CandidateLimitExceeded(RuntimeError):
    """The problem needs more placements than this deployment may build."""

    def __init__(self, limit: int) -> None:
        super().__init__(f"more than {limit} candidate placements")
        self.limit = limit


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


@dataclass(frozen=True)
class _TravelSlot:
    slot_id: str
    busy: cp_model.IntVar
    transition: cp_model.IntVar
    cost: cp_model.IntVar
    feasibility: tuple[int, cp_model.IntVar, cp_model.IntVar] | None


@dataclass(frozen=True)
class _TravelBlock:
    group_id: str
    day_id: str
    slots: tuple[_TravelSlot, ...]


@dataclass
class _Snapshot:
    """A decoded solution, kept so a later stage can never lose it."""

    assignments: list[Assignment]
    penalties: dict[int, int]
    objective: int
    x_values: list[int]


class _Index:
    """Lookup tables, cohorts and the slot-overlap closure for one problem."""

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

        self._build_cohorts()
        self._build_unavailability()

        self.room_blocked: dict[str, frozenset[str]] = {}
        self.faculty_blocked: dict[str, frozenset[str]] = {}
        self.group_blocked: dict[str, frozenset[str]] = {}
        self.cohort_blocked: dict[str, frozenset[str]] = {}
        self.reservation_conflicts: list[str] = []
        self._index_reservations()

        location_ids = sorted({room.location_id for room in problem.rooms if room.location_id})
        self.location_index = {location: position + 1 for position, location in enumerate(location_ids)}
        self.travel_cost: dict[tuple[str, str], int] = {
            (cost.from_location_id, cost.to_location_id): cost.cost for cost in problem.travel_costs
        }
        self.travel_minutes: dict[tuple[str, str], int] = {
            (cost.from_location_id, cost.to_location_id): cost.minutes
            for cost in problem.travel_costs
        }
        self.max_travel_cost = max(self.travel_cost.values(), default=0)
        self.max_travel_minutes = max(self.travel_minutes.values(), default=0)

    # -- cohorts -----------------------------------------------------------

    def _build_cohorts(self) -> None:
        """Derive atomic student cohorts from authoritative membership.

        Two groups that share students produce a shared cohort, so their sessions
        conflict exactly. Groups without a membership list stay opaque cohorts
        keyed by group id, which keeps the previous behaviour intact.
        """
        signatures: dict[str, set[str]] = defaultdict(set)
        for group in self.problem.student_groups:
            for student in group.student_ids:
                signatures[student].add(group.id)

        student_counts: dict[frozenset[str], int] = defaultdict(int)
        for membership in signatures.values():
            student_counts[frozenset(membership)] += 1

        self.cohort_size: dict[str, int] = {}
        self.cohort_groups: dict[str, tuple[str, ...]] = {}
        group_cohorts: dict[str, list[str]] = {group.id: [] for group in self.problem.student_groups}
        for membership, count in sorted(student_counts.items(), key=lambda item: sorted(item[0])):
            key = "students:" + "|".join(sorted(membership))
            self.cohort_size[key] = count
            self.cohort_groups[key] = tuple(sorted(membership))
            for group_id in membership:
                group_cohorts[group_id].append(key)

        for group in self.problem.student_groups:
            if not group.student_ids:
                key = f"group:{group.id}"
                self.cohort_size[key] = group.student_count
                self.cohort_groups[key] = (group.id,)
                group_cohorts[group.id].append(key)

        self.group_cohorts: dict[str, tuple[str, ...]] = {
            group_id: tuple(sorted(keys)) for group_id, keys in group_cohorts.items()
        }

        shared: dict[tuple[str, str], int] = defaultdict(int)
        for membership, count in student_counts.items():
            ids = sorted(membership)
            for position, first in enumerate(ids):
                for second in ids[position + 1 :]:
                    shared[(first, second)] += count
        self.cohort_overlaps: list[str] = [
            f"student groups '{first}' and '{second}' share {count} student(s); their sessions "
            "can never overlap in time"
            for (first, second), count in sorted(shared.items())
        ]

        self.session_cohorts: list[tuple[str, ...]] = []
        self.session_enrollment: list[int] = []
        self.session_required_capacity: list[int] = []
        for session in self.sessions:
            cohorts: set[str] = set()
            for group_id in session.student_group_ids:
                cohorts.update(self.group_cohorts.get(group_id, ()))
            ordered = tuple(sorted(cohorts))
            enrollment = sum(self.cohort_size[cohort] for cohort in ordered)
            self.session_cohorts.append(ordered)
            self.session_enrollment.append(enrollment)
            self.session_required_capacity.append(
                max(session.room_requirements.minimum_capacity, enrollment)
            )

    # -- availability ------------------------------------------------------

    def _build_unavailability(self) -> None:
        self.room_unavailable = self._closure(
            {room.id: room.unavailable_slot_ids for room in self.problem.rooms}
        )
        self.faculty_unavailable = self._closure(
            {member.id: member.unavailable_slot_ids for member in self.problem.faculty}
        )
        self.group_unavailable = self._closure(
            {group.id: group.unavailable_slot_ids for group in self.problem.student_groups}
        )
        self.cohort_unavailable: dict[str, frozenset[str]] = {}
        for cohort, groups in self.cohort_groups.items():
            blocked: frozenset[str] = frozenset()
            for group_id in groups:
                blocked = blocked | self.group_unavailable.get(group_id, frozenset())
            self.cohort_unavailable[cohort] = blocked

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
        self.cohort_blocked = {}
        for cohort, groups in self.cohort_groups.items():
            blocked: frozenset[str] = frozenset()
            for group_id in groups:
                blocked = blocked | self.group_blocked.get(group_id, frozenset())
            self.cohort_blocked[cohort] = blocked

        for (kind, resource_id, slot_id), reservation_ids in sorted(slots_by_resource.items()):
            if len(reservation_ids) > 1:
                self.reservation_conflicts.append(
                    f"fixed reservations {', '.join(sorted(reservation_ids))} overlap on "
                    f"{kind} '{resource_id}' at slot '{slot_id}'; they cannot both be honoured"
                )


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------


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


def _room_eligible(room: Room, session: Session, required_capacity: int) -> bool:
    if room.capacity < required_capacity:
        return False
    requirements = session.room_requirements
    if requirements.allowed_room_types and room.room_type not in requirements.allowed_room_types:
        return False
    if requirements.required_equipment and not set(requirements.required_equipment) <= set(
        room.equipment
    ):
        return False
    return True


def _build_candidates(
    index: _Index,
    windows: dict[int, list[_Window]],
    *,
    limit: int | None = None,
) -> list[_Candidate]:
    """Prune (session, window, room) triples that can never be feasible.

    ``limit`` stops the build once that many placements exist, so an oversized
    request fails fast instead of consuming the instance's memory.
    """
    conflict_cache: dict[tuple[str, ...], frozenset[str]] = {}
    candidates: list[_Candidate] = []
    for position, session in enumerate(index.sessions):
        required_capacity = index.session_required_capacity[position]
        unavailable = [
            index.faculty_unavailable.get(faculty_id, frozenset())
            for faculty_id in session.faculty_ids
        ] + [
            index.cohort_unavailable.get(cohort, frozenset())
            for cohort in index.session_cohorts[position]
        ]
        blocked = [
            index.faculty_blocked.get(faculty_id, frozenset())
            for faculty_id in session.faculty_ids
        ] + [
            index.cohort_blocked.get(cohort, frozenset())
            for cohort in index.session_cohorts[position]
        ]
        eligible_rooms = [
            room
            for room in index.problem.rooms
            if _room_eligible(room, session, required_capacity)
        ]
        for window in windows.get(position, []):
            occupied = conflict_cache.setdefault(
                window.slot_ids,
                frozenset().union(
                    *(index.conflicts[slot_id] for slot_id in window.slot_ids)
                ),
            )
            if any(occupied & slots for slots in unavailable + blocked):
                continue
            for room in eligible_rooms:
                if occupied & index.room_unavailable.get(room.id, frozenset()):
                    continue
                if occupied & index.room_blocked.get(room.id, frozenset()):
                    continue
                if limit is not None and len(candidates) >= limit:
                    raise CandidateLimitExceeded(limit)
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
        required = index.session_required_capacity[position]
        if not any(_room_eligible(room, session, required) for room in index.problem.rooms):
            requirements = session.room_requirements
            issues.append(
                f"session '{session.id}': no room satisfies capacity {required} "
                f"({index.session_enrollment[position]} enrolled students, declared minimum "
                f"{requirements.minimum_capacity}), types {requirements.allowed_room_types or 'any'} "
                f"and equipment {requirements.required_equipment or 'none'}"
            )
        else:
            issues.append(
                f"session '{session.id}': every eligible room/window combination is blocked by "
                "unavailability or by a fixed reservation"
            )
    return issues


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------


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
        self.skipped_soft: list[str] = []
        self.skipped_hard: list[str] = []
        self.x: list[cp_model.IntVar] = [
            self.model.NewBoolVar(f"place_{position}") for position in range(len(candidates))
        ]

        self.by_session: dict[int, list[int]] = defaultdict(list)
        self.by_session_room: dict[tuple[int, str], list[int]] = defaultdict(list)
        self.by_session_day: dict[tuple[int, str], list[int]] = defaultdict(list)
        self.by_session_room_day: dict[tuple[int, str, str], list[int]] = defaultdict(list)
        self.by_room_slot: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.by_faculty_slot: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.by_cohort_slot: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.by_group_slot: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.sessions_with_faculty: dict[str, list[int]] = defaultdict(list)
        self.sessions_with_group: dict[str, list[int]] = defaultdict(list)
        self.location_of: dict[int, int] = {}
        self.travel_blocks: dict[str, list[_TravelBlock]] = defaultdict(list)

        conflict_cache: dict[tuple[str, ...], frozenset[str]] = {}
        for position, candidate in enumerate(candidates):
            session = self.sessions[candidate.session_index]
            self.by_session[candidate.session_index].append(position)
            self.by_session_room[(candidate.session_index, candidate.room_id)].append(position)
            self.by_session_day[(candidate.session_index, candidate.window.day_id)].append(position)
            self.by_session_room_day[
                (candidate.session_index, candidate.window.day_id, candidate.room_id)
            ].append(position)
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
                for cohort in index.session_cohorts[candidate.session_index]:
                    self.by_cohort_slot[(cohort, slot_id)].append(position)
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

    def _expr(self, positions) -> cp_model.LinearExpr:
        return sum(self._terms(positions))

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

    def _record_soft(self, rule: Constraint, penalty: cp_model.IntVar) -> None:
        self.soft_terms.append((rule, penalty))

    # -- model -------------------------------------------------------------

    def build(self) -> None:
        self._assign_every_session()
        self._prevent_overlaps()
        self._prepare_travel()
        for rule in self.problem.constraints:
            if rule.classification == "hard":
                HARD_RULE_BUILDERS[rule.type](self, rule)
            else:
                SOFT_RULE_BUILDERS[rule.type](self, rule)

    def _assign_every_session(self) -> None:
        for position in range(len(self.sessions)):
            self.model.Add(sum(self._terms(self.by_session[position])) == 1)

    def _prevent_overlaps(self) -> None:
        for table in (self.by_room_slot, self.by_faculty_slot, self.by_cohort_slot):
            for positions in table.values():
                if len(positions) > 1:
                    self.model.Add(sum(self._terms(positions)) <= 1)

    # -- travel ------------------------------------------------------------

    def _prepare_travel(self) -> None:
        """Build the per-(group, day) travel blocks once, for every travel rule."""
        travel_rules = [
            rule
            for rule in self.problem.constraints
            if rule.type in ("travel_minimization", "travel_time_feasibility")
        ]
        if not travel_rules:
            return

        groups: set[str] = set()
        for rule in travel_rules:
            groups |= self.travel_scope_groups(rule)

        plan, entries = self._travel_plan(groups)
        if entries > MAX_TRAVEL_TABLE_ENTRIES or len(plan) * len(self.index.day_ids) > MAX_TRAVEL_BLOCKS:
            reason = (
                f"travel model needs {entries} transition entries / {len(plan)} groups, above the "
                f"guard ({MAX_TRAVEL_TABLE_ENTRIES} entries, {MAX_TRAVEL_BLOCKS} blocks)"
            )
            for rule in travel_rules:
                if rule.classification == "soft":
                    self.skipped_soft.append(f"soft rule '{rule.id}' ({rule.type}): {reason}")
                else:
                    self.skipped_hard.append(f"hard rule '{rule.id}' ({rule.type}): {reason}")
            return

        feasibility_groups: set[str] = set()
        for rule in travel_rules:
            if rule.type == "travel_time_feasibility":
                feasibility_groups |= self.travel_scope_groups(rule)

        for group_id, days in sorted(plan.items()):
            for day_id, slots in days.items():
                self.travel_blocks[group_id].append(
                    self._travel_block(group_id, day_id, slots, group_id in feasibility_groups)
                )

    def travel_scope_groups(self, rule: Constraint) -> set[str]:
        scoped = self._scope_session_indices(rule)
        groups = {
            group
            for position in scoped
            for group in self.sessions[position].student_group_ids
        }
        if rule.scope is not None and rule.scope.student_group_ids:
            groups &= set(rule.scope.student_group_ids)
        return groups

    def _travel_plan(
        self, groups: set[str]
    ) -> tuple[dict[str, dict[str, list[tuple[TimeSlot, list[int]]]]], int]:
        """Reachable locations only for the slots a group can actually occupy.

        Idle periods carry no information for a student group: a transition is
        always between two consecutive *classes*, and the gap between them is
        measured from the carried end time, so the chain can skip every slot where
        the group has no candidate placement. Days that can hold at most one class
        need no transition model at all.
        """
        plan: dict[str, dict[str, list[tuple[TimeSlot, list[int]]]]] = {}
        entries = 0
        for group_id in sorted(groups):
            positions = self.sessions_with_group.get(group_id, [])
            if len(positions) < 2:
                continue
            days: dict[str, list[tuple[TimeSlot, list[int]]]] = {}
            for day in self.index.day_ids:
                slots = self.index.slots_by_day[day]
                if len(slots) < 2:
                    continue
                per_slot: list[tuple[TimeSlot, list[int]]] = []
                sessions_today: set[int] = set()
                for slot in slots:
                    occupancies = [
                        item
                        for item in self.by_group_slot.get((group_id, slot.id), ())
                        if item in self.location_of
                    ]
                    if not occupancies:
                        continue
                    for item in occupancies:
                        sessions_today.add(self.candidates[item].session_index)
                    per_slot.append(
                        (slot, sorted({0} | {self.location_of[item] for item in occupancies}))
                    )
                if len(per_slot) < 2 or len(sessions_today) < 2:
                    continue
                for number in range(1, len(per_slot)):
                    entries += (len(self.index.location_index) + 1) * len(per_slot[number][1])
                days[day] = per_slot
            if days:
                plan[group_id] = days
        return plan, entries

    def _travel_block(
        self,
        group_id: str,
        day_id: str,
        slots: list[tuple[TimeSlot, list[int]]],
        with_feasibility: bool,
    ) -> _TravelBlock:
        """One student group's timeline over the slots that can matter on one day.

        The busy/location/cost machinery is always built because the cost
        objective needs it. Travel-time data is only built when a hard
        feasibility rule needs it, which keeps the model small otherwise.
        """
        location_count = len(self.index.location_index)
        source_values = list(range(location_count + 1))
        records: list[_TravelSlot] = []
        previous_busy: cp_model.IntVar | None = None
        previous_location: cp_model.IntVar | None = None
        previous_end: cp_model.IntVar | None = None

        for slot, values in slots:
            occupancies = [
                item
                for item in self.by_group_slot.get((group_id, slot.id), ())
                if item in self.location_of
            ]
            busy = self.model.NewBoolVar(f"travel_busy_{group_id}_{slot.id}")
            self.model.Add(busy == self._expr(occupancies))
            location = self.model.NewIntVarFromDomain(
                cp_model.Domain.FromValues(values), f"travel_loc_{group_id}_{slot.id}"
            )
            self.model.Add(
                location == sum(self.location_of[item] * self.x[item] for item in occupancies)
            )

            transition = self.model.NewBoolVar(f"travel_move_{group_id}_{slot.id}")
            cost = self.model.NewIntVar(
                0, self.index.max_travel_cost, f"travel_cost_{group_id}_{slot.id}"
            )
            feasibility: tuple[int, cp_model.IntVar, cp_model.IntVar] | None = None

            if previous_busy is None or previous_location is None:
                self.model.Add(transition == 0)
                self.model.Add(cost == 0)
            else:
                self.model.Add(transition <= busy)
                self.model.Add(transition <= previous_busy)
                self.model.Add(transition >= busy + previous_busy - 1)
                cost_tuples = [
                    [
                        source,
                        target,
                        0
                        if source == 0 or target == 0
                        else self.index.travel_cost.get(self._location_names(source, target), 0),
                    ]
                    for source in source_values
                    for target in values
                ]
                self.model.AddAllowedAssignments([previous_location, location, cost], cost_tuples)
                if with_feasibility and previous_end is not None:
                    needed = self.model.NewIntVar(
                        0, self.index.max_travel_minutes, f"travel_need_{group_id}_{slot.id}"
                    )
                    time_tuples = [
                        [
                            source,
                            target,
                            0
                            if source == 0 or target == 0
                            else self.index.travel_minutes.get(
                                self._location_names(source, target), 0
                            ),
                        ]
                        for source in source_values
                        for target in values
                    ]
                    self.model.AddAllowedAssignments(
                        [previous_location, location, needed], time_tuples
                    )
                    feasibility = (slot.start_minute, previous_end, needed)

            carry_location = self.model.NewIntVar(
                0, location_count, f"travel_carry_loc_{group_id}_{slot.id}"
            )
            self.model.Add(carry_location == location).OnlyEnforceIf(busy)
            if previous_location is None:
                self.model.Add(carry_location == 0).OnlyEnforceIf(busy.Not())
            else:
                self.model.Add(carry_location == previous_location).OnlyEnforceIf(busy.Not())

            carry_end: cp_model.IntVar | None = None
            if with_feasibility:
                carry_end = self.model.NewIntVar(0, 1440, f"travel_carry_end_{group_id}_{slot.id}")
                self.model.Add(carry_end == slot.end_minute).OnlyEnforceIf(busy)
                if previous_end is None:
                    self.model.Add(carry_end == 0).OnlyEnforceIf(busy.Not())
                else:
                    self.model.Add(carry_end == previous_end).OnlyEnforceIf(busy.Not())

            records.append(
                _TravelSlot(
                    slot_id=slot.id,
                    busy=busy,
                    transition=transition,
                    cost=cost,
                    feasibility=feasibility,
                )
            )
            any_previous = self.model.NewBoolVar(f"travel_any_{group_id}_{slot.id}")
            if previous_busy is None:
                self.model.Add(any_previous == busy)
            else:
                self.model.AddMaxEquality(any_previous, [previous_busy, busy])
            previous_busy = any_previous
            previous_location = carry_location
            previous_end = carry_end

        return _TravelBlock(group_id=group_id, day_id=day_id, slots=tuple(records))

    def _location_names(self, source: int, target: int) -> tuple[str, str]:
        names = {index: name for name, index in self.index.location_index.items()}
        return names.get(source, ""), names.get(target, "")

    def _travel_cost_terms(self, groups: set[str]) -> list[cp_model.IntVar]:
        terms: list[cp_model.IntVar] = []
        for group_id in sorted(groups):
            for block in self.travel_blocks.get(group_id, []):
                terms.extend(record.cost for record in block.slots)
        return terms

    # -- room continuity ---------------------------------------------------

    def _continuity_units(
        self, unit: str, scoped: list[int], rule: Constraint
    ) -> dict[str, list[int]]:
        if unit == "session_scope":
            return {"scope": list(scoped)}
        if unit in ("series", "course"):
            units: dict[str, list[int]] = defaultdict(list)
            for position in scoped:
                session = self.sessions[position]
                value = session.series_id if unit == "series" else session.course_id
                if value is not None:
                    units[value].append(position)
            return dict(units)
        scoped_set = set(scoped)
        if unit == "student_group":
            selection = rule.scope.student_group_ids if rule.scope is not None else []
            members = selection or sorted(self.sessions_with_group)
            return {
                member: [
                    position
                    for position in self.sessions_with_group.get(member, [])
                    if position in scoped_set
                ]
                for member in members
            }
        selection = rule.scope.faculty_ids if rule.scope is not None else []
        members = selection or sorted(self.sessions_with_faculty)
        return {
            member: [
                position
                for position in self.sessions_with_faculty.get(member, [])
                if position in scoped_set
            ]
            for member in members
        }

    def _room_flags(self, positions: list[int], day: str | None = None) -> list[cp_model.IntVar]:
        """One Boolean per room: is at least one of these sessions in it (that day)?"""
        rooms: set[str] = set()
        for position in positions:
            for item in self.by_session[position]:
                candidate = self.candidates[item]
                if day is None or candidate.window.day_id == day:
                    rooms.add(candidate.room_id)
        flags: list[cp_model.IntVar] = []
        for room_id in sorted(rooms):
            terms_per_session: list[list[int]] = []
            for position in positions:
                if day is None:
                    terms_per_session.append(self.by_session_room.get((position, room_id), []))
                else:
                    terms_per_session.append(
                        self.by_session_room_day.get((position, day, room_id), [])
                    )
            if not any(terms_per_session):
                continue
            expressions = [sum(self._terms(terms)) for terms in terms_per_session]
            flag = self.model.NewBoolVar(f"room_used_{len(flags)}")
            self.model.AddMaxEquality(flag, expressions)  # type: ignore[arg-type]
            flags.append(flag)
        return flags

    def _continuity_measures(
        self, rule: Constraint
    ) -> list[tuple[cp_model.LinearExpr, cp_model.IntVar]]:
        if rule.type == "series_same_room":
            # Legacy alias: recurring sessions of a series share one room.
            pattern, unit, max_rooms = "series", "series", 1
        else:
            pattern = rule.parameters["pattern"]
            unit = rule.parameters["unit"]
            max_rooms = rule.parameters["max_rooms"]
        scoped = self._scope_session_indices(rule)
        units = self._continuity_units(unit, scoped, rule)
        measures: list[tuple[cp_model.LinearExpr, cp_model.IntVar]] = []

        if pattern == "series":
            for name in sorted(units):
                positions = units[name]
                if len(positions) < 2:
                    continue
                flags = self._room_flags(positions)
                if not flags:
                    continue
                expression: cp_model.LinearExpr = sum(flags) - max_rooms
                clamped = self.model.NewIntVar(0, len(flags), f"cont_series_{rule.id}_{len(measures)}")
                self.model.Add(clamped >= expression)
                measures.append((expression, clamped))
        elif pattern == "same_day":
            for name in sorted(units):
                positions = units[name]
                for day in self.index.day_ids:
                    per_day = [
                        position
                        for position in positions
                        if self.by_session_day.get((position, day))
                    ]
                    if len(per_day) < 2:
                        continue
                    flags = self._room_flags(per_day, day=day)
                    if not flags:
                        continue
                    expression = sum(flags) - max_rooms
                    clamped = self.model.NewIntVar(
                        0, len(flags), f"cont_day_{rule.id}_{len(measures)}"
                    )
                    self.model.Add(clamped >= expression)
                    measures.append((expression, clamped))
        else:
            measures.extend(self._consecutive_measures(rule, units))

        return measures

    def _consecutive_measures(
        self, rule: Constraint, units: dict[str, list[int]]
    ) -> list[tuple[cp_model.LinearExpr, cp_model.IntVar]]:
        """Back-to-back sessions of one resource must stay in the same room."""
        unit = rule.parameters["unit"]
        table = self.by_group_slot if unit == "student_group" else self.by_faculty_slot
        measures: list[tuple[cp_model.LinearExpr, cp_model.IntVar]] = []
        for name in sorted(units):
            positions = set(units[name])
            if len(positions) < 2:
                continue
            for day in self.index.day_ids:
                slots = self.index.slots_by_day[day]
                for left, right in zip(slots, slots[1:]):
                    if left.end_minute != right.start_minute:
                        continue
                    left_items = [
                        item
                        for item in table.get((name, left.id), ())
                        if self.candidates[item].session_index in positions
                    ]
                    right_items = [
                        item
                        for item in table.get((name, right.id), ())
                        if self.candidates[item].session_index in positions
                    ]
                    if not left_items or not right_items:
                        continue
                    rooms = sorted(
                        {self.candidates[item].room_id for item in left_items}
                        & {self.candidates[item].room_id for item in right_items}
                    )
                    busy_left = self.model.NewBoolVar(f"cont_left_{len(measures)}")
                    busy_right = self.model.NewBoolVar(f"cont_right_{len(measures)}")
                    self.model.Add(busy_left == self._expr(left_items))
                    self.model.Add(busy_right == self._expr(right_items))
                    both = self.model.NewBoolVar(f"cont_both_{len(measures)}")
                    self.model.AddMultiplicationEquality(both, [busy_left, busy_right])
                    bridges: list[cp_model.IntVar] = []
                    for room_id in rooms:
                        per_room = []
                        for items, name_part in ((left_items, "l"), (right_items, "r")):
                            side = self.model.NewBoolVar(f"cont_{name_part}_{len(measures)}")
                            self.model.Add(
                                side
                                == self._expr(
                                    [
                                        item
                                        for item in items
                                        if self.candidates[item].room_id == room_id
                                    ]
                                )
                            )
                            per_room.append(side)
                        bridge = self.model.NewBoolVar(f"cont_bridge_{len(measures)}")
                        self.model.AddMultiplicationEquality(bridge, per_room)
                        bridges.append(bridge)
                    expression: cp_model.LinearExpr = both - sum(bridges)
                    clamped = self.model.NewIntVar(0, 1, f"cont_violation_{len(measures)}")
                    self.model.Add(clamped >= expression)
                    measures.append((expression, clamped))
        return measures

    def _apply_continuity(self, rule: Constraint) -> cp_model.IntVar | None:
        measures = self._continuity_measures(rule)
        if not measures:
            self.notes.append(
                f"rule '{rule.id}' ({rule.type}) matched no continuity unit; it has no effect"
            )
            return None
        if rule.classification == "hard":
            for expression, _ in measures:
                self.model.Add(expression <= 0)
            return None
        penalty = self.model.NewIntVar(0, len(measures), f"penalty_{rule.id}")
        self.model.Add(penalty >= sum(clamped for _, clamped in measures))
        self.model.Add(penalty >= 0)
        self._record_soft(rule, penalty)
        return penalty

    # -- resource caps -----------------------------------------------------

    def _apply_resource_cap(self, rule: Constraint, kind: str) -> None:
        scoped = set(self._scope_session_indices(rule))
        selection = getattr(rule.scope, f"{kind}_ids") if rule.scope is not None else []
        session_map = (
            self.sessions_with_faculty if kind == "faculty" else self.sessions_with_group
        )
        members = selection or sorted(session_map)
        limit = rule.parameters["max_sessions"]
        for member in members:
            positions = [index for index in session_map.get(member, []) if index in scoped]
            for day in self.index.day_ids:
                per_day = [
                    sum(self._terms(self.by_session_day[(index, day)]))
                    for index in positions
                    if self.by_session_day.get((index, day))
                ]
                if len(per_day) > limit:
                    self.model.Add(sum(per_day) <= limit)


# ---------------------------------------------------------------------------
# Rule registry: one validated operation per executable rule type
# ---------------------------------------------------------------------------


def _hard_room_restriction(builder: _ModelBuilder, rule: Constraint) -> None:
    allowed = set(rule.parameters["room_ids"])
    for position in builder._scope_session_indices(rule):
        builder._force_one(
            [
                item
                for item in builder.by_session[position]
                if builder.candidates[item].room_id in allowed
            ],
            f"hard rule '{rule.id}' (room restriction)",
            builder.sessions[position],
        )


def _hard_start_slot_restriction(builder: _ModelBuilder, rule: Constraint) -> None:
    allowed = set(rule.parameters["slot_ids"])
    for position in builder._scope_session_indices(rule):
        builder._force_one(
            [
                item
                for item in builder.by_session[position]
                if builder.candidates[item].window.start_slot_id in allowed
            ],
            f"hard rule '{rule.id}' (start-slot restriction)",
            builder.sessions[position],
        )


def _hard_day_restriction(builder: _ModelBuilder, rule: Constraint) -> None:
    allowed = set(rule.parameters["day_ids"])
    for position in builder._scope_session_indices(rule):
        builder._force_one(
            [
                item
                for item in builder.by_session[position]
                if builder.candidates[item].window.day_id in allowed
            ],
            f"hard rule '{rule.id}' (day restriction)",
            builder.sessions[position],
        )


def _hard_faculty_cap(builder: _ModelBuilder, rule: Constraint) -> None:
    builder._apply_resource_cap(rule, "faculty")


def _hard_student_group_cap(builder: _ModelBuilder, rule: Constraint) -> None:
    builder._apply_resource_cap(rule, "student_group")


def _hard_series_same_room(builder: _ModelBuilder, rule: Constraint) -> None:
    builder._apply_continuity(rule)


def _hard_room_continuity(builder: _ModelBuilder, rule: Constraint) -> None:
    builder._apply_continuity(rule)


def _hard_travel_time_feasibility(builder: _ModelBuilder, rule: Constraint) -> None:
    groups = builder.travel_scope_groups(rule)
    if any(entry.startswith(f"hard rule '{rule.id}'") for entry in builder.skipped_hard):
        return
    applied = 0
    for group_id in sorted(groups):
        for block in builder.travel_blocks.get(group_id, []):
            for record in block.slots:
                if record.feasibility is None:
                    continue
                start_minute, previous_end, needed = record.feasibility
                builder.model.Add(start_minute - previous_end >= needed).OnlyEnforceIf(
                    record.transition
                )
                applied += 1
    if not applied:
        builder.notes.append(
            f"hard rule '{rule.id}' (travel_time_feasibility) matched no consecutive sessions of "
            "the scoped student groups; it has no effect"
        )
    elif builder.index.max_travel_minutes == 0:
        builder.notes.append(
            f"hard rule '{rule.id}' (travel_time_feasibility) has no effect: every supplied "
            "travel time is 0 minutes"
        )


def _soft_room_preference(builder: _ModelBuilder, rule: Constraint) -> None:
    allowed = set(rule.parameters["room_ids"])
    scoped = builder._scope_session_indices(rule)
    satisfied = [
        builder.x[item]
        for position in scoped
        for item in builder.by_session[position]
        if builder.candidates[item].room_id in allowed
    ]
    penalty = builder.model.NewIntVar(0, len(scoped), f"penalty_{rule.id}")
    builder.model.Add(penalty == len(scoped) - sum(satisfied))
    builder._record_soft(rule, penalty)


def _soft_start_slot_preference(builder: _ModelBuilder, rule: Constraint) -> None:
    allowed = set(rule.parameters["slot_ids"])
    scoped = builder._scope_session_indices(rule)
    satisfied = [
        builder.x[item]
        for position in scoped
        for item in builder.by_session[position]
        if builder.candidates[item].window.start_slot_id in allowed
    ]
    penalty = builder.model.NewIntVar(0, len(scoped), f"penalty_{rule.id}")
    builder.model.Add(penalty == len(scoped) - sum(satisfied))
    builder._record_soft(rule, penalty)


def _soft_series_same_room(builder: _ModelBuilder, rule: Constraint) -> None:
    builder._apply_continuity(rule)


def _soft_room_continuity(builder: _ModelBuilder, rule: Constraint) -> None:
    builder._apply_continuity(rule)


def _soft_room_capacity_waste(builder: _ModelBuilder, rule: Constraint) -> None:
    weighted: list[cp_model.LinearExpr] = []
    upper_bound = 0
    for position in builder._scope_session_indices(rule):
        required = builder.index.session_required_capacity[position]
        for item in builder.by_session[position]:
            waste = max(builder.index.rooms[builder.candidates[item].room_id].capacity - required, 0)
            if waste:
                weighted.append(waste * builder.x[item])
                upper_bound += waste
    penalty = builder.model.NewIntVar(0, upper_bound, f"penalty_{rule.id}")
    builder.model.Add(penalty == sum(weighted) if weighted else penalty == 0)
    builder._record_soft(rule, penalty)


def _soft_travel_minimization(builder: _ModelBuilder, rule: Constraint) -> None:
    if any(entry.startswith(f"soft rule '{rule.id}'") for entry in builder.skipped_soft):
        return
    groups = builder.travel_scope_groups(rule)
    terms = builder._travel_cost_terms(groups)
    if not terms:
        # The rule is still evaluated: a group with at most one class per day cannot
        # travel between classes, which is a satisfied rule with zero violations.
        builder.notes.append(
            f"soft rule '{rule.id}' (travel_minimization) matched no travel transition of the "
            "scoped student groups, so it contributes no penalty"
        )
        penalty = builder.model.NewIntVar(0, 1, f"penalty_{rule.id}")
        builder.model.Add(penalty == 0)
        builder._record_soft(rule, penalty)
        return
    upper = builder.index.max_travel_cost * len(terms)
    penalty = builder.model.NewIntVar(0, upper, f"penalty_{rule.id}")
    builder.model.Add(penalty == sum(terms))
    builder._record_soft(rule, penalty)


HARD_RULE_BUILDERS = {
    "session_room_restriction": _hard_room_restriction,
    "session_start_slot_restriction": _hard_start_slot_restriction,
    "session_day_restriction": _hard_day_restriction,
    "faculty_max_sessions_per_day": _hard_faculty_cap,
    "student_group_max_sessions_per_day": _hard_student_group_cap,
    "series_same_room": _hard_series_same_room,
    "room_continuity": _hard_room_continuity,
    "travel_time_feasibility": _hard_travel_time_feasibility,
}

SOFT_RULE_BUILDERS = {
    "session_room_restriction": _soft_room_preference,
    "session_start_slot_restriction": _soft_start_slot_preference,
    "series_same_room": _soft_series_same_room,
    "room_continuity": _soft_room_continuity,
    "room_capacity_waste": _soft_room_capacity_waste,
    "travel_minimization": _soft_travel_minimization,
}


def _check_registry() -> None:
    """The executable registry must cover exactly the schema's validated types."""
    for rule_type in HARD_RULE_BUILDERS:
        assert "hard" in RULE_CLASSIFICATIONS[rule_type], rule_type
    for rule_type in SOFT_RULE_BUILDERS:
        assert "soft" in RULE_CLASSIFICATIONS[rule_type], rule_type
    for rule_type, classifications in RULE_CLASSIFICATIONS.items():
        if "hard" in classifications:
            assert rule_type in HARD_RULE_BUILDERS, rule_type
        if "soft" in classifications:
            assert rule_type in SOFT_RULE_BUILDERS, rule_type


_check_registry()


def _validated_model_error(model: cp_model.CpModel) -> str:
    """Return CP-SAT's own model complaint, or an empty string when it is valid."""
    try:
        message = model.Validate()
    except Exception as exc:  # noqa: BLE001 - report, never crash the request
        return f"validation raised {type(exc).__name__}"
    return str(message or "")[:500]


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------


def solve(
    problem: SolveRequest,
    *,
    time_limit_seconds: float = 60.0,
    random_seed: int = 0,
    num_search_workers: int = 1,
    max_candidates: int | None = MAX_CANDIDATES,
) -> SolveResult:
    """Build, solve and decode the single joint CP-SAT model."""
    started = time.perf_counter()
    deadline = started + time_limit_seconds
    index = _Index(problem)
    windows = _build_windows(index)
    try:
        candidates = _build_candidates(index, windows, limit=max_candidates)
    except CandidateLimitExceeded as exc:
        return _result(
            index,
            status="UNKNOWN",
            snapshot=None,
            stages=[],
            skipped=[],
            objective_complete=False,
            issues=[
                f"this problem needs more than {exc.limit} candidate placements, above the "
                "deployment limit; nothing was solved. Reduce sessions, allowed start slots or "
                "rooms, or raise SOLVER_MAX_CANDIDATES on a larger instance."
            ],
            presolved=False,
            started=started,
            num_candidates=exc.limit,
            num_variables=0,
            num_constraints=0,
            solver=None,
        )
    issues = _presolve_issues(index, windows, candidates)

    if issues:
        return _result(
            index,
            status="INFEASIBLE",
            snapshot=None,
            stages=[],
            skipped=[],
            objective_complete=True,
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
    model_problem = _validated_model_error(model)
    if model_problem:
        return _result(
            index,
            status="MODEL_INVALID",
            snapshot=None,
            stages=[],
            skipped=list(builder.skipped_soft),
            objective_complete=False,
            issues=[f"CP-SAT rejected the model: {model_problem}"],
            presolved=False,
            started=started,
            num_candidates=len(candidates),
            num_variables=len(model.Proto().variables),
            num_constraints=len(model.Proto().constraints),
            solver=None,
        )
    issues.extend(builder.issues)
    issues.extend(builder.notes)
    # A rule that could not be applied is always visible, never silently dropped.
    issues.extend(builder.skipped_soft)
    issues.extend(builder.skipped_hard)

    if builder.skipped_hard:
        issues.extend(
            f"{entry} - the result cannot be verified" for entry in builder.skipped_hard
        )
        return _result(
            index,
            status="UNKNOWN",
            snapshot=None,
            stages=[],
            skipped=list(builder.skipped_soft),
            objective_complete=False,
            issues=issues,
            presolved=False,
            started=started,
            num_candidates=len(candidates),
            num_variables=len(model.Proto().variables),
            num_constraints=len(model.Proto().constraints),
            solver=None,
        )

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = num_search_workers
    solver.parameters.random_seed = random_seed
    if len(model.Proto().variables) >= LARGE_MODEL_VARIABLES:
        solver.parameters.linearization_level = 0
    solver.parameters.max_time_in_seconds = max(deadline - time.perf_counter(), 0.05)

    def run_model() -> str:
        """Solve once and report a CP-SAT status the API contract allows."""
        raw = solver.StatusName(solver.Solve(model)).upper()
        if raw not in CP_STATUS_NAMES:
            issues.append(f"CP-SAT reported the unexpected status {raw!r}; recorded as UNKNOWN")
            return "UNKNOWN"
        return raw

    tiers = _tier_groups(builder.soft_terms)
    stages: list[TierObjective] = []
    snapshot: _Snapshot | None = None
    status_name = "UNKNOWN"

    if not tiers:
        status_name = run_model()
        if status_name in ("OPTIMAL", "FEASIBLE"):
            snapshot = _snapshot(builder, solver, index)
    else:
        # Cheap feasibility pass first: a lexicographic stage must never lose an
        # already feasible timetable just because an early tier is hard to optimise.
        solver.parameters.max_time_in_seconds = min(5.0, max(0.1 * time_limit_seconds, 0.5))
        phase_status = run_model()
        if phase_status == "INFEASIBLE":
            return _result(
                index,
                status="INFEASIBLE",
                snapshot=None,
                breakdown=[],
                stages=[],
                skipped=list(builder.skipped_soft),
                objective_complete=not builder.skipped_soft,
                issues=issues,
                presolved=False,
                started=started,
                num_candidates=len(candidates),
                num_variables=len(model.Proto().variables),
                num_constraints=len(model.Proto().constraints),
                solver=solver,
                tiers=len(tiers),
            )
        if phase_status in ("OPTIMAL", "FEASIBLE"):
            snapshot = _snapshot(builder, solver, index)

        ordered_tiers = sorted(tiers)
        for tier_number, tier in enumerate(ordered_tiers):
            terms = tiers[tier]
            expression = sum(rule.weight * penalty for rule, penalty in terms)  # type: ignore[operator]
            model.Minimize(expression)
            if snapshot is not None:
                model.ClearHints()
                for var, value in zip(builder.x, snapshot.x_values):
                    model.AddHint(var, value)
            remaining = deadline - time.perf_counter()
            if remaining <= 0.01:
                stages.append(
                    TierObjective(
                        tier=tier,
                        rule_ids=[rule.id for rule, _ in terms],
                        weighted_penalty=None,
                        status="NOT_SOLVED",
                    )
                )
                break
            # The tiers split what is left evenly; every stage starts from the best
            # known timetable, so a later tier rarely needs its whole share.
            solver.parameters.max_time_in_seconds = max(
                remaining / (len(ordered_tiers) - tier_number), 0.05
            )
            stage_status = run_model()
            if stage_status in ("OPTIMAL", "FEASIBLE"):
                tier_value = int(round(solver.ObjectiveValue()))
                snapshot = _snapshot(builder, solver, index)
                stages.append(
                    TierObjective(
                        tier=tier,
                        rule_ids=[rule.id for rule, _ in terms],
                        weighted_penalty=tier_value,
                        status=stage_status,
                    )
                )
                # Freeze this tier so lower-priority tiers cannot trade it away.
                model.Add(expression <= tier_value)
            else:
                stages.append(
                    TierObjective(
                        tier=tier,
                        rule_ids=[rule.id for rule, _ in terms],
                        weighted_penalty=None,
                        status=stage_status,
                    )
                )
                break

        if snapshot is None:
            status_name = stages[-1].status if stages else "UNKNOWN"
            issues.append(
                "no feasible timetable was found within the time limit, so the soft "
                "objectives were not optimised"
            )
        else:
            complete = len(stages) == len(ordered_tiers) and all(
                stage.status == "OPTIMAL" for stage in stages
            )
            status_name = "OPTIMAL" if complete else "FEASIBLE"

    if snapshot is not None and len(snapshot.assignments) != len(problem.sessions):
        issues.append(
            "the solver returned a solution that does not place every session exactly once; "
            "the assignment set was discarded"
        )
        snapshot = None
        status_name = "UNKNOWN"

    optimisation_complete = not builder.skipped_soft
    for stage in stages:
        if stage.status == "OPTIMAL":
            continue
        optimisation_complete = False
        if stage.weighted_penalty is None:
            issues.append(
                f"tier {stage.tier} objective was not solved ({stage.status}); the result "
                "is a feasible timetable, not a fully optimised one"
            )
        else:
            issues.append(
                f"tier {stage.tier} objective reached {stage.status} but was not proven "
                f"optimal; the result is a feasible timetable, not a fully optimised one"
            )

    breakdown: list[PenaltyBreakdownEntry] = []
    if snapshot is not None:
        breakdown = [
            PenaltyBreakdownEntry(
                rule_id=rule.id,
                rule_type=rule.type,
                category_id=rule.category_id,
                weight=int(rule.weight or 0),
                tier=rule.tier,
                violations=snapshot.penalties[number],
                weighted_penalty=int(rule.weight or 0) * snapshot.penalties[number],
            )
            for number, (rule, _) in enumerate(builder.soft_terms)
        ]

    return _result(
        index,
        status=status_name,
        snapshot=snapshot,
        breakdown=breakdown,
        stages=stages,
        skipped=list(builder.skipped_soft),
        objective_complete=optimisation_complete,
        issues=issues,
        presolved=False,
        started=started,
        num_candidates=len(candidates),
        num_variables=len(model.Proto().variables),
        num_constraints=len(model.Proto().constraints),
        solver=solver,
        tiers=len(tiers),
    )


def _tier_groups(
    soft_terms: list[tuple[Constraint, cp_model.IntVar]]
) -> dict[int, list[tuple[Constraint, cp_model.IntVar]]]:
    tiers: dict[int, list[tuple[Constraint, cp_model.IntVar]]] = defaultdict(list)
    for rule, penalty in soft_terms:
        tiers[rule.tier].append((rule, penalty))
    return dict(tiers)


def _snapshot(
    builder: _ModelBuilder, solver: cp_model.CpSolver, index: _Index
) -> _Snapshot:
    assignments: list[Assignment] = []
    for position, session in enumerate(builder.sessions):
        for item in builder.by_session[position]:
            if solver.Value(builder.x[item]):
                candidate = builder.candidates[item]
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
                        enrollment=index.session_enrollment[position],
                        required_capacity=index.session_required_capacity[position],
                    )
                )
                break
    penalties = {
        number: int(solver.Value(penalty))
        for number, (_, penalty) in enumerate(builder.soft_terms)
    }
    objective = sum(
        int(rule.weight or 0) * penalties[number]
        for number, (rule, _) in enumerate(builder.soft_terms)
    )
    return _Snapshot(
        assignments=assignments,
        penalties=penalties,
        objective=objective,
        x_values=[int(solver.Value(var)) for var in builder.x],
    )


def _result(
    index: _Index,
    *,
    status: str,
    snapshot: _Snapshot | None,
    breakdown: list[PenaltyBreakdownEntry] | None = None,
    stages: list[TierObjective],
    skipped: list[str],
    objective_complete: bool,
    issues: list[str],
    presolved: bool,
    started: float,
    num_candidates: int,
    num_variables: int,
    num_constraints: int,
    solver: cp_model.CpSolver | None,
    tiers: int = 0,
) -> SolveResult:
    return SolveResult(
        status=status,  # type: ignore[arg-type]
        assignments=snapshot.assignments if snapshot else [],
        objective_value=snapshot.objective if snapshot else None,
        penalty_breakdown=breakdown or [],
        tier_objectives=stages,
        skipped_objectives=skipped,
        objective_complete=objective_complete,
        diagnostics=Diagnostics(
            solver_status=status,
            presolved_infeasible=presolved,
            issues=issues,
            cohort_overlaps=list(index.cohort_overlaps),
        ),
        solver_metadata=SolverMetadata(
            model_version=MODEL_VERSION,
            solver_status=status,
            elapsed_seconds=round(time.perf_counter() - started, 4),
            num_sessions=len(index.sessions),
            num_candidates=num_candidates,
            num_variables=num_variables,
            num_constraints=num_constraints,
            tiers=tiers,
            branches=solver.NumBranches() if solver is not None else None,
            conflicts=solver.NumConflicts() if solver is not None else None,
            wall_time_seconds=round(solver.WallTime(), 4) if solver is not None else None,
        ),
    )
