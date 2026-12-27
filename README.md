# ClassRoomAllocation Solver API

A university-neutral scheduling service. It accepts one normalized weekly problem,
builds **one joint Google OR-Tools CP-SAT model**, and returns either a complete
valid timetable or an explicit `INFEASIBLE` / `UNKNOWN` result.

Boundary of responsibility:

- This service **only solves the submitted problem**. It is not the system of record.
- It does not connect to Supabase, write application records, publish timetables,
  enforce application permissions or call an LLM.
- Nothing about a particular university is hardcoded: days, periods, durations,
  room types, equipment, locations, rule categories and weights all arrive as data.

```
app/
  config.py    environment configuration (requires SOLVER_API_KEY)
  schemas.py   Pydantic request/response models and all structural validation
  solver.py    the single joint CP-SAT model (build, solve, decode)
  jobs.py      bounded in-process job manager running CP-SAT off the event loop
  main.py      FastAPI routes, bearer API-key dependency, health/version
tests/
  test_api.py      endpoints, auth, job lifecycle, error contract
  test_solver.py   deterministic CP-SAT fixtures (feasible, conflicting, infeasible)
```

## Local run

Python 3.12 (see `.python-version`) is what Render uses. Install and start:

```bash
python -m venv .venv
# Activate the virtual environment for your OS.
python -m pip install -r requirements.txt
# Set SOLVER_API_KEY in the local shell before starting the service.
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

`SOLVER_API_KEY` is mandatory: the application refuses to start without it. Use any
throwaway value locally, for example by exporting a random string in your shell — never
commit it, and never place it in browser code or a query string.

Run the tests with:

```bash
python -m pytest
```

## Environment variables

| Variable | Required | Default | Meaning |
| --- | --- | --- | --- |
| `SOLVER_API_KEY` | yes | – | Bearer key for `POST /solve` and `GET /jobs/{job_id}`. Store it in Render secrets and in the calling backend's server-side secret store. |
| `SOLVER_TIME_LIMIT_SECONDS` | no | `60` | CP-SAT wall-clock limit per job. A request may lower it with `time_limit_seconds`. |
| `SOLVER_MAX_CONCURRENT_JOBS` | no | `1` | Worker threads running CP-SAT. Keep at `1` on a single-vCPU plan. |
| `SOLVER_SEARCH_WORKERS` | no | `1` | CP-SAT search workers per solve. `1` keeps results reproducible. |
| `SOLVER_RANDOM_SEED` | no | `0` | CP-SAT random seed. |
| `JOB_TTL_SECONDS` | no | `3600` | How long completed/failed job records are retained. |
| `JOB_MAX_PENDING` | no | `32` | Maximum queued + running jobs; beyond this `POST /solve` returns `503`. |
| `LOG_LEVEL` | no | `INFO` | Root logging level. |

## API contract

| Method and path | Auth | Behaviour |
| --- | --- | --- |
| `GET /health` | public | Liveness/readiness. Never runs an optimization, exposes no configuration. |
| `GET /version` | public | Service, API, solver-model and OR-Tools versions, supported schema versions and rule types. |
| `POST /solve` | Bearer | Validates the problem, enqueues a job, returns `202` with `job_id`. |
| `GET /jobs/{job_id}` | Bearer | `queued` / `running` / `completed` / `failed`; the solver result appears only when completed. |

Authentication is an HTTP bearer token compared in constant time against
`SOLVER_API_KEY`. There is deliberately **no CORS middleware**: browsers must never
call this service, because the key belongs to the server-side integration. The
generated `/docs` page uses the same bearer scheme for authenticated exploration.

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/version

# Submit a problem (the key is read from the shell, never typed into the payload).
curl -s -X POST http://127.0.0.1:8000/solve \
  -H "Authorization: Bearer $SOLVER_API_KEY" \
  -H "Content-Type: application/json" \
  --data @problem.json
# -> 202 {"job_id": "...", "status": "queued", "status_url": "/jobs/..."}

curl -s http://127.0.0.1:8000/jobs/<job_id> -H "Authorization: Bearer $SOLVER_API_KEY"
```

`422` means the payload is malformed (shape, duplicate ids, broken references or an
unsupported rule type). `503` means the bounded job queue is full. An impossible but
well-formed problem is **not** an error: the job completes with `status: "INFEASIBLE"`.

## Scheduling request

`schema_version` must be `"1.0"`. All identifiers are opaque strings supplied by the
caller. `duration_minutes`, `day_id`, `day_order`, `start_minute`/`end_minute`,
`room_type`, `equipment` and `location_id` are all data.

| Field | Meaning |
| --- | --- |
| `time_slots[]` | Atomic weekly periods: `id`, `day_id`, `day_order`, `start_minute`, `end_minute` (minutes from the start of a day). Only their ordering and overlap matter, never a fixed count or weekday set. |
| `rooms[]` | `id`, `capacity`, `room_type`, `equipment[]`, `location_id` (optional, used by travel costs), `unavailable_slot_ids[]`. |
| `faculty[]` | `id`, `unavailable_slot_ids[]`. |
| `student_groups[]` | `id`, `student_count`, `unavailable_slot_ids[]`. |
| `sessions[]` | `id`, optional `series_id`, `course_id`, `faculty_ids[]`, `student_group_ids[]`, `duration_minutes`, `session_type`, `room_requirements{minimum_capacity, allowed_room_types[], required_equipment[]}`, `allowed_start_slot_ids[]` (empty = any period). |
| `fixed_reservations[]` | `id`, `room_id`, `faculty_ids[]`, `student_group_ids[]`, `time_slot_ids[]`. Blocks those resources for those periods without loading anyone else's timetable. |
| `constraints[]` | University-defined rules, see below. |
| `travel_costs[]` | Directed `from_location_id` → `to_location_id` → `cost` (policy penalty) and `minutes` (shortest walk). Supplied by the caller; no distance or duration is ever invented. |
| `time_limit_seconds` | Optional per-request limit (still capped by `SOLVER_TIME_LIMIT_SECONDS`). |

Model semantics:

- A session occupies **one or more adjacent periods on a single day**. A candidate
  window exists only when the periods are contiguous and their combined length equals
  `duration_minutes` exactly.
- Capacity is enforced from **authoritative enrollment**. Student groups are split into
  atomic cohorts from `student_ids` (students who are always taught together), and a
  session's enrollment is the sum of its cohorts' sizes. `student_count` and the member
  list must agree when both are given. `room_requirements.minimum_capacity` is only a
  declared floor, so room eligibility requires
  `room.capacity >= max(minimum_capacity, enrollment)`.
- Student groups that share students conflict **exactly**: two sessions clash whenever a
  cohort is common, even when no group id is shared and the overlap is partial (an
  elective taken by part of a cohort). Every detected overlap is reported in
  `diagnostics.cohort_overlaps`.
- A group without a member list stays an opaque cohort of `student_count` students, which
  keeps the simpler request shape working unchanged.
- Every listed faculty member and student group must be free for the whole window.
- A room is eligible only when capacity, room type, equipment and availability all
  satisfy the session's requirements and nobody else holds it in those periods.
- Room, faculty and student-cohort conflicts include fixed reservations.
- Duplicate ids, broken references, invalid period ranges and malformed rules are
  rejected once at the schema boundary with `422`. A structurally valid but impossible
  problem is `INFEASIBLE`, not `422`.

## University-defined rules

Each rule has `id`, institution-defined `category_id` metadata, an executable `type`,
a `classification` (`hard` or `soft`), an optional `scope` and, for soft rules, an
integer `weight` and an optional `tier` (lexicographic priority, default `0`).

`category_id` never affects solver behaviour: two institutions may call the same rule
type different things.

`scope` narrows a rule. Session selectors (`session_ids`, `series_ids`, `course_ids`,
`session_types`) are a union, and an empty selection means "every session". Resource
selectors (`faculty_ids`, `student_group_ids`) select which resources a resource-targeted
rule applies to; for those types the session selectors are ignored and the rule counts
all sessions of the selected resources.

| `type` | Classifications | `parameters` | Effect |
| --- | --- | --- | --- |
| `session_room_restriction` | hard, soft | `room_ids` | hard: each scoped session must use one of those rooms. soft: one penalty unit per scoped session that is not in one of them (this is the "preferred room" rule). |
| `session_start_slot_restriction` | hard, soft | `slot_ids` | hard: each scoped session must start in one of those periods. soft: one penalty unit per scoped session starting elsewhere (the "preferred start period" rule). |
| `session_day_restriction` | hard | `day_ids` | Each scoped session must fall entirely inside one of those days. |
| `faculty_max_sessions_per_day` | hard | `max_sessions` | Per selected faculty member, at most `max_sessions` sessions on any day. |
| `student_group_max_sessions_per_day` | hard | `max_sessions` | Per selected student group, at most `max_sessions` sessions on any day. |
| `series_same_room` | hard, soft | – | hard: all scoped sessions sharing a `series_id` use one room. soft: one penalty unit per additional distinct room used by a series. |
| `room_capacity_waste` | soft | – | Penalty of `capacity − minimum_capacity` for every placed session (prefers rooms that fit). |
| `room_continuity` | hard, soft | `pattern` (`series`, `same_day`, `consecutive`), `unit` (`series`, `course`, `student_group`, `faculty`, `session_scope`), `max_rooms` | Explicit room-continuity scope. hard: all scoped sessions of one unit must stay in at most `max_rooms` rooms for that pattern. soft: one penalty unit per extra room per unit. `consecutive` needs a resource `unit`; `series` and `same_day` group by the unit key. |
| `travel_minimization` | soft | – | Penalty of the supplied travel cost every time a scoped student group moves between two locations for **consecutive classes with any gap** on the same day. Each move is charged once per group, never per student. Uses `scope.student_group_ids` (empty = all groups). Requires `travel_costs` and room `location_id`. |
| `travel_time_feasibility` | hard | – | A move between consecutive classes of the same day is only allowed when the gap between them is at least `minutes(from → to)`. Zero-gap moves are therefore only possible inside one location. Uses `scope.student_group_ids`; requires a complete `travel_costs` matrix and a `location_id` on every room in scope. |

Rules:

- Hard rules are enforced as constraints. They are never imitated with a large weight,
  so a violated hard rule can only produce `INFEASIBLE`.
- Soft rules contribute `weight × violation_count` to a minimised integer objective.
  Lower is better; `objective_value` is the sum over all applied soft rules and
  `penalty_breakdown` reports each rule's violations. Soft rules with no applicable data
  are listed in `skipped_objectives` and never counted as optimized.
- **Priority tiers.** A soft rule may declare `tier` (integer, default `0`). Tiers are
  solved **lexicographically**: tier 0 is minimised first, its optimal value is frozen as
  a bound, then tier 1 is minimised inside that bound, and so on. Weights only order
  rules *inside* one tier, so no number of tier-1 violations can ever buy one tier-0
  violation. A hard rule must not declare a tier.
- **Travel is two separate models.** `travel_minimization` is an objective over the
  supplied `cost`; `travel_time_feasibility` is a genuine constraint over `minutes`.
  Both compare *consecutive classes of the same day across gaps*, so a 90-minute break
  permits a move that a zero gap does not. `travel_costs` is directed data supplied by
  the caller: no distance or duration is ever invented, and an incomplete matrix is
  rejected with `422` when a travel rule needs it.
- A soft rule **must** declare `weight >= 1`; a hard rule **must not** declare one.
- Unknown or not-yet-implemented types are rejected with `422` naming the type. No
  request content is ever executed as code or expressions.
- When a soft rule has no applicable data (for example `travel_minimization` without
  `travel_costs`), it has no effect and `diagnostics.issues` says so.

AI-drafted rules are outside this service: the application must validate and get
administrator approval before submitting a rule here, and a genuinely new solver
operation needs new code, tests and a versioned release.

## Results

`status` is one of:

| Status | Meaning |
| --- | --- |
| `OPTIMAL` | A complete valid timetable was found, and every declared priority tier was proven optimal. |
| `FEASIBLE` | A complete valid timetable was found; at least one tier was not proven optimal within the time limit. |
| `INFEASIBLE` | No timetable satisfies every hard constraint. `assignments` is empty. |
| `UNKNOWN` | The solver stopped without a usable answer. `assignments` is empty. |
| `MODEL_INVALID` | CP-SAT rejected the model. `assignments` is empty. |

Only `OPTIMAL` and `FEASIBLE` can carry assignments, and they always carry one entry
per requested session. `tier_objectives` reports, per tier, the rules it contained, its
weighted penalty and the CP-SAT status of that stage (`OPTIMAL`, `FEASIBLE`,
`NOT_SOLVED`). `objective_complete` is only `true` when every soft rule was applied and
every tier was proven optimal — a warm-started but unproven tier, a skipped objective or
a time-limited stage is reported as `objective_complete: false` together with an entry in
`diagnostics.issues`, so a partial optimisation is never presented as a full one. Each
lexicographic stage is warm-started from the best timetable found so far, and a cheap
feasibility pass runs before the tiers, so optimizing can never turn a feasible problem
into an empty answer. An infeasible solve is a **completed job** with an explicit
result, never an HTTP or server failure. `diagnostics` reports known pre-solve issues
(for example a session with no contiguous window or an eligible room that no room
satisfies) plus the raw CP-SAT status; it never invents a cause the model did not
identify. `solver_metadata` records the model version, elapsed time, candidate count,
model size and CP-SAT statistics.

CP-SAT is the only allocator. There is no greedy, round-robin, first-room, random or
AI fallback: `INFEASIBLE` and `UNKNOWN` are honest outcomes.

## Known limitations of this first deployment

- **Jobs are volatile.** `app/jobs.py` keeps them in process memory, so a restart or
  redeploy loses queued, running and retained job records. Run exactly one instance and
  one Uvicorn worker. Do not describe this service as durably queued.
- The manager interface is intentionally tiny (`submit` / `get` / `close`), so a durable
  queue can replace it without changing the request/response contract.
- Solving happens in-process. Because the search is bounded by
  `SOLVER_TIME_LIMIT_SECONDS`, heavy instances degrade to `FEASIBLE` with an
  unproven optimum rather than running unbounded, and `objective_complete: false` plus
  `tier_objectives` state exactly which priority tiers were and were not proven.
- Lexicographic tiers cost one solve per tier. An instance with many tiers needs more
  time than the same instance with a single weighted objective; keep tiers for
  preferences that are genuinely non-negotiable in priority order.
- Deploying this API does not make the solver production-scalable: capacity is one
  in-process worker per instance plus in-memory state.

### Measured behaviour (local, 1 CPU)

Synthetic instances with 5 days × 7 one-hour periods, 20 rooms, 80 faculty, four
locations (10-minute moves, cost 2), 120-minute sessions, partially overlapping cohorts
and a hard faculty cap. Measured with one solving thread and the service's default 60 s
limit:

| Instance | Rules | Result |
| --- | --- | --- |
| 200 sessions, 80 groups, 85 830 candidates | hard faculty cap only | `OPTIMAL`, 10.1 s, 6 955 constraints |
| 200 sessions | cap + soft capacity waste | `OPTIMAL`, 52.4 s, `objective_value` 500 |
| 200 sessions, 102 632 variables | cap + travel tier 0 + capacity waste tier 1 | `FEASIBLE` at the 60 s limit: all 200 sessions placed, both tiers reported as unproven with `objective_complete: false` (the exact tier values vary between runs; the statuses do not) |
| 150 sessions, 60 groups | cap + travel only | `OPTIMAL`, 26.6 s, `objective_value` 0 |

Two engineering notes from those measurements. Above 20 000 variables the solver turns the
LP linearization off, because on a one-vCPU deployment the relaxation of a table-heavy
travel model costs more than it saves (measured on the 150-session travel instance:
45 s `UNKNOWN` with the relaxation, 21 s `OPTIMAL` without). Travel transition tables are
built per group and day from the slots the group can actually occupy, and days that can
hold only one class are skipped. These numbers are a sanity check on one machine, not a
capacity guarantee for the Render plan.

## Deploy to Render

`render.yaml` declares one Web Service, already checked against the current Blueprint
schema:

| Setting | Value |
| --- | --- |
| Type / runtime | `web` / `python` |
| Name | `classroomallocation-solver` |
| Region | `singapore` |
| Plan | `1c-2g` (1 CPU / 2 GB; legacy name "standard") |
| Instances | `1` |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1` |
| Health check path | `/health` |

Steps for the repository owner:

1. In Render, choose **New → Blueprint**, select
   `RevanthBoina/classroomallocation-solver`, and use `render.yaml` from the repository
   root (or create a Web Service with the settings above).
2. Confirm the region **before** the first deploy: Render cannot change a service's
   region in place. `singapore` is the initial recommendation for India; use the calling
   backend's region instead if that is closer.
3. Add the secret `SOLVER_API_KEY` in the Render dashboard (the Blueprint uses
   `sync: false`, so Render prompts for it). Never put the value in `render.yaml`,
   `.env` committed to Git, source code, logs or README examples.
4. Deploy. `SOLVER_TIME_LIMIT_SECONDS=60`, `SOLVER_MAX_CONCURRENT_JOBS=1` and
   `JOB_TTL_SECONDS=3600` come from the Blueprint; the other variables use the defaults
   above.
5. Verify `GET /health`, `GET /version`, an authenticated `POST /solve`, then poll
   `GET /jobs/{job_id}` until it completes. Also confirm an intentionally impossible
   problem returns `INFEASIBLE` with no assignments.
6. Give the HTTPS service URL and the secret to the ClassRoomAllocation **server-side**
   integration only. The browser must never receive the key.

Python version comes from `.python-version` (`3.12`).

## References studied

Modelling patterns were adapted (not copied) from the official OR-Tools CP-SAT samples
(`minimal_jobshop_sat.py`, `shift_scheduling_sat.py`,
`scheduling_with_calendar_sample_sat.py`, `assignment_with_constraints_sat.py`), and
domain modelling for rooms, lectures, placements and preferences was informed by
UniTime CPSolver. FastAPI's own security/testing docs and Render's FastAPI example were
used for the framework and deployment shapes. No upstream code was vendored, so no
third-party licence notices are required here beyond the dependencies' own licences.
