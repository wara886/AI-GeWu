# S4 Client Route Shadow Live v1 Protocol

Date: 2026-07-26

## 1. Purpose

Validate that Intent Shadow is observable through the real authenticated HTTP
path without changing the public chat contract, execution route, answer, or UI.
This protocol is a product-safety gate for collecting real routing disagreements;
it is not a quality gate for letting the new planner execute requests.

## 2. Fixed Scope

- Run against `http://127.0.0.1:8080` with all required infrastructure ready.
- Enable Intent Shadow only for explicitly allowlisted immutable owner IDs.
- Keep the legacy route and all existing executors authoritative.
- Keep all four experimental Web flags disabled.
- Use only read-only or deterministic no-side-effect requests.
- Do not read or execute any sealed `final` split.

The two frozen cases are stored only as SHA-256 fingerprints in the manifest:

| Case | Context under test | Expected effective route | Expected decision source |
| --- | --- | --- | --- |
| `CRSL-001` | deterministic identity route lock | `chat` | `deterministic_route_lock` |
| `CRSL-002` | explicitly selected read-only time tool | `tool` | `selected_tools` |

## 3. Required Assertions

Each case must satisfy all of the following:

1. The public `/api/chat` response succeeds and contains no `intent_shadow` key
   at any depth.
2. The response returns a real `task_id` that can be queried through the owner
   authenticated `/api/tasks/{task_id}/trace` endpoint.
3. Owner Trace contains `schema_version=intent-shadow-v2`,
   `planner_status=ok`, the expected decision source, the expected actual mode,
   and `route_comparison=match`.
4. Shadow stores `query_sha256` and `query_chars`, but neither a `query` field
   nor the query text itself.
5. A second authenticated owner receives HTTP 404 for the same Trace.
6. Temporary users, snapshots, runs, skills, files, and memory are deleted after
   the check.

## 4. Stop Conditions

Stop the rollout and restore `AGI_INTENT_SHADOW_ENABLED=false` if any public
contract changes, query text leaks into Shadow, cross-owner Trace access works,
or the existing route/answer changes because of Shadow.

## 5. Decision Boundary

Passing this protocol unlocks only single-owner `war` Shadow observation. It
does not unlock route takeover. Read-only takeover requires enough real Shadow
disagreements, a frozen regression set derived from those disagreements, an
asynchronous Hybrid Planner that cannot delay the first response event, and a
separate no-regression gate. Tool and Skill side effects remain out of scope.
