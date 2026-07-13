# A3 Trace And Recovery Report

Run date: 2026-07-13

## Result

The live trace/recovery smoke passed against `http://127.0.0.1:8080`.

| Check | Result |
| --- | --- |
| Successful Docker sandbox task | Completed trace with start, tool step, and completion events |
| Blocked destructive command | Failed trace retained structured tool error and policy result |
| Trace API | `/api/tasks/{task_id}/trace` returned duration, timeline, graph, tool call, error, and recovery flags |
| Replay | Snapshot replay reconstructed the task timeline |
| Status-only resume | Returned task status without executing the original tool again |
| User isolation | Another guest user received 404 for trace access and could not list the task |

## Security Defect Fixed

Snapshots previously lacked an owner and `/api/snapshots` listed global task
history. A guest could see another guest's task query. New snapshots now persist
`user_id`, and list/detail/replay/resume/trace routes enforce that owner. Legacy
ownerless snapshots remain visible only to `default_user`.

## Stable Trace Shape

The trace response exposes:

- task identity, owner, query, mode, status, and phase;
- start/completion/interruption times and normalized duration;
- event timeline and runtime graph;
- structured tool result, error, interruption, and replan state;
- replayable and resumable capability flags.

## Repeat

```bash
cd apps/python-agent
.venv/bin/python scripts/trace_recovery_smoke.py \
  --base-url http://127.0.0.1:8080
```
