from __future__ import annotations

import threading
import time

from internal.runtime import PostgresRunQueue
from internal.skills.paper_daily import PaperDailyDigestRunner


class FakeQueueStorage:
    def __init__(self):
        self.enqueued = []
        self.jobs = []
        self.finished = []
        self.heartbeats = []
        self.cancelled = []
        self.lock = threading.Lock()

    def enqueue_background_run(self, run_id, kind, user_id, payload):
        with self.lock:
            self.enqueued.append((run_id, kind, user_id, payload))
            self.jobs.append({"run_id": run_id, "kind": kind, "user_id": user_id, "payload": payload})

    def cancel_background_run(self, run_id, user_id, kind):
        self.cancelled.append((run_id, user_id, kind))
        return True

    def claim_background_run(self, kind, lease_seconds):
        with self.lock:
            for index, job in enumerate(self.jobs):
                if job["kind"] == kind:
                    return self.jobs.pop(index)
        return None

    def finish_background_run(self, run_id, kind, status, error="", lease_owner=""):
        self.finished.append((run_id, kind, status, error))

    def heartbeat_background_run(self, run_id, kind, lease_owner, lease_seconds):
        self.heartbeats.append((run_id, kind, lease_owner, lease_seconds))
        return True


def test_queue_claims_and_finishes_a_job():
    storage = FakeQueueStorage()
    queue = PostgresRunQueue(
        storage,
        kind="paper_daily",
        worker_count=1,
        lease_seconds=10,
        heartbeat_interval_seconds=0.02,
    )
    done = threading.Event()
    queue.enqueue("run-1", "alice", {"mailto": ""})
    def handler(job):
        time.sleep(0.08)
        done.set()
        return "completed"

    queue.start(handler)
    assert done.wait(2)
    queue.shutdown()

    assert storage.enqueued[0][0] == "run-1"
    assert storage.finished == [("run-1", "paper_daily", "completed", "")]
    assert storage.heartbeats


def test_queue_cancel_delegates_owner_scope():
    storage = FakeQueueStorage()
    queue = PostgresRunQueue(storage, kind="paper_daily")

    assert queue.cancel("run-1", "alice") is True
    assert storage.cancelled == [("run-1", "alice", "paper_daily")]


def test_paper_runner_submits_to_queue_when_enabled():
    runner = object.__new__(PaperDailyDigestRunner)
    calls = []

    class Queue:
        def enqueue(self, run_id, user_id, payload):
            calls.append((run_id, user_id, payload))

    runner.run_queue = Queue()
    runner._executor = None
    runner._submit_task("run-1", "alice", "mailto@example.com")

    assert calls == [("run-1", "alice", {"mailto": "mailto@example.com"})]


def test_stale_worker_cannot_finish_a_reclaimed_job():
    storage = FakeQueueStorage()
    queue = PostgresRunQueue(storage, kind="paper_daily")

    # The queue passes the lease owner through to the persistence adapter;
    # PostgreSQL uses it in the UPDATE predicate to reject stale workers.
    seen = {}
    original = storage.finish_background_run

    def finish(run_id, kind, status, error="", lease_owner=""):
        seen["lease_owner"] = lease_owner
        return original(run_id, kind, status, error)

    storage.finish_background_run = finish
    storage.jobs.append({
        "run_id": "run-stale",
        "kind": "paper_daily",
        "user_id": "alice",
        "payload": {},
        "lease_owner": "worker-a",
    })
    queue.start(lambda _job: "completed")
    deadline = time.time() + 2
    while not storage.finished and time.time() < deadline:
        time.sleep(0.01)
    queue.shutdown()

    assert seen["lease_owner"] == "worker-a"


def test_queue_propagates_lease_loss_to_the_running_handler():
    storage = FakeQueueStorage()
    storage.jobs.append({
        "run_id": "run-lease-lost",
        "kind": "paper_daily",
        "user_id": "alice",
        "payload": {},
        "lease_owner": "worker-a",
    })
    storage.heartbeat_background_run = lambda *_args: False
    queue = PostgresRunQueue(
        storage,
        kind="paper_daily",
        lease_seconds=10,
        heartbeat_interval_seconds=0.02,
    )
    stopped = threading.Event()

    def handler(job):
        assert job["lease_lost_event"].wait(1)
        stopped.set()
        return "interrupted"

    queue.start(handler)
    assert stopped.wait(2)
    queue.shutdown()

    assert storage.finished == [("run-lease-lost", "paper_daily", "interrupted", "")]


def test_paper_runner_preserves_cancel_requested_before_queue_claim():
    runner = object.__new__(PaperDailyDigestRunner)
    runner._lock = threading.RLock()
    already_cancelled = threading.Event()
    already_cancelled.set()
    runner._cancel_events = {"run-cancelled": already_cancelled}
    runner._tasks = {"run-cancelled": {"status": "cancel_requested"}}
    observed = {}
    runner._run_for_user = lambda task_id, _mailto: observed.update(
        task_id=task_id,
        cancelled=runner._cancel_events[task_id].is_set(),
    )
    runner.status = lambda task_id, *, user_id: {"task_id": task_id, "user_id": user_id, "status": "cancelled"}
    lease_lost = threading.Event()

    status = runner.run_queued({
        "run_id": "run-cancelled",
        "user_id": "alice",
        "payload": {},
        "lease_lost_event": lease_lost,
    })

    assert status == "cancelled"
    assert observed == {"task_id": "run-cancelled", "cancelled": True}
    assert lease_lost.is_set()


def test_paper_runner_does_not_inherit_a_stale_worker_lease_event():
    runner = object.__new__(PaperDailyDigestRunner)
    runner._lock = threading.RLock()
    stale_lease = threading.Event()
    stale_lease.set()
    runner._cancel_events = {"run-reclaimed": stale_lease}
    runner._tasks = {"run-reclaimed": {"status": "running"}}
    observed = {}
    runner._run_for_user = lambda task_id, _mailto: observed.update(
        task_id=task_id,
        cancelled=runner._cancel_events[task_id].is_set(),
    )
    runner.status = lambda task_id, *, user_id: {"task_id": task_id, "user_id": user_id, "status": "completed"}
    new_lease = threading.Event()

    status = runner.run_queued({
        "run_id": "run-reclaimed",
        "user_id": "alice",
        "payload": {},
        "lease_lost_event": new_lease,
    })

    assert status == "completed"
    assert observed == {"task_id": "run-reclaimed", "cancelled": False}
    assert not new_lease.is_set()
