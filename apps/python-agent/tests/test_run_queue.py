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

    def finish_background_run(self, run_id, kind, status, error=""):
        self.finished.append((run_id, kind, status, error))


def test_queue_claims_and_finishes_a_job():
    storage = FakeQueueStorage()
    queue = PostgresRunQueue(storage, kind="paper_daily", worker_count=1, lease_seconds=10)
    done = threading.Event()
    queue.enqueue("run-1", "alice", {"mailto": ""})
    queue.start(lambda job: (done.set(), "completed")[1])
    assert done.wait(2)
    queue.shutdown()

    assert storage.enqueued[0][0] == "run-1"
    assert storage.finished == [("run-1", "paper_daily", "completed", "")]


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
