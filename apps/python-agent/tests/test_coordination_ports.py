from internal.coordination import InMemoryCoordination, scoped_key


def test_scoped_key_separates_owners_and_hides_raw_values():
    alice = scoped_key(
        "rag-query",
        "private query",
        owner_id="alice@example.test",
        environment="development",
        schema_version=2,
    )
    bob = scoped_key(
        "rag-query",
        "private query",
        owner_id="bob@example.test",
        environment="development",
        schema_version=2,
    )

    assert alice != bob
    assert alice.startswith("gewu:development:v2:rag-query:owner:")
    assert "alice" not in alice
    assert "private query" not in alice


def test_cache_expires_and_returns_isolated_values():
    now = [10.0]
    store = InMemoryCoordination(clock=lambda: now[0])
    value = {"rows": [1]}
    store.set("key", value, ttl_s=2)
    value["rows"].append(2)

    cached = store.get("key")
    assert cached == {"rows": [1]}
    cached["rows"].append(3)
    assert store.get("key") == {"rows": [1]}

    now[0] = 12.0
    assert store.get("key") is None


def test_event_buffer_preserves_sequence_cursor_and_ttl():
    now = [20.0]
    store = InMemoryCoordination(clock=lambda: now[0], max_events_per_stream=3)
    for index in range(4):
        store.append_event("task", {"index": index}, ttl_s=5)

    rows = store.read_events("task", after_sequence=2)
    assert [row.sequence for row in rows] == [3, 4]
    assert [row.payload["index"] for row in rows] == [2, 3]

    now[0] = 25.0
    assert store.read_events("task") == []


def test_lease_requires_matching_token_and_can_be_reacquired_after_expiry():
    now = [30.0]
    store = InMemoryCoordination(clock=lambda: now[0])
    token = store.acquire_lease("run", ttl_s=3)

    assert token
    assert store.acquire_lease("run", ttl_s=3) is None
    assert store.release_lease("run", "wrong-token") is False
    assert store.release_lease("run", token) is True

    next_token = store.acquire_lease("run", ttl_s=3)
    now[0] = 33.0
    assert next_token
    assert store.acquire_lease("run", ttl_s=3)
