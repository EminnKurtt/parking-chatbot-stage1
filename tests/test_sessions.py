from core.sessions import SessionStore


def test_unknown_session_creates_new():
    store = SessionStore(max_sessions=10)
    session = store.get(None)
    assert session.id
    assert store.get(session.id) is session


def test_caller_chosen_id_is_kept():
    """The orchestrator uses its thread id as session id across calls."""
    store = SessionStore(max_sessions=10)
    session = store.get("thread-42")
    assert session.id == "thread-42"
    assert store.get("thread-42") is session


def test_invalid_id_replaced():
    store = SessionStore(max_sessions=10)
    assert store.get("bad id with spaces!").id != "bad id with spaces!"
    assert len(store.get("x" * 200).id) <= 64


def test_session_eviction():
    store = SessionStore(max_sessions=2)
    first = store.get(None)
    store.get(None)
    third = store.get(None)
    assert store.get(first.id) is not first  # evicted: comes back as a fresh session
    assert store.get(third.id) is third
