from fastapi.testclient import TestClient

from app.main import app, get_agent


class FakeAgent:
    def __init__(self):
        self.calls = []

    def chat(self, message, session_id=None):
        self.calls.append((message, session_id))
        return {
            "response": f"echo: {message}",
            "session_id": session_id or "S-1",
            "reservation": {"name": None, "car_number": None, "reservation_period": None, "status": "none"},
            "escalation": None,
        }


def test_api_chat_roundtrip():
    agent = FakeAgent()
    app.dependency_overrides[get_agent] = lambda: agent
    try:
        client = TestClient(app)
        first = client.post("/chat", json={"message": "hello"}).json()
        second = client.post("/chat", json={"message": "again", "session_id": first["session_id"]}).json()
    finally:
        app.dependency_overrides.clear()
    assert first["response"] == "echo: hello"
    assert second["session_id"] == "S-1"
    assert agent.calls == [("hello", None), ("again", "S-1")]


def test_api_rejects_empty_message():
    app.dependency_overrides[get_agent] = FakeAgent
    try:
        response = TestClient(app).post("/chat", json={"message": ""})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 422
