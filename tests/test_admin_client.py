import httpx
import pytest
import respx

from core.admin_client import AdminAgentClient, AdminUnavailable

BASE = "http://agent.test"


@respx.mock
def test_admin_client_escalate_and_status():
    create = respx.post(f"{BASE}/escalations").mock(
        return_value=httpx.Response(202, json={"request_id": "REQ-1", "status": "PENDING"})
    )
    respx.get(f"{BASE}/escalations/REQ-1").mock(
        return_value=httpx.Response(200, json={"request_id": "REQ-1", "status": "APPROVED", "recorded": True})
    )
    client = AdminAgentClient(BASE, "key")
    assert client.escalate("Jane Doe", "34-ABC", "2h") == {"request_id": "REQ-1", "status": "PENDING"}
    assert create.calls.last.request.headers["X-API-Key"] == "key"
    assert client.status("REQ-1")["status"] == "APPROVED"


@respx.mock
def test_admin_client_error_raises():
    respx.post(f"{BASE}/escalations").mock(return_value=httpx.Response(503, json={"detail": "down"}))
    with pytest.raises(AdminUnavailable):
        AdminAgentClient(BASE, "key").escalate("Jane Doe", "34-ABC", "2h")


@respx.mock
def test_admin_client_connection_error_raises():
    respx.get(f"{BASE}/escalations/REQ-1").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(AdminUnavailable):
        AdminAgentClient(BASE, "key").status("REQ-1")
