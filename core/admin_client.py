"""Client for the Stage 2 admin agent service (escalation of confirmed reservations)."""
import httpx


class AdminUnavailable(Exception):
    """The admin agent service could not be reached or refused the request."""


class AdminAgentClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.headers = {"X-API-Key": api_key}
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = httpx.request(
                method, f"{self.base_url}{path}", headers=self.headers, timeout=self.timeout, **kwargs
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            raise AdminUnavailable(str(exc)) from exc

    def escalate(self, name: str, car_number: str, reservation_period: str) -> dict:
        """Hand a confirmed reservation to the admin agent. Returns {request_id, status}."""
        body = self._request(
            "POST",
            "/escalations",
            json={"name": name, "car_number": car_number, "reservation_period": reservation_period},
        )
        return {"request_id": body["request_id"], "status": body["status"]}

    def status(self, request_id: str) -> dict:
        return self._request("GET", f"/escalations/{request_id}")
