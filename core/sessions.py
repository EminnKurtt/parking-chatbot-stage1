"""In-memory conversation sessions (history + reservation draft + escalation)."""
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from core.reservation import ReservationState

_VALID_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass
class Session:
    id: str
    history: list[tuple[str, str]] = field(default_factory=list)
    reservation: ReservationState = field(default_factory=ReservationState)
    escalation: dict | None = None


class SessionStore:
    """Keeps at most `max_sessions` sessions; the least recently used is dropped first."""

    def __init__(self, max_sessions: int):
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str | None) -> Session:
        """Return the session, creating it if unknown. A valid caller-chosen id is kept."""
        with self._lock:
            if session_id in self._sessions:
                self._sessions.move_to_end(session_id)
                return self._sessions[session_id]
            new_id = session_id if session_id and _VALID_ID.match(session_id) else uuid.uuid4().hex
            session = Session(id=new_id)
            self._sessions[new_id] = session
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
            return session
