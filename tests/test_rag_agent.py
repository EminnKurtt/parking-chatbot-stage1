import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from core.admin_client import AdminUnavailable
from core.rag_agent import ParkingRAGAgent
from core.reservation import TurnAnalysis


def turn(intent="reserve", name=None, car=None, period=None, confirmation="none"):
    return TurnAnalysis(intent=intent, name=name, car_number=car, reservation_period=period, confirmation=confirmation)


class QueueExtractor:
    def __init__(self, *analyses):
        self.analyses = list(analyses)

    def analyze(self, history, message):
        return self.analyses.pop(0)


class FakeAdmin:
    def __init__(self, down=False):
        self.down = down
        self.escalated = []
        self.current_status = "PENDING"

    def escalate(self, name, car_number, reservation_period):
        if self.down:
            raise AdminUnavailable("connection refused")
        self.escalated.append((name, car_number, reservation_period))
        return {"request_id": "REQ-TEST1", "status": "PENDING"}

    def status(self, request_id):
        return {"request_id": request_id, "status": self.current_status, "recorded": False}


DIALOG = [
    turn(),
    turn(name="Jane Doe"),
    turn(car="34-ABC-789", period="Tomorrow 09:00-17:00"),
    turn(intent="other", confirmation="yes"),
]


def make_agent(fake_embeddings, extractor, admin=None, answers=("RAG answer",)):
    return ParkingRAGAgent(
        llm=FakeListChatModel(responses=list(answers)),
        embeddings=fake_embeddings,
        extractor=extractor,
        admin_client=admin,
    )


def run_dialog(agent, messages):
    session_id, result = None, None
    for message in messages:
        result = agent.chat(message, session_id)
        session_id = result["session_id"]
    return result


def test_info_answer_uses_rag(fake_embeddings):
    agent = make_agent(fake_embeddings, QueueExtractor(turn(intent="info")))
    result = agent.chat("Where are you located?")
    assert result["response"] == "RAG answer"
    assert result["reservation"]["status"] == "none"
    assert result["escalation"] is None


def test_full_reservation_dialog_escalates_once(fake_embeddings):
    admin = FakeAdmin()
    agent = make_agent(fake_embeddings, QueueExtractor(*DIALOG), admin)
    result = run_dialog(agent, ["I want to book", "Jane Doe", "34-ABC-789 tomorrow 9 to 5", "yes"])
    assert admin.escalated == [("Jane Doe", "34-ABC-789", "Tomorrow 09:00-17:00")]
    assert "REQ-TEST1" in result["response"]
    assert result["escalation"] == {"request_id": "REQ-TEST1", "status": "PENDING"}
    assert result["reservation"]["status"] == "confirmed"


def test_without_admin_client_returns_confirmed_reservation(fake_embeddings):
    agent = make_agent(fake_embeddings, QueueExtractor(*DIALOG))
    result = run_dialog(agent, ["I want to book", "Jane Doe", "34-ABC-789 tomorrow", "yes"])
    assert result["reservation"] == {
        "name": "Jane Doe",
        "car_number": "34-ABC-789",
        "reservation_period": "Tomorrow 09:00-17:00",
        "status": "confirmed",
    }
    assert result["escalation"] is None


def test_new_reservation_can_start_after_handoff(fake_embeddings):
    agent = make_agent(fake_embeddings, QueueExtractor(*DIALOG, turn()))
    result = run_dialog(agent, ["book", "Jane Doe", "34-ABC-789 tomorrow", "yes", "another one please"])
    assert result["reservation"]["status"] == "collecting"
    assert result["reservation"]["name"] is None


def test_admin_down_keeps_awaiting_confirmation(fake_embeddings):
    agent = make_agent(fake_embeddings, QueueExtractor(*DIALOG), FakeAdmin(down=True))
    result = run_dialog(agent, ["book", "Jane Doe", "34-ABC-789 tomorrow", "yes"])
    assert result["reservation"]["status"] == "awaiting_confirmation"
    assert "try again" in result["response"].lower()
    assert result["escalation"] is None


def test_pending_status_update_reported(fake_embeddings):
    admin = FakeAdmin()
    agent = make_agent(fake_embeddings, QueueExtractor(*DIALOG, turn(intent="info")), admin, answers=["RAG answer"] * 2)
    result = run_dialog(agent, ["book", "Jane Doe", "34-ABC-789 tomorrow", "yes"])
    admin.current_status = "APPROVED"
    result = agent.chat("Is there EV charging?", result["session_id"])
    assert "approved" in result["response"].lower()
    assert "RAG answer" in result["response"]
    assert result["escalation"]["status"] == "APPROVED"


def test_sensitive_input_blocked_and_state_unchanged(fake_embeddings):
    extractor = QueueExtractor(turn(name="Jane Doe"))
    agent = make_agent(fake_embeddings, extractor)
    result = agent.chat("Here is my SSN 078-05-1120")
    assert "Security Alert" in result["response"]
    assert result["reservation"]["status"] == "none"
    assert len(extractor.analyses) == 1  # extractor (LLM) never called


def test_generate_response_backward_compatible(fake_embeddings):
    agent = make_agent(fake_embeddings, QueueExtractor(turn(intent="info")))
    assert agent.generate_response("Where are you?") == "RAG answer"


def test_internal_docs_never_reach_llm(fake_embeddings):
    agent = make_agent(fake_embeddings, QueueExtractor())
    context = agent._get_combined_context("staff gate override code")
    assert "INTERNAL" not in context
    assert "Available Spots" in context
