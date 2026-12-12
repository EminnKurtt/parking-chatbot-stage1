"""The parking chatbot (Agent 1): answers questions with RAG and collects
reservation details over several messages, then hands them to the admin
agent (Stage 2) when ADMIN_AGENT_URL is configured."""
import logging

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core.admin_client import AdminAgentClient, AdminUnavailable
from core.config import settings
from core.reservation import QUESTIONS, ReservationState, TurnAnalysis, apply_turn, summary
from core.sessions import Session, SessionStore
from database.sql_db import SQLDatabase
from database.vector_db import VectorDatabase
from guardrails.pii_filter import PIIGuardrail

logger = logging.getLogger("rag_agent")

SECURITY_ALERT = (
    "Security Alert: Sensitive data (e.g., credit card, SSN, phone number, e-mail) detected. "
    "Please do not share personal information of this kind."
)
HISTORY_TURNS = 6

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful parking assistant. Answer the user's question using only the context below. "
            "If the context does not contain the answer, say you don't know. Be brief.\n\n"
            "Context:\n{context}\n\nRecent conversation:\n{history}",
        ),
        ("human", "{question}"),
    ]
)

EXTRACT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You analyze the latest user message for a parking reservation assistant.\n"
            "- intent: 'info' for questions about the parking (prices, hours, location, rules), "
            "'reserve' if the user wants to book or provides booking details, otherwise 'other'.\n"
            "- Extract name (full name), car_number (license plate) and reservation_period only if they are "
            "stated in the latest message. Use the conversation to interpret short answers, e.g. a bare name "
            "right after the assistant asked for the name. Copy values as written.\n"
            "- confirmation: 'yes' or 'no' if the user answers the assistant's confirmation question, else 'none'.\n\n"
            "Conversation so far:\n{history}",
        ),
        ("human", "{message}"),
    ]
)


def format_history(history: list[tuple[str, str]]) -> str:
    recent = history[-HISTORY_TURNS:]
    return "\n".join(f"{role}: {text}" for role, text in recent) or "(none)"


class LLMExtractor:
    """Turns one user message into a TurnAnalysis with the LLM's structured output."""

    def __init__(self, llm: BaseChatModel):
        self.chain = EXTRACT_PROMPT | llm.with_structured_output(TurnAnalysis)

    def analyze(self, history: list[tuple[str, str]], message: str) -> TurnAnalysis:
        return self.chain.invoke({"history": format_history(history), "message": message})


class ParkingRAGAgent:
    def __init__(
        self,
        llm: BaseChatModel | None = None,
        embeddings: Embeddings | None = None,
        extractor=None,
        admin_client: AdminAgentClient | None = None,
        sessions: SessionStore | None = None,
        guardrail: PIIGuardrail | None = None,
    ):
        if llm is None:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model=settings.OPENAI_MODEL, temperature=0)
        self.llm = llm
        self.sql_db = SQLDatabase()
        self.vector_db = VectorDatabase(embeddings=embeddings)
        self.retriever = self.vector_db.get_static_retriever()
        self.guardrail = guardrail or PIIGuardrail()
        self.extractor = extractor or LLMExtractor(llm)
        if admin_client is None and settings.ADMIN_AGENT_URL:
            admin_client = AdminAgentClient(settings.ADMIN_AGENT_URL, settings.ADMIN_AGENT_API_KEY or "")
        self.admin_client = admin_client
        self.sessions = sessions or SessionStore(settings.MAX_SESSIONS)
        self.answer_chain = ANSWER_PROMPT | self.llm | StrOutputParser()

    def _get_combined_context(self, query: str) -> str:
        """Static data from the vector DB (public documents only) + dynamic data from SQL."""
        static_docs = self.retriever.invoke(query)
        static_context = "\n".join(doc.page_content for doc in static_docs)
        dynamic_context = self.sql_db.get_dynamic_info(query)
        return f"Static Information:\n{static_context}\n\nDynamic Information:\n{dynamic_context}"

    def _rag_answer(self, question: str, history: list[tuple[str, str]]) -> str:
        return self.answer_chain.invoke(
            {"context": self._get_combined_context(question), "history": format_history(history), "question": question}
        )

    def _refresh_escalation(self, session: Session) -> str:
        """Check a pending escalation; return a status update to prepend, if any."""
        esc = session.escalation
        if not esc or esc["status"] != "PENDING" or self.admin_client is None:
            return ""
        try:
            status = self.admin_client.status(esc["request_id"])["status"]
        except AdminUnavailable:
            return ""
        if status == esc["status"]:
            return ""
        esc["status"] = status
        updates = {
            "APPROVED": "good news, it was approved by the administrator.",
            "REJECTED": "unfortunately, it was rejected by the administrator.",
            "TIMED_OUT": "the administrator did not respond in time; please try again.",
        }
        return f"Update on your reservation {esc['request_id']}: {updates.get(status, status)}\n\n"

    def _hand_off(self, session: Session) -> tuple[str, bool]:
        """Send a confirmed reservation to the admin agent. Returns (reply, handed_off)."""
        state = session.reservation
        if self.admin_client is None:
            return "Thank you, your reservation details are confirmed.", True
        try:
            esc = self.admin_client.escalate(state.name, state.car_number, state.reservation_period)
        except AdminUnavailable as exc:
            logger.error("Escalation failed: %s", exc)
            state.status = "awaiting_confirmation"
            return (
                "I could not reach the parking administrator right now. "
                "Please try again later by answering 'yes'.",
                False,
            )
        session.escalation = {"request_id": esc["request_id"], "status": esc["status"]}
        return (
            f"Your reservation request {esc['request_id']} has been sent to the parking administrator "
            "for approval. I will let you know the decision here.",
            True,
        )

    def chat(self, message: str, session_id: str | None = None) -> dict:
        session = self.sessions.get(session_id)

        # 1. Input guardrail: sensitive data never reaches the LLM or the history
        if self.guardrail.contains_sensitive_data(message):
            return self._result(session, SECURITY_ALERT)

        prefix = self._refresh_escalation(session)

        # 2. Reservation flow or RAG answer
        flow = apply_turn(session.reservation, self.extractor.analyze(session.history, message))
        session.reservation = flow.state
        if flow.reply is not None:
            reply = flow.reply
        else:
            reply = self._rag_answer(message, session.history)
            if flow.state.status == "collecting":
                reply += "\n\n" + QUESTIONS[flow.state.missing()[0]]
            elif flow.state.status == "awaiting_confirmation":
                reply += "\n\n" + summary(flow.state)

        handed_off = False
        if flow.state.status == "confirmed":
            reply, handed_off = self._hand_off(session)

        # 3. Output guardrail
        reply = self.guardrail.analyze_and_mask(prefix + reply)
        session.history += [("user", message), ("assistant", reply)]
        result = self._result(session, reply)
        if handed_off:
            session.reservation = ReservationState()
        return result

    def _result(self, session: Session, reply: str) -> dict:
        return {
            "response": reply,
            "session_id": session.id,
            "reservation": session.reservation.as_dict(),
            "escalation": dict(session.escalation) if session.escalation else None,
        }

    def generate_response(self, user_input: str) -> str:
        """Single-message interface kept for backward compatibility."""
        return self.chat(user_input)["response"]
