import contextlib
import logging

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from core.rag_agent import ParkingRAGAgent

logger = logging.getLogger("chatbot_api")

_agent: ParkingRAGAgent | None = None


def get_agent() -> ParkingRAGAgent:
    """The agent is created on first use (not at import), so importing the app needs no API key."""
    global _agent
    if _agent is None:
        _agent = ParkingRAGAgent()
    return _agent


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    get_agent()  # warm up: build the vector index and load models before the first request
    yield


app = FastAPI(title="Parking Chatbot", version="2.0", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str = Field(..., max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be empty")
        return value


class Reservation(BaseModel):
    name: str | None
    car_number: str | None
    reservation_period: str | None
    status: str


class ChatResponse(BaseModel):
    response: str
    session_id: str
    reservation: Reservation
    escalation: dict | None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest, agent: ParkingRAGAgent = Depends(get_agent)):
    try:
        return agent.chat(request.message, request.session_id)
    except Exception as exc:
        logger.exception("Chat failed")
        raise HTTPException(status_code=500, detail="The assistant is temporarily unavailable.") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
