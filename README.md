# Parking Space Reservation Chatbot – Stage 1: RAG System & Chatbot

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C.svg)](https://www.langchain.com/)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-yellow.svg)](https://github.com/facebookresearch/faiss)
[![CI Pipeline](https://github.com/EminnKurtt/parking-chatbot-stage1/actions/workflows/ci.yml/badge.svg)](https://github.com/EminnKurtt/parking-chatbot-stage1/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Stage 1 of the **Parking Space Reservation Chatbot**: a chatbot built on **Retrieval-Augmented Generation (RAG)** with **LangChain**. It answers questions about the parking (location, prices, working hours, availability, rules), collects reservation details from the user over several messages and protects sensitive data with a two-layer guardrail.

| Stage | Repository | Role |
|---|---|---|
| **1** | **this repo** | **RAG chatbot, collects reservation details** |
| 2 | [parking-admin-agent-STAGE2](https://github.com/EminnKurtt/parking-admin-agent-STAGE2) | Human-in-the-loop admin agent |
| 3 | [parking-mcp-server-STAGE3](https://github.com/EminnKurtt/parking-mcp-server-STAGE3) | MCP server that records approved reservations |
| 4 | [parking-orchestrator-STAGE4](https://github.com/EminnKurtt/parking-orchestrator-STAGE4) | LangGraph orchestration of all components |

---

## Features

| Requirement | Implementation |
|---|---|
| RAG architecture | LangChain chain: retrieve → prompt with context + recent conversation → `gpt-4o-mini` |
| Vector database | **FAISS** with OpenAI embeddings for **static** data (location, booking process, rules…) from `data/static_docs.json` |
| Dynamic data | **SQLite** for **dynamic** data (working hours, price per hour, available spots) |
| Provide information | Questions are answered from the combined static + dynamic context |
| Collect reservation inputs | Multi-turn slot filling: full name (name + surname), car number, reservation period, then a yes/no confirmation |
| Guard rails | Regex + Luhn checksum **and** Microsoft Presidio with the pre-trained spaCy NLP model `en_core_web_sm`; internal documents in the vector DB are never retrieved |
| Evaluation | Recall@K and Precision@K on a labelled question set + p50/p95 latency ([report](evaluation/report.md)) |

## Architecture

```mermaid
flowchart TD
    U([User]) -->|POST /chat| API[FastAPI /chat]
    API --> G1{Input guardrail<br/>card / phone / e-mail / SSN?}
    G1 -- yes --> ALERT[Security alert<br/>nothing stored, LLM not called]
    G1 -- no --> X[LLM extraction<br/>intent + name / car / period / yes-no]
    X --> F{Reservation flow<br/>core/reservation.py}
    F -- info question --> R[Retriever]
    subgraph Hybrid retrieval
        R --> V[(FAISS<br/>public static docs)]
        R --> S[(SQLite<br/>hours, price, spots)]
    end
    V --> P[Prompt: context + conversation]
    S --> P
    P --> LLM[gpt-4o-mini]
    F -- missing field --> Q[Ask next field]
    F -- all fields --> C[Ask for confirmation]
    F -- confirmed --> H{ADMIN_AGENT_URL set?}
    H -- yes --> A[Escalate to Stage 2<br/>admin agent]
    H -- no --> D[Return confirmed details]
    LLM --> G2[Output guardrail<br/>mask sensitive data]
    Q --> G2
    C --> G2
    A --> G2
    D --> G2
    G2 --> API
```

## Example Dialogue (illustrative)

```text
User: Where are you located and how much is it per hour?
Bot:  We are at 123 Main Street, Downtown (entrance on Oak Avenue). The price is $5.0 per hour and 42 spots are available.
User: I'd like to reserve a spot.
Bot:  May I have your full name (name and surname)?
User: Jane Doe
Bot:  What is your car number (license plate)?
User: 34-ABC-789, tomorrow from 9:00 to 17:00
Bot:  Please confirm: Name: Jane Doe, Car: 34-ABC-789, Period: tomorrow from 9:00 to 17:00. Shall I send it for approval? (yes/no)
User: yes
Bot:  Your reservation request REQ-1AA029CD has been sent to the parking administrator for approval. I will let you know the decision here.
User: Is there EV charging?
Bot:  Update on your reservation REQ-1AA029CD: good news, it was approved by the administrator.
      Yes, there are 12 EV charging stations on level -1 ...
```

## Project Structure

```text
parking-chatbot-stage1/
├── app/main.py                 # FastAPI: POST /chat, GET /health
├── core/
│   ├── rag_agent.py            # ParkingRAGAgent: guardrails, extraction, RAG answer, hand-off
│   ├── reservation.py          # Slot-filling rules (pure logic) + TurnAnalysis schema
│   ├── sessions.py             # In-memory sessions (history, reservation draft, escalation)
│   ├── admin_client.py         # Client for the Stage 2 admin agent service
│   └── config.py               # Settings from environment variables
├── database/
│   ├── vector_db.py            # FAISS store, public-only retriever
│   └── sql_db.py               # SQLite dynamic data
├── data/static_docs.json       # Static knowledge base (public + internal documents)
├── guardrails/pii_filter.py    # Regex + Luhn + Presidio/spaCy guardrail
├── evaluation/
│   ├── dataset.json            # 16 labelled questions
│   ├── metrics.py              # Recall@K, Precision@K, percentiles
│   ├── evaluate_rag.py         # Runs the evaluation, writes report.md / report.json
│   └── report.md               # Latest evaluation results
├── tests/                      # pytest suite (no OpenAI key needed)
├── Dockerfile
└── .github/workflows/ci.yml
```

## Setup

Requirements: Python 3.11 and an OpenAI API key.

```bash
git clone https://github.com/EminnKurtt/parking-chatbot-stage1.git
cd parking-chatbot-stage1
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1    Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env        # Windows: Copy-Item .env.example .env
```

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | **Required.** Embeddings and chat model |
| `OPENAI_MODEL` | Chat model, default `gpt-4o-mini` |
| `ADMIN_AGENT_URL`, `ADMIN_AGENT_API_KEY` | Optional. Stage 2 admin agent service; when empty the chatbot only collects and confirms the details |

## Running

```bash
uvicorn app.main:app --port 8000          # Swagger UI: http://localhost:8000/docs
# or
docker build -t parking-chatbot .
docker run -p 8000:8000 --env-file .env parking-chatbot
```

### API

`POST /chat`

```json
{"message": "I'd like to reserve a spot", "session_id": null}
```

Response (send `session_id` back with the next message to continue the conversation):

```json
{
  "response": "May I have your full name (name and surname)?",
  "session_id": "6f1c2d0e9b8a4f7e8d6c5b4a3f2e1d0c",
  "reservation": {"name": null, "car_number": null, "reservation_period": null, "status": "collecting"},
  "escalation": null
}
```

`reservation.status` is `none`, `collecting`, `awaiting_confirmation` or `confirmed`. `escalation` holds `{request_id, status}` once a reservation was sent to the administrator.

## Data Protection (Guard Rails)

| Layer | Technology | Purpose |
|---|---|---|
| Input guardrail | Regex (+ Luhn checksum for card numbers) and Presidio with spaCy `en_core_web_sm` | Messages with card numbers, phone numbers, e-mail addresses or SSNs are rejected before they reach the LLM or the conversation history |
| Vector DB access control | Document labels `public` / `internal` + retriever filter | Internal documents (staff gate code, private staff contacts) are stored but can never be retrieved |
| Output guardrail | Same detectors | Any sensitive value in a generated answer is masked (`<PHONE_NUMBER>`, …) |

Only these sensitive types are masked: names, the parking address and dates stay readable, because the conversation and the reservation need them. If the spaCy model is not available the guardrail keeps working with the regex layer.

## Evaluation

```bash
python -m evaluation.evaluate_rag      # needs OPENAI_API_KEY
```

- **Retrieval accuracy:** for each of the 16 labelled questions in `evaluation/dataset.json`, the retrieved document ids are compared with the relevant ids → mean **Recall@K** and **Precision@K** for K = 2 and 3.
- **Performance:** latency (p50 / p95 / max) of retrieval alone and of a full chatbot answer.

Results are written to [`evaluation/report.md`](evaluation/report.md).

## Testing

```bash
pytest -v
```

Tests use fake LLMs and fake embeddings, so they need no API key. Tests marked `live` call OpenAI and run only when `OPENAI_API_KEY` is set.

| File | Covers |
|---|---|
| `test_guardrails.py` | Card/phone/e-mail/SSN detection and masking, Luhn, names/addresses/dates untouched, regex-only mode |
| `test_vector_db.py` | Index creation, internal documents never retrieved, document ids, live retrieval |
| `test_sql_db.py` | Dynamic data table and query |
| `test_reservation.py` | Slot filling order, surname check, confirmation yes/no, corrections, invalid values |
| `test_sessions.py` | Session creation, caller-chosen ids, eviction |
| `test_rag_agent.py` | RAG answer, full dialogue with one escalation, admin down, status updates, blocked input |
| `test_admin_client.py` | Stage 2 client success and errors |
| `test_api.py` | `/chat` round trip with session, validation |
| `test_metrics.py` | Recall@K, Precision@K, percentiles |

## CI/CD

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request to `main`: Python 3.11, dependencies + spaCy model, the full test suite (no secrets required), then a Docker image build.

## Limitations

- Sessions are kept in memory and are lost on restart.
- Making a reservation does not change the number of available spots.

## License

[MIT](LICENSE)
