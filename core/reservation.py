"""Reservation slot filling: collects name, car number and reservation period
over several messages and asks the user to confirm before hand-off.

This module is pure logic (no LLM, no I/O): the LLM only extracts a
`TurnAnalysis` from each message, the rules below decide what happens.
"""
from dataclasses import asdict, dataclass, replace
from typing import Literal

from pydantic import BaseModel, Field

FIELD_LIMITS = {"name": 100, "car_number": 20, "reservation_period": 100}
FIELD_ORDER = ("name", "car_number", "reservation_period")
QUESTIONS = {
    "name": "May I have your full name (name and surname)?",
    "car_number": "What is your car number (license plate)?",
    "reservation_period": "For which period would you like to reserve (date and time from-to)?",
}

ReservationStatus = Literal["none", "collecting", "awaiting_confirmation", "confirmed"]


class TurnAnalysis(BaseModel):
    """What the LLM extracts from one user message."""

    intent: Literal["info", "reserve", "other"] = Field(
        description="info: a question about the parking; reserve: wants to book or gives booking details; other"
    )
    name: str | None = Field(default=None, description="Full name if the user gave it in this message")
    car_number: str | None = Field(default=None, description="License plate if given in this message")
    reservation_period: str | None = Field(default=None, description="Reservation period if given in this message")
    confirmation: Literal["yes", "no", "none"] = Field(
        default="none", description="yes/no if the user answers a confirmation question, otherwise none"
    )


@dataclass
class ReservationState:
    name: str | None = None
    car_number: str | None = None
    reservation_period: str | None = None
    status: ReservationStatus = "none"

    def as_dict(self) -> dict:
        return asdict(self)

    def missing(self) -> list[str]:
        return [field for field in FIELD_ORDER if getattr(self, field) is None]


@dataclass
class FlowResult:
    state: ReservationState
    reply: str | None  # None: not a reservation turn, answer with RAG


def validate_field(value: str, field: str) -> str:
    """Same rules as the admin agent and the MCP server, so accepted values can always be recorded."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("empty")
    if len(cleaned) > FIELD_LIMITS[field]:
        raise ValueError("too long")
    if "|" in cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("forbidden characters")
    if field == "name" and len(cleaned.split()) < 2:
        raise ValueError("surname missing")
    return cleaned


def summary(state: ReservationState) -> str:
    return (
        f"Please confirm: Name: {state.name}, Car: {state.car_number}, "
        f"Period: {state.reservation_period}. Shall I send it for approval? (yes/no)"
    )


def _same(new: str, current: str | None) -> bool:
    return current is not None and " ".join(new.split()).casefold() == " ".join(current.split()).casefold()


def apply_turn(state: ReservationState, analysis: TurnAnalysis) -> FlowResult:
    state = replace(state)
    problems: list[str] = []
    gave_details = False
    for field in FIELD_ORDER:
        value = getattr(analysis, field)
        if value is None:
            continue
        try:
            cleaned = validate_field(value, field)
        except ValueError as exc:
            gave_details = True
            if field == "name" and str(exc) == "surname missing":
                problems.append("Could you also tell me your surname?")
            else:
                problems.append(f"That {field.replace('_', ' ')} is not valid. {QUESTIONS[field]}")
            continue
        # The extractor often repeats details that are already known (e.g. on "yes"):
        # only a different value counts as new input.
        if _same(cleaned, getattr(state, field)):
            continue
        setattr(state, field, cleaned)
        gave_details = True

    in_progress = state.status in ("collecting", "awaiting_confirmation")
    if not (in_progress or analysis.intent == "reserve" or gave_details):
        return FlowResult(state, None)

    if state.status == "awaiting_confirmation" and not gave_details and not problems:
        if analysis.confirmation == "yes":
            state.status = "confirmed"
            return FlowResult(state, "Thank you, your reservation details are confirmed.")
        if analysis.confirmation == "no":
            state.status = "collecting"
            return FlowResult(state, "No problem. What would you like to change: name, car number or period?")
        if analysis.intent == "info":
            return FlowResult(state, None)
        return FlowResult(state, summary(state))

    if state.status != "awaiting_confirmation" and analysis.intent == "info" and not gave_details:
        return FlowResult(state, None)

    if problems:
        if state.status == "none":
            state.status = "collecting"
        return FlowResult(state, " ".join(problems))

    missing = state.missing()
    if missing:
        state.status = "collecting"
        return FlowResult(state, QUESTIONS[missing[0]])

    state.status = "awaiting_confirmation"
    return FlowResult(state, summary(state))
