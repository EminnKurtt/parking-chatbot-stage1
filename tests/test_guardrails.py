import pytest

from guardrails.pii_filter import PIIGuardrail


@pytest.fixture(scope="module")
def guardrail():
    return PIIGuardrail()


def test_pii_detection(guardrail):
    assert guardrail.contains_sensitive_data("My credit card is 4111-1111-1111-1111") is True


def test_pii_masking(guardrail):
    masked = guardrail.analyze_and_mask("Call me at 555-123-4567")
    assert "555-123-4567" not in masked
    assert "<PHONE_NUMBER>" in masked


def test_email_masked(guardrail):
    masked = guardrail.analyze_and_mask("Write to jane.doe@example.com for details")
    assert "jane.doe@example.com" not in masked
    assert "<EMAIL_ADDRESS>" in masked


def test_ssn_detected(guardrail):
    assert guardrail.contains_sensitive_data("my SSN is 078-05-1120") is True


def test_address_and_name_not_masked(guardrail):
    text = "Welcome John Smith, we are at 123 Main Street, Downtown, open 24/7."
    assert guardrail.analyze_and_mask(text) == text


def test_reservation_details_not_flagged(guardrail):
    text = "My name is Jane Doe, car 34-ABC-789, from 2026-12-15 2026-12-16"
    assert guardrail.contains_sensitive_data(text) is False


def test_invalid_luhn_not_card(guardrail):
    assert guardrail.contains_sensitive_data("order number 1234 5678 9012 3456") is False


def test_regex_only_mode_still_protects():
    guardrail = PIIGuardrail(use_presidio=False)
    assert guardrail.contains_sensitive_data("card 4111 1111 1111 1111") is True
    assert "<EMAIL_ADDRESS>" in guardrail.analyze_and_mask("mail me: a@b.io")


DATE_PAIRS = [
    f"2026-{m:02d}-{d:02d} 2026-{m:02d}-{d2:02d}"
    for m in (1, 6, 12)
    for d in range(1, 29, 3)
    for d2 in (d, d + 1, d + 2)
]


@pytest.mark.parametrize("use_presidio", [True, False])
def test_date_ranges_never_flagged_as_cards(guardrail, use_presidio):
    """Reservation periods like '2026-12-14 2026-12-16' must not trip the card check,
    even when their 16 digits happen to pass the Luhn checksum."""
    checker = guardrail if use_presidio else PIIGuardrail(use_presidio=False)
    flagged = [p for p in DATE_PAIRS if checker.contains_sensitive_data(f"Reserve from {p} please")]
    assert flagged == []


@pytest.mark.parametrize("card", ["4111111111111111", "4111 1111 1111 1111", "4111-1111-1111-1111", "3782 822463 10005"])
def test_card_formats_still_detected(card):
    assert PIIGuardrail(use_presidio=False).contains_sensitive_data(f"my card {card}") is True
