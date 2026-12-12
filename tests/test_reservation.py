from core.reservation import ReservationState, TurnAnalysis, apply_turn


def analysis(intent="reserve", name=None, car=None, period=None, confirmation="none"):
    return TurnAnalysis(
        intent=intent, name=name, car_number=car, reservation_period=period, confirmation=confirmation
    )


def test_info_question_returns_none_reply():
    result = apply_turn(ReservationState(), analysis(intent="info"))
    assert result.reply is None
    assert result.state.status == "none"


def test_collects_fields_in_order():
    result = apply_turn(ReservationState(), analysis())
    assert result.state.status == "collecting"
    assert "name" in result.reply.lower()

    result = apply_turn(result.state, analysis(name="Jane Doe"))
    assert result.state.name == "Jane Doe"
    assert "car number" in result.reply.lower()

    result = apply_turn(result.state, analysis(car="34-ABC-789"))
    assert "period" in result.reply.lower()


def test_single_word_name_asks_surname():
    result = apply_turn(ReservationState(), analysis(name="Jane"))
    assert result.state.name is None
    assert "surname" in result.reply.lower()


def test_all_fields_asks_confirmation():
    result = apply_turn(ReservationState(), analysis(name="Jane Doe", car="34-ABC-789", period="Tomorrow 9-17"))
    assert result.state.status == "awaiting_confirmation"
    assert "Jane Doe" in result.reply and "34-ABC-789" in result.reply and "Tomorrow 9-17" in result.reply
    assert "yes/no" in result.reply


def test_yes_confirms():
    state = ReservationState("Jane Doe", "34-ABC-789", "Tomorrow 9-17", "awaiting_confirmation")
    result = apply_turn(state, analysis(intent="other", confirmation="yes"))
    assert result.state.status == "confirmed"


def test_no_returns_to_collecting():
    state = ReservationState("Jane Doe", "34-ABC-789", "Tomorrow 9-17", "awaiting_confirmation")
    result = apply_turn(state, analysis(intent="other", confirmation="no"))
    assert result.state.status == "collecting"
    assert "change" in result.reply.lower()


def test_correction_while_awaiting_confirmation_reasks():
    state = ReservationState("Jane Doe", "34-ABC-789", "Tomorrow 9-17", "awaiting_confirmation")
    result = apply_turn(state, analysis(car="06-XYZ-11"))
    assert result.state.car_number == "06-XYZ-11"
    assert result.state.status == "awaiting_confirmation"
    assert "06-XYZ-11" in result.reply


def test_invalid_field_rejected():
    result = apply_turn(ReservationState(), analysis(name="Jane|Doe"))
    assert result.state.name is None
    assert "name" in result.reply.lower()


def test_info_question_during_collection_keeps_state():
    state = ReservationState(name="Jane Doe", status="collecting")
    result = apply_turn(state, analysis(intent="info"))
    assert result.reply is None
    assert result.state.status == "collecting"
    assert result.state.name == "Jane Doe"


def test_yes_with_repeated_known_fields_confirms():
    """The extractor often repeats the already-known details when the user answers 'yes'."""
    state = ReservationState("Jane Doe", "34-ABC-789", "Tomorrow 9-17", "awaiting_confirmation")
    result = apply_turn(
        state, analysis(name="Jane Doe", car="34-ABC-789", period="Tomorrow 9-17", confirmation="yes")
    )
    assert result.state.status == "confirmed"
