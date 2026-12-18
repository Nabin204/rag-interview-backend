"""Interview booking helpers: validate each field, track what is missing, save to the DB."""
import re
from datetime import date, datetime

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import AppError
from app.models.booking import Booking

FIELD_ORDER = ["name", "email", "date", "time"]

QUESTIONS = {
    "name": "What is your full name?",
    "email": "What is your email address?",
    "date": "What date would you like for the interview? (for example 2027-03-15 or 'next Monday')",
    "time": "What time works for you? (for example 14:30 or 3 pm)",
}

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# --- field validators: return the cleaned value or raise ValueError(message) ---
def clean_name(value: str) -> str:
    value = " ".join(value.split())
    if not 2 <= len(value) <= 100:
        raise ValueError("Please give me your full name (2 to 100 characters).")
    return value


def clean_email(value: str) -> str:
    value = value.strip().lower()
    if not EMAIL_PATTERN.match(value) or len(value) > 255:
        raise ValueError("That email address doesn't look valid.")
    return value


def clean_date(value: str, today: date) -> str:
    try:
        parsed = datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except ValueError:
        raise ValueError("I couldn't understand that date.") from None
    if parsed < today:
        raise ValueError("That date is in the past.")
    return parsed.isoformat()


def clean_time(value: str) -> str:
    try:
        parsed = datetime.strptime(value.strip(), "%H:%M")
    except ValueError:
        raise ValueError("I couldn't understand that time.") from None
    return parsed.strftime("%H:%M")


def apply_updates(
    state: dict[str, str], extracted: dict, today: date
) -> tuple[dict[str, str], list[str]]:
    """Merge newly extracted values into the booking state.

    Returns (new_state, error_messages). Invalid values are dropped, so the bot asks again.
    """
    new_state = dict(state)
    errors: list[str] = []
    cleaners = {
        "name": clean_name,
        "email": clean_email,
        "date": lambda v: clean_date(v, today),
        "time": clean_time,
    }
    for field_name in FIELD_ORDER:
        raw = extracted.get(field_name)
        if raw is None or str(raw).strip().lower() in {"", "null", "none"}:
            continue
        try:
            new_state[field_name] = cleaners[field_name](str(raw))
        except ValueError as exc:
            errors.append(str(exc))
    return new_state, errors


def missing_fields(state: dict[str, str]) -> list[str]:
    return [name for name in FIELD_ORDER if not state.get(name)]


def next_question(state: dict[str, str]) -> str:
    """Ask for ONE missing field only: the first one in FIELD_ORDER."""
    return QUESTIONS[missing_fields(state)[0]]


def save_booking(db: Session, session_id: str, state: dict[str, str]) -> Booking:
    booking = Booking(
        session_id=session_id,
        name=state["name"],
        email=state["email"],
        interview_date=datetime.strptime(state["date"], "%Y-%m-%d").date(),
        interview_time=datetime.strptime(state["time"], "%H:%M").time(),
    )
    try:
        db.add(booking)
        db.commit()
        db.refresh(booking)
    except SQLAlchemyError as exc:
        db.rollback()
        raise AppError("Could not save the booking. Please try again.") from exc
    return booking
