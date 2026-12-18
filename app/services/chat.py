"""Orchestrates one chat turn: decide between answering a question and booking an interview."""
import json
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from sqlalchemy.orm import Session

from app.services import booking as booking_helpers
from app.services.llm import LLM
from app.services.memory import ChatMemory
from app.services.rag import RagService
from app.services.vector_store import RetrievedChunk

ANALYZE_SYSTEM_PROMPT = """You analyse the latest message of a user chatting with a document Q&A assistant that can also book interviews.
Reply with ONLY a JSON object with exactly these keys:
{"intent": "book_interview" | "cancel_booking" | "question", "name": string|null, "email": string|null, "date": "YYYY-MM-DD"|null, "time": "HH:MM"|null}

Rules:
- intent = "book_interview" if the user wants to schedule/book an interview, OR a booking is in progress and the message gives or answers booking details.
- intent = "cancel_booking" only if a booking is in progress and the user wants to stop or cancel it.
- intent = "question" for anything else (a question about documents, small talk, ...).
- Only extract values the user clearly gave in the LATEST message. Never invent values. Use null for anything not given.
- If the last assistant message asked for a specific detail and the user's message answers it, put the answer in that field.
- Convert dates to YYYY-MM-DD, using today's date to resolve words like "tomorrow" or "next Monday".
- Convert times to 24-hour HH:MM (for example "3 pm" -> "15:00")."""


@dataclass
class ChatResult:
    answer: str
    intent: str  # "question" or "booking"
    sources: list[RetrievedChunk] = field(default_factory=list)
    booking_id: int | None = None


class ChatService:
    def __init__(
        self,
        rag: RagService,
        memory: ChatMemory,
        llm: LLM,
        db: Session,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._rag = rag
        self._memory = memory
        self._llm = llm
        self._db = db
        self._today = today

    def handle(self, session_id: str, message: str, document_id: str | None = None) -> ChatResult:
        history = self._memory.get_history(session_id)
        booking_state = self._memory.get_booking_state(session_id)  # None = not booking
        analysis = self._analyze(message, history, booking_state)
        intent = analysis.get("intent")
        booking_in_progress = booking_state is not None

        if booking_in_progress and intent == "cancel_booking":
            self._memory.clear_booking_state(session_id)
            result = ChatResult("Okay, I've cancelled the booking. Let me know if you need anything else.", "booking")
        elif intent == "book_interview" or (booking_in_progress and intent != "question"):
            result = self._continue_booking(session_id, analysis, booking_state)
        else:
            result = self._answer_question(message, history, document_id, booking_state)

        # Remember this turn for the next request.
        self._memory.append_messages(
            session_id,
            {"role": "user", "content": message},
            {"role": "assistant", "content": result.answer},
        )
        return result

    def _analyze(self, message: str, history: list, booking_state: dict | None) -> dict:
        """One small LLM call that returns the intent and any booking details in the message."""
        last_assistant = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
        prompt = (
            f"Today's date: {self._today().isoformat()}\n"
            f"Booking in progress: {'yes' if booking_state is not None else 'no'}\n"
            f"Details collected so far: {json.dumps(booking_state or {})}\n"
            f"Last assistant message: {last_assistant}\n"
            f"Latest user message: {message}"
        )
        return self._llm.generate_json(ANALYZE_SYSTEM_PROMPT, prompt)

    def _answer_question(
        self, message: str, history: list, document_id: str | None, booking_state: dict | None
    ) -> ChatResult:
        rag_result = self._rag.answer(message, history, document_id)
        answer = rag_result.answer
        if booking_state is not None:  # gently return to the unfinished booking
            answer += "\n\nBy the way, we're still booking your interview. " + booking_helpers.next_question(booking_state)
        return ChatResult(answer, "question", sources=rag_result.sources)

    def _continue_booking(self, session_id: str, analysis: dict, booking_state: dict | None) -> ChatResult:
        started_now = booking_state is None
        state, errors = booking_helpers.apply_updates(booking_state or {}, analysis, self._today())

        if not booking_helpers.missing_fields(state):
            booking = booking_helpers.save_booking(self._db, session_id, state)
            self._memory.clear_booking_state(session_id)
            answer = (
                f"Your interview is booked! Booking #{booking.id}: {booking.name} ({booking.email}) "
                f"on {booking.interview_date.isoformat()} at {booking.interview_time.strftime('%H:%M')}."
            )
            return ChatResult(answer, "booking", booking_id=booking.id)

        self._memory.save_booking_state(session_id, state)
        parts = ["Happy to help you book an interview."] if started_now else []
        parts.extend(errors)
        parts.append(booking_helpers.next_question(state))
        return ChatResult(" ".join(parts), "booking")
