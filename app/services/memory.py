"""Redis-backed memory: conversation history and in-progress booking details per session."""
import json
from typing import TypedDict

import redis

from app.core.exceptions import ExternalServiceError


class ChatMessage(TypedDict):
    role: str  # "user" or "assistant"
    content: str


class ChatMemory:
    def __init__(self, client: redis.Redis, max_messages: int, ttl_seconds: int) -> None:
        self._client = client
        self._max_messages = max_messages
        self._ttl = ttl_seconds

    # --- low-level helpers -------------------------------------------------
    def _read(self, key: str):
        try:
            raw = self._client.get(key)
        except redis.RedisError as exc:
            raise ExternalServiceError(f"Cannot reach Redis: {exc}") from exc
        return json.loads(raw) if raw else None

    def _write(self, key: str, value) -> None:
        try:
            self._client.set(key, json.dumps(value), ex=self._ttl)
        except redis.RedisError as exc:
            raise ExternalServiceError(f"Cannot reach Redis: {exc}") from exc

    def _remove(self, key: str) -> None:
        try:
            self._client.delete(key)
        except redis.RedisError as exc:
            raise ExternalServiceError(f"Cannot reach Redis: {exc}") from exc

    @staticmethod
    def _history_key(session_id: str) -> str:
        return f"chat:{session_id}:history"

    @staticmethod
    def _booking_key(session_id: str) -> str:
        return f"chat:{session_id}:booking"

    # --- conversation history ---------------------------------------------
    def get_history(self, session_id: str) -> list[ChatMessage]:
        return self._read(self._history_key(session_id)) or []

    def append_messages(self, session_id: str, *messages: ChatMessage) -> None:
        history = self.get_history(session_id) + list(messages)
        self._write(self._history_key(session_id), history[-self._max_messages :])

    # --- booking in progress ----------------------------------------------
    def get_booking_state(self, session_id: str) -> dict[str, str] | None:
        """None = no booking in progress. {} = booking started, nothing collected yet."""
        return self._read(self._booking_key(session_id))

    def save_booking_state(self, session_id: str, state: dict[str, str]) -> None:
        self._write(self._booking_key(session_id), state)

    def clear_booking_state(self, session_id: str) -> None:
        self._remove(self._booking_key(session_id))

    # --- whole session -----------------------------------------------------
    def clear_session(self, session_id: str) -> None:
        self._remove(self._history_key(session_id))
        self._remove(self._booking_key(session_id))
