"""Gemini chat model wrapper: plain text answers and JSON answers."""
import json
import re
from typing import Protocol

from google import genai
from google.genai import types

from app.core.exceptions import ExternalServiceError
from app.services.memory import ChatMessage


class LLM(Protocol):
    def generate_text(self, system_instruction: str, messages: list[ChatMessage]) -> str: ...

    def generate_json(self, system_instruction: str, prompt: str) -> dict: ...


def parse_json_object(text: str) -> dict:
    """Parse JSON from a model reply. Tolerates ```json fences. Returns {} if unusable."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


class GeminiLLM:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = genai.Client(api_key=api_key) if api_key else None
        self._model = model

    def _generate(self, contents: list[types.Content], config: types.GenerateContentConfig) -> str:
        if self._client is None:
            raise ExternalServiceError("GEMINI_API_KEY is not set. Add it to your .env file.")
        try:
            response = self._client.models.generate_content(
                model=self._model, contents=contents, config=config
            )
        except Exception as exc:
            raise ExternalServiceError(f"Gemini request failed: {exc}") from exc
        if not response.text:
            raise ExternalServiceError("Gemini returned an empty response (it may have been blocked).")
        return response.text

    @staticmethod
    def _to_contents(messages: list[ChatMessage]) -> list[types.Content]:
        # Gemini calls the assistant role "model".
        return [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part(text=m["content"])],
            )
            for m in messages
        ]

    def generate_text(self, system_instruction: str, messages: list[ChatMessage]) -> str:
        config = types.GenerateContentConfig(system_instruction=system_instruction, temperature=0.2)
        return self._generate(self._to_contents(messages), config).strip()

    def generate_json(self, system_instruction: str, prompt: str) -> dict:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0,
            response_mime_type="application/json",
        )
        contents = self._to_contents([{"role": "user", "content": prompt}])
        return parse_json_object(self._generate(contents, config))
