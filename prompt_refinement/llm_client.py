"""
LLM client for the prompt refinement package.

This is a lightly adapted copy of `dia/prompt_handler/llm_client.py` so that
the refinement package is self-contained.
"""

import json
import re
from typing import Any, Optional

from openai import OpenAI

from .settings import settings
from .logger import get_logger

logger = get_logger(__name__)


class LLMClient:
    """Client for LLM interactions via OpenRouter (or another OpenAI-compatible endpoint)."""

    def __init__(self, model: Optional[str] = None, temperature: Optional[float] = None) -> None:
        self.client = OpenAI(
            base_url=settings.OPENROUTER_BASE_URL,
            api_key=settings.OPENROUTER_API_KEY,
        )
        self.model = model or settings.OPENROUTER_MODEL
        self.temperature = temperature or settings.TEMPERATURE

        logger.info(f"LLMClient initialized with model: {self.model}")

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
    ) -> str:
        """Send a chat completion request to the LLM and return the raw text."""

        temp = temperature if temperature is not None else self.temperature
        logger.debug(f"Sending chat request with {len(messages)} messages")

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temp,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        try:
            response = self.client.chat.completions.create(**kwargs)
            if response and response.choices:
                content = response.choices[0].message.content
                if content:
                    logger.debug(f"Received response: {content[:100]}...")
                    return content
            logger.warning("LLM returned empty response")
            return ""
        except Exception as exc:  # noqa: BLE001
            logger.error(f"LLM request failed: {exc}")
            raise

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
    ) -> dict[str, Any]:
        """Send a chat request expecting JSON and parse the response."""

        content = self.chat(
            messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        return self._extract_json(content)

    def _extract_json(self, content: str) -> dict[str, Any]:
        """Extract JSON from an LLM response, handling fenced code blocks."""

        if not content:
            return {}

        fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL)
        if fenced:
            content = fenced.group(1).strip()

        start_candidates = [idx for idx in (content.find("{"), content.find("[")) if idx != -1]
        if start_candidates:
            start = min(start_candidates)
            content = content[start:]

        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse JSON: {exc}")
            logger.debug(f"Content was: {content[:200]}")
            return {}


def get_llm_client(model: Optional[str] = None, temperature: Optional[float] = None) -> LLMClient:
    """Convenience factory for an LLM client."""

    return LLMClient(model=model, temperature=temperature)

