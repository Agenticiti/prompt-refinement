"""
Configuration for the prompt refinement package.

In the original DIA project this lived in `prompt_handler.config`. Here we keep
only the fields needed by the refinement pipeline so that the package can be
used independently.
"""

from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    OPENROUTER_BASE_URL: str = Field(
        "https://openrouter.ai/api/v1",
        description="Base URL for the OpenRouter-compatible chat endpoint.",
    )
    OPENROUTER_API_KEY: str = Field(
        "",
        description="API key for OpenRouter (or compatible) provider.",
    )
    OPENROUTER_MODEL: str = Field(
        "openai/gpt-4.1-mini",
        description="Default model identifier.",
    )
    TEMPERATURE: float = Field(
        0.3,
        description="Default sampling temperature.",
    )

    class Config:
        env_prefix = "PROMPT_REFINEMENT_"
        env_file = ".env"


settings = Settings()

