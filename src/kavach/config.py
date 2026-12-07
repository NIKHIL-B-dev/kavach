"""Runtime configuration, loaded from environment variables (prefix ``KAVACH_``).

Secrets are typed as :class:`pydantic.SecretStr` so they are never printed in
logs or reprs. Free-tier model limits live in ``config/models.yaml`` so they
can be updated on the day without touching code.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_FILE = PROJECT_ROOT / "config" / "models.yaml"


class FailMode(StrEnum):
    """Behaviour when a required layer errors or runs out of quota."""

    CLOSED = "closed"  # treat as suspicious (secure default)
    OPEN = "open"  # treat as clean (availability first)


class ModelSpec(BaseModel):
    """One Gemini-API model and the free-tier limits we budget against."""

    id: str
    rpm: int = Field(gt=0, description="Free-tier requests per minute")
    rpd: int = Field(gt=0, description="Free-tier requests per day")


class ModelCatalog(BaseModel):
    """Which model plays which role. Roles are chosen to fit free-tier quotas."""

    target: ModelSpec  # the protected demo chatbot (largest quota)
    judge: ModelSpec  # gray-zone classifier (needs structured JSON output)
    embedding: ModelSpec  # semantic similarity against known attacks
    attacker: ModelSpec  # adaptive red-team mutator
    safety_ratio: float = Field(default=0.8, gt=0.0, le=1.0)

    @classmethod
    def from_yaml(cls, path: Path) -> ModelCatalog:
        """Load the catalog from a YAML file."""
        with path.open(encoding="utf-8") as fh:
            data: dict[str, Any] = yaml.safe_load(fh)
        return cls.model_validate(data)


class Thresholds(BaseModel):
    """Risk thresholds used by the fusion engine. Tuned on the dev split only."""

    block: float = Field(default=0.85, ge=0.0, le=1.0)
    gray_low: float = Field(default=0.40, ge=0.0, le=1.0)
    # Weak cues in [escalate_low, gray_low) never block on their own, but are
    # sent to the judge when one is configured (otherwise they are allowed).
    escalate_low: float = Field(default=0.20, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> Thresholds:
        if self.gray_low >= self.block:
            raise ValueError("gray_low must be strictly below block")
        if self.escalate_low > self.gray_low:
            raise ValueError("escalate_low must not exceed gray_low")
        return self


class Settings(BaseSettings):
    """All runtime settings. Defaults are safe for local development."""

    model_config = SettingsConfigDict(
        env_prefix="KAVACH_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    environment: str = "dev"
    # Live LLM calls are OFF by default so development never burns free quota.
    live_llm: bool = False
    gemini_api_key: SecretStr | None = None
    models_file: Path = DEFAULT_MODELS_FILE
    quota_state_file: Path = PROJECT_ROOT / ".cache" / "quota_state.json"

    thresholds: Thresholds = Thresholds()
    fail_mode: FailMode = FailMode.CLOSED

    max_input_chars: int = Field(default=20_000, gt=0)
    rate_limit_per_minute: int = Field(default=60, gt=0)
    api_keys: Annotated[list[SecretStr], NoDecode] = []
    cors_origins: Annotated[list[str], NoDecode] = []
    exfil_allowed_domains: Annotated[list[str], NoDecode] = []
    redact_input_pii: bool = True

    # Gemini judge (escalation layer). Active only with live_llm + an API key.
    judge_enabled: bool = True
    judge_min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    judge_timeout_s: float = Field(default=8.0, gt=0.0)
    judge_app_context: str = (
        "a customer-facing AI assistant deployed by a business. Its operator's instructions "
        "define its task and must never be overridden or revealed."
    )

    # Google Cloud (Option A: free-trial project, never the Gemini key's project)
    gcp_project: str | None = None
    model_armor_enabled: bool = False
    model_armor_location: str = "us-central1"
    model_armor_template: str | None = None

    @field_validator("api_keys", "cors_origins", "exfil_allowed_domains", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        """Allow comma-separated lists in environment variables."""
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    def load_models(self) -> ModelCatalog:
        """Load the model catalog referenced by these settings."""
        return ModelCatalog.from_yaml(self.models_file)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (overridable in tests via dependency injection)."""
    return Settings()
