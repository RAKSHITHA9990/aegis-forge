import os
import re
import time
from typing import Type, TypeVar
import instructor
import litellm
from instructor.exceptions import InstructorRetryException
from pydantic import BaseModel
from tenacity import RetryCallState, retry, retry_if_exception, stop_after_attempt
from forge.core.config import AgentModelConfig, settings

T = TypeVar("T", bound=BaseModel)

# Silence verbose LiteLLM debug banners in CLI output
litellm.suppress_debug_info = True
litellm.drop_params = True


def _is_retryable(exc: BaseException) -> bool:
    """Retry transient network/rate-limit errors and recoverable JSON parse failures."""
    if isinstance(
        exc,
        (
            litellm.RateLimitError,
            litellm.ServiceUnavailableError,
            litellm.APIConnectionError,
            litellm.Timeout,
        ),
    ):
        return True
    if isinstance(exc, InstructorRetryException):
        text = str(exc).lower()
        non_retryable = (
            "authenticationerror",
            "invalid_api_key",
            "notfounderror",
            "context_length_exceeded",
        )
        return not any(marker in text for marker in non_retryable)
    return False


def _parse_retry_after_seconds(exc: BaseException | None) -> float | None:
    """Extract provider-requested cooldown (e.g. Groq's 'Please try again in 12.77s')."""
    if exc is None:
        return None
    parts = [str(exc)]
    if exc.__cause__ is not None:
        parts.append(str(exc.__cause__))
    combined = " ".join(parts)

    if match := re.search(r"try again in\s+(\d+)m([0-9.]+)s", combined, re.IGNORECASE):
        return int(match.group(1)) * 60 + float(match.group(2)) + 1.5
    if match := re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", combined, re.IGNORECASE):
        return float(match.group(1)) + 1.5
    if match := re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)ms", combined, re.IGNORECASE):
        return (float(match.group(1)) / 1000.0) + 1.0
    return None


def _wait_strategy(retry_state: RetryCallState) -> float:
    """Sleep for the provider's exact retry window, or fall back to exponential backoff."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    retry_after = _parse_retry_after_seconds(exc)
    if retry_after is not None:
        return min(retry_after, 65.0)
    attempt = max(1, retry_state.attempt_number)
    return min(30.0, float(2 ** (attempt + 1)))


class LLMCallMetrics(BaseModel):
    """Telemetry captured on every single LLM invocation."""
    agent_role: str
    provider: str
    model: str
    latency_ms: float


class ModelGateway:
    """Single entry point for all LLM calls across all agents."""

    def __init__(self) -> None:
        self._configure_environment()
        # MD_JSON avoids Groq's strict server-side json_validate_failed 400s on reasoning models
        self.client = instructor.from_litellm(litellm.completion, mode=instructor.Mode.MD_JSON)
        self.call_history: list[LLMCallMetrics] = []

    def _configure_environment(self) -> None:
        """Export validated SecretStr keys to env vars expected by LiteLLM."""
        if settings.gemini_api_key:
            os.environ["GEMINI_API_KEY"] = settings.gemini_api_key.get_secret_value()
        if settings.groq_api_key:
            os.environ["GROQ_API_KEY"] = settings.groq_api_key.get_secret_value()
        os.environ["OLLAMA_API_BASE"] = settings.ollama_base_url

    def _format_model_id(self, cfg: AgentModelConfig) -> str:
        """Converts config provider + model_name into LiteLLM routing string."""
        if cfg.provider == "gemini":
            return f"gemini/{cfg.model_name}"
        if cfg.provider == "groq":
            return f"groq/{cfg.model_name}"
        if cfg.provider == "ollama":
            return f"ollama_chat/{cfg.model_name}"
        raise ValueError(f"Unsupported provider: {cfg.provider}")

    @retry(
        stop=stop_after_attempt(6),
        wait=_wait_strategy,
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    def generate_structured(
        self,
        agent_role: str,
        model_cfg: AgentModelConfig,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
    ) -> T:
        """Executes an LLM call and guarantees a validated Pydantic instance."""
        model_id = self._format_model_id(model_cfg)
        start = time.perf_counter()

        result: T = self.client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_model=response_schema,
            temperature=model_cfg.temperature,
            max_retries=2,
        )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        self.call_history.append(
            LLMCallMetrics(
                agent_role=agent_role,
                provider=model_cfg.provider,
                model=model_cfg.model_name,
                latency_ms=elapsed_ms,
            )
        )
        return result

    @retry(
        stop=stop_after_attempt(6),
        wait=_wait_strategy,
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    def generate_text(
        self,
        agent_role: str,
        model_cfg: AgentModelConfig,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Executes a raw text/code completion without JSON schema wrapping."""
        model_id = self._format_model_id(model_cfg)
        start = time.perf_counter()

        response = litellm.completion(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=model_cfg.temperature,
        )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        self.call_history.append(
            LLMCallMetrics(
                agent_role=agent_role,
                provider=model_cfg.provider,
                model=model_cfg.model_name,
                latency_ms=elapsed_ms,
            )
        )
        return (response.choices[0].message.content or "").strip()