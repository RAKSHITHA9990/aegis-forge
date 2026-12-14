import os
import re
import time
from typing import Any, Type, TypeVar
import instructor
import litellm
from instructor.exceptions import InstructorRetryException
from pydantic import BaseModel
from tenacity import RetryCallState, retry, retry_if_exception, stop_after_attempt
from forge.core.config import AgentModelConfig, settings

try:
    from instructor.exceptions import IncompleteOutputException
except ImportError:  # pragma: no cover
    IncompleteOutputException = InstructorRetryException  # type: ignore[misc,assignment]

T = TypeVar("T", bound=BaseModel)

# Silence verbose LiteLLM debug banners in CLI output
litellm.suppress_debug_info = True
litellm.drop_params = True


def _is_retryable(exc: BaseException) -> bool:
    """Retry transient network/rate-limit errors, truncated outputs, and JSON parse failures."""
    if isinstance(exc, litellm.RateLimitError):
        # Fail fast on daily TPD quota exhaustion so checkpointed benchmarks pause cleanly
        if "tokens per day" in str(exc).lower():
            return False
        return True
    if isinstance(
        exc,
        (
            litellm.InternalServerError,
            litellm.ServiceUnavailableError,
            litellm.APIConnectionError,
            litellm.Timeout,
            IncompleteOutputException,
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
            "tokens per day",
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


def _extract_usage_and_cost(model_id: str, raw_response: Any) -> tuple[int, int, int, float]:
    """Extract (prompt_tokens, completion_tokens, total_tokens, cost_usd) safely."""
    usage = getattr(raw_response, "usage", None)
    if usage is None and isinstance(raw_response, dict):
        usage = raw_response.get("usage")

    def _get_int(obj: Any, key: str) -> int:
        if obj is None:
            return 0
        val = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, 0)
        return int(val or 0)

    prompt_tokens = _get_int(usage, "prompt_tokens")
    completion_tokens = _get_int(usage, "completion_tokens")
    total_tokens = _get_int(usage, "total_tokens") or (prompt_tokens + completion_tokens)

    cost_usd = 0.0
    if not model_id.startswith("ollama"):
        try:
            cost_usd = float(litellm.completion_cost(completion_response=raw_response) or 0.0)
        except Exception:
            cost_usd = 0.0

        if cost_usd == 0.0 and (prompt_tokens > 0 or completion_tokens > 0):
            try:
                p_cost, c_cost = litellm.cost_per_token(
                    model=model_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
                cost_usd = float(p_cost + c_cost)
            except Exception:
                cost_usd = 0.0

    return prompt_tokens, completion_tokens, total_tokens, cost_usd


class LLMCallMetrics(BaseModel):
    """Telemetry captured on every single LLM invocation."""
    agent_role: str
    provider: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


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

    def _record_metrics(
        self,
        agent_role: str,
        model_cfg: AgentModelConfig,
        model_id: str,
        start_time: float,
        raw_response: Any,
    ) -> None:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        prompt_t, completion_t, total_t, cost_usd = _extract_usage_and_cost(model_id, raw_response)
        self.call_history.append(
            LLMCallMetrics(
                agent_role=agent_role,
                provider=model_cfg.provider,
                model=model_cfg.model_name,
                latency_ms=elapsed_ms,
                prompt_tokens=prompt_t,
                completion_tokens=completion_t,
                total_tokens=total_t,
                cost_usd=cost_usd,
            )
        )

    def telemetry_summary(self) -> dict[str, Any]:
        """Aggregates calls, tokens, latency, and estimated USD cost overall and per agent role."""
        by_role: dict[str, dict[str, Any]] = {}
        for m in self.call_history:
            bucket = by_role.setdefault(
                m.agent_role,
                {
                    "provider": m.provider,
                    "model": m.model,
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "latency_ms": 0.0,
                    "cost_usd": 0.0,
                },
            )
            bucket["calls"] += 1
            bucket["prompt_tokens"] += m.prompt_tokens
            bucket["completion_tokens"] += m.completion_tokens
            bucket["total_tokens"] += m.total_tokens
            bucket["latency_ms"] = round(bucket["latency_ms"] + m.latency_ms, 2)
            bucket["cost_usd"] += m.cost_usd

        return {
            "total_calls": len(self.call_history),
            "total_prompt_tokens": sum(m.prompt_tokens for m in self.call_history),
            "total_completion_tokens": sum(m.completion_tokens for m in self.call_history),
            "total_tokens": sum(m.total_tokens for m in self.call_history),
            "total_latency_ms": round(sum(m.latency_ms for m in self.call_history), 2),
            "total_cost_usd": sum(m.cost_usd for m in self.call_history),
            "by_role": by_role,
        }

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

        result, raw_response = self.client.chat.completions.create_with_completion(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_model=response_schema,
            temperature=model_cfg.temperature,
            max_tokens=3500,
            max_retries=2,
        )

        self._record_metrics(agent_role, model_cfg, model_id, start, raw_response)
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
            max_tokens=3500,
        )

        self._record_metrics(agent_role, model_cfg, model_id, start, response)
        return (response.choices[0].message.content or "").strip()