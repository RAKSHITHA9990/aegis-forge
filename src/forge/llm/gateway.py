import os
import time
from typing import Type, TypeVar
import instructor
import litellm
from pydantic import BaseModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from forge.core.config import AgentModelConfig, settings
from instructor.exceptions import InstructorRetryException

T = TypeVar("T", bound=BaseModel)

# Silence verbose LiteLLM debug banners in CLI output
litellm.suppress_debug_info = True
litellm.drop_params = True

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
        self.client = instructor.from_litellm(litellm.completion, mode=instructor.Mode.JSON)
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
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(
            (litellm.RateLimitError, litellm.ServiceUnavailableError, InstructorRetryException)
        ),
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
            max_retries=2,  # Instructor retries if JSON fails Pydantic validation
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
