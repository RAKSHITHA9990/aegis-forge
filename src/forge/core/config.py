from pathlib import Path
from typing import Dict, Literal
import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentModelConfig(BaseModel):
    """Defines which LLM provider and parameters a specific agent uses."""
    provider: Literal["gemini", "groq", "ollama"]
    model_name: str
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)


class Settings(BaseSettings):
    """Application settings loaded automatically from .env and environment variables."""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"
    forge_env: Literal["development", "production"] = "development"
    forge_log_level: str = "INFO"

    def active_providers(self) -> list[str]:
        providers = []
        if self.gemini_api_key and self.gemini_api_key.get_secret_value().strip():
            providers.append("gemini")
        if self.groq_api_key and self.groq_api_key.get_secret_value().strip():
            providers.append("groq")
        return providers


def load_agent_routing(yaml_path: Path = Path("config/agents.yaml")) -> Dict[str, AgentModelConfig]:
    """Parses and validates the agent-to-model routing table."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"Agent routing config not found at {yaml_path}")
    
    raw_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    models_section = raw_data.get("models", {})
    return {
        agent_name: AgentModelConfig(**cfg)
        for agent_name, cfg in models_section.items()
    }


settings = Settings()