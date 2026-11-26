from abc import ABC, abstractmethod
from typing import Any
from forge.core.config import AgentModelConfig, load_agent_routing
from forge.llm.gateway import ModelGateway


class BaseAgent(ABC):
    """Base contract for all specialized agents in Aegis-Forge."""

    role_name: str = "base"

    def __init__(self, gateway: ModelGateway) -> None:
        self.gateway = gateway
        routing_table = load_agent_routing()
        if self.role_name not in routing_table:
            raise KeyError(f"No model configuration found for role '{self.role_name}'")
        self.model_cfg: AgentModelConfig = routing_table[self.role_name]

    @abstractmethod
    def run(self, context: Any) -> Any:
        """Execute this agent's core responsibility."""
        raise NotImplementedError