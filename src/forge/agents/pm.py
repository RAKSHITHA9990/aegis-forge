from forge.agents.base import BaseAgent
from forge.schemas.plan import ProjectPlan

PM_SYSTEM_PROMPT = """You are a Principal Technical Project Manager at an elite software engineering organization.
Your job is to analyze a user's software engineering objective and decompose it into a concrete, ordered, actionable engineering plan.

Rules:
1. Break work into atomic tasks (T-01, T-02, ...) with clear acceptance criteria.
2. Assign each task to the exact specialist role: 'architect', 'researcher', 'developer', 'qa', or 'security'.
3. Always start with an 'architect' task to define system boundaries and file layout before 'developer' tasks begin.
4. Always include 'qa' and 'security' verification tasks after implementation tasks.
5. Express task ordering accurately using the 'dependencies' field.
"""


class ProjectManagerAgent(BaseAgent):
    role_name = "pm"

    def run(self, objective: str) -> ProjectPlan:
        user_prompt = f"Decompose the following software engineering objective into a structured project plan:\n\n{objective}"
        return self.gateway.generate_structured(
            agent_role=self.role_name,
            model_cfg=self.model_cfg,
            system_prompt=PM_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=ProjectPlan,
        )