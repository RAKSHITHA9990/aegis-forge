from forge.agents.base import BaseAgent
from forge.schemas.architecture import SystemArchitecture
from forge.schemas.plan import ProjectPlan

ARCHITECT_SYSTEM_PROMPT = """You are a Principal Software Architect in an autonomous AI engineering system.
Your job is to translate a software objective and a Project Manager's task plan into a concrete, implementable system architecture.

Rules:
1. Define a clean, modular directory and file structure (include application code, configuration, and unit tests).
2. Specify concrete data models, API endpoints (if applicable), and exact Python package dependencies.
3. Keep the architecture minimal, idiomatic, and ready for a Developer Agent to implement file-by-file.
4. Highlight essential security considerations (input validation, parameterized queries, rate limiting, etc.).
"""


class ArchitectAgent(BaseAgent):
    role_name = "architect"

    def run(self, objective: str, plan: ProjectPlan) -> SystemArchitecture:
        tasks_summary = "\n".join(
            f"- [{t.task_id}] ({getattr(t.assigned_role, "value", t.assigned_role)}) {t.title}: {t.description}"
            for t in plan.tasks
        )
        user_prompt = (
            f"Objective:\n{objective}\n\n"
            f"Project Summary: {plan.summary}\n"
            f"Tech Stack Assumptions: {', '.join(plan.tech_stack_assumptions)}\n\n"
            f"Decomposed Tasks:\n{tasks_summary}\n\n"
            "Produce a complete, structured SystemArchitecture blueprint."
        )
        return self.gateway.generate_structured(
            agent_role=self.role_name,
            model_cfg=self.model_cfg,
            system_prompt=ARCHITECT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=SystemArchitecture,
        )
