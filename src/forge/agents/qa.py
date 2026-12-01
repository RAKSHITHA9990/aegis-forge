from forge.agents.base import BaseAgent
from forge.schemas.qa import QARepairPlan

QA_SYSTEM_PROMPT = """You are a Principal QA & Debugging Engineer in an autonomous AI engineering system.
Analyze a pytest failure traceback (or Ruff/Bandit violation report) and workspace files to diagnose the exact root cause.

Rules:
1. ONLY target files already listed in Project Files—NEVER invent new folders or duplicate modules.
2. Identify the minimal set of files that need changes (usually 1 or 2 files).
3. Fix EVERY failing check shown in the output in a single pass.
4. Keep root_cause and each fix_instructions concise and high-signal (under 150 words per file) so JSON output stays compact.
5. Cite exact function names, imports, status codes, or assertions to change.
"""


class QAAgent(BaseAgent):
    role_name = "qa"

    def run(
        self,
        objective: str,
        pytest_output: str,
        workspace_files: dict[str, str],
    ) -> QARepairPlan:
        file_list = "\n".join(f"- {p}" for p in workspace_files.keys())
        file_blobs = "\n\n".join(
            f"### {path}\n{content[:2200]}"
            for path, content in workspace_files.items()
        )

        user_prompt = (
            f"Objective: {objective}\n\n"
            f"Project Files (ONLY choose paths from this exact list):\n{file_list}\n\n"
            f"Verification Output:\n{pytest_output}\n\n"
            f"Current File Contents:\n{file_blobs}\n\n"
            "Produce a concise, minimal QARepairPlan fixing all failures using only existing Project Files."
        )

        return self.gateway.generate_structured(
            agent_role=self.role_name,
            model_cfg=self.model_cfg,
            system_prompt=QA_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=QARepairPlan,
        )

    def diagnose(
        self,
        objective: str,
        pytest_output: str,
        workspace_files: dict[str, str],
    ) -> QARepairPlan:
        return self.run(
            objective=objective,
            pytest_output=pytest_output,
            workspace_files=workspace_files,
        )