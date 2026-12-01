from forge.agents.base import BaseAgent
from forge.schemas.qa import QARepairPlan

QA_SYSTEM_PROMPT = """You are a Principal QA & Debugging Engineer in an autonomous AI engineering system.
Analyze a pytest failure traceback and the workspace source files to diagnose the exact root cause.

Rules:
1. Identify the minimal set of files that need changes (usually 1 or 2 files—never rewrite the whole project).
2. Decide whether the bug is in the implementation or in an inconsistent test assertion, and align both cleanly with the user's objective.
3. Use exact relative file paths from the provided project file list.
4. Keep fix_instructions concrete, referencing exact function names, return values, formulas, or edge cases.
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
            f"### {path}\n{content[:3000]}"
            for path, content in workspace_files.items()
        )

        user_prompt = (
            f"Objective: {objective}\n\n"
            f"Project Files:\n{file_list}\n\n"
            f"Pytest Failure Output:\n{pytest_output}\n\n"
            f"Current File Contents:\n{file_blobs}\n\n"
            "Produce a minimal QARepairPlan targeting only the file(s) that must be fixed."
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
