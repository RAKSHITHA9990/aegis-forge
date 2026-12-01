from typing import Optional, TypedDict
from forge.schemas.architecture import SystemArchitecture
from forge.schemas.plan import ProjectPlan
from forge.schemas.qa import FileFixInstruction


class ForgeState(TypedDict):
    objective: str
    project_plan: Optional[ProjectPlan]
    architecture: Optional[SystemArchitecture]
    workspace_path: Optional[str]
    generated_files: list[str]
    env_ready: bool
    env_python: Optional[str]
    env_output: str
    installed_packages: list[str]
    qa_passed: bool
    qa_output: str
    qa_diagnosis: Optional[str]
    static_gate_enabled: bool
    static_passed: bool
    static_output: str
    ruff_issue_count: int
    bandit_issue_count: int
    files_to_fix: list[FileFixInstruction]
    retry_count: int
    max_retries: int
    current_step: str
