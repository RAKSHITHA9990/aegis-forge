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
    qa_passed: bool
    qa_output: str
    qa_diagnosis: Optional[str]
    files_to_fix: list[FileFixInstruction]
    retry_count: int
    max_retries: int
    current_step: str
