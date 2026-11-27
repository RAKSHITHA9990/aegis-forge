from typing import Optional, TypedDict
from forge.schemas.architecture import SystemArchitecture
from forge.schemas.plan import ProjectPlan


class ForgeState(TypedDict):
    objective: str
    project_plan: Optional[ProjectPlan]
    architecture: Optional[SystemArchitecture]
    current_step: str
