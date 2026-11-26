from typing import Literal
from pydantic import BaseModel, Field


class EngineeringTask(BaseModel):
    """A single atomic engineering work item produced by the Project Manager."""
    task_id: str = Field(..., description="Short unique ID like T-01, T-02")
    title: str = Field(..., description="Concise imperative task title")
    description: str = Field(..., description="Clear acceptance criteria and technical details")
    assigned_role: Literal["architect", "researcher", "developer", "qa", "security"]
    dependencies: list[str] = Field(
        default_factory=list,
        description="List of task_ids that must complete before this task starts",
    )
    priority: Literal["high", "medium", "low"] = "medium"


class ProjectPlan(BaseModel):
    """Structured execution blueprint output by the Project Manager Agent."""
    project_name: str = Field(..., description="Slug-friendly project identifier")
    summary: str = Field(..., description="Executive summary of the engineering goal")
    tech_stack_assumptions: list[str] = Field(default_factory=list)
    tasks: list[EngineeringTask] = Field(..., min_length=2, max_length=12)
    risks: list[str] = Field(default_factory=list, description="Key technical or security risks")