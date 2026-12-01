from pydantic import BaseModel, Field


class FileFixInstruction(BaseModel):
    path: str = Field(..., description="Exact relative file path from the project workspace to fix")
    fix_instructions: str = Field(
        ...,
        description="Specific, concrete code changes required in this file to make the tests pass",
    )


class QARepairPlan(BaseModel):
    root_cause: str = Field(..., description="Concise root-cause diagnosis of the test failure")
    files_to_fix: list[FileFixInstruction] = Field(
        ...,
        min_length=1,
        description="Minimal list of files that must be updated to resolve the failures",
    )
