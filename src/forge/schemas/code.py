import re
from pydantic import BaseModel, Field, field_validator


class GeneratedFile(BaseModel):
    path: str = Field(..., description="Relative path of the generated file")
    content: str = Field(
        ...,
        description="Complete, runnable source code or file contents without markdown code fences",
    )
    summary: str = Field(
        ...,
        description="Brief summary of exported classes, functions, or configuration",
    )

    @field_validator("content")
    @classmethod
    def strip_markdown_fences(cls, value: str) -> str:
        text = value.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text)
        return text
