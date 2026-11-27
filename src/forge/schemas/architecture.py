from pydantic import BaseModel, Field


class FileSpec(BaseModel):
    path: str = Field(..., description="Relative file path, e.g., app/models.py")
    purpose: str = Field(..., description="Single-sentence responsibility of this file")
    key_components: list[str] = Field(
        default_factory=list,
        description="Classes, functions, or routers defined in this file",
    )


class ApiEndpoint(BaseModel):
    method: str = Field(..., description="HTTP method: GET, POST, PUT, DELETE, etc.")
    path: str = Field(..., description="Endpoint route, e.g., /api/v1/shorten")
    description: str = Field(..., description="What the endpoint accepts and returns")


class SystemArchitecture(BaseModel):
    system_overview: str = Field(
        ..., description="High-level technical design and data flow summary"
    )
    directory_structure: list[FileSpec] = Field(
        ..., description="Ordered list of files to generate for the project"
    )
    data_models: list[str] = Field(
        default_factory=list,
        description="Database tables/models with key fields and types",
    )
    api_endpoints: list[ApiEndpoint] = Field(
        default_factory=list,
        description="HTTP/CLI interfaces exposed by the system",
    )
    dependencies: list[str] = Field(
        default_factory=list,
        description="Python packages required (e.g., fastapi, sqlalchemy, pytest)",
    )
    security_considerations: list[str] = Field(
        default_factory=list,
        description="Key security guardrails to enforce during implementation",
    )
