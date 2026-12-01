import ast
from typing import Optional
from forge.agents.base import BaseAgent
from forge.schemas.architecture import FileSpec, SystemArchitecture
from forge.schemas.code import GeneratedFile

DEVELOPER_SYSTEM_PROMPT = """You are a Staff Software Engineer in an autonomous AI engineering system.
Your job is to implement ONE complete, production-quality file from a SystemArchitecture blueprint.

Rules:
1. Output ONLY the raw file contents—no intro text, no explanations, no markdown code fences.
2. Write complete, runnable code—never use placeholders like '# TODO' or 'pass' for core logic.
3. Strictly match imports, class names, function signatures, formulas, and return labels from the blueprint and previously generated files.
4. Follow security best practices: parameterized queries, strict input validation, and no hardcoded secrets.
"""

REPAIR_SYSTEM_PROMPT = """You are a Staff Software Engineer fixing failing tests in an existing project.
You are given one target file, the failing pytest output, QA fix instructions, and relevant peer files.

Rules:
1. Output ONLY the complete, updated raw file contents for the target file—no intro text, no markdown code fences.
2. Fix the root cause cleanly without breaking existing public interfaces unless explicitly instructed.
3. Ensure the resulting file is syntactically valid and runnable.
"""


def _extract_file_summary(path: str, content: str, fallback: str) -> str:
    """Extracts real top-level Python classes/functions via AST for accurate cross-file imports."""
    if not path.endswith(".py"):
        return fallback
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return fallback

    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            symbols.append(f"class {node.name}({', '.join(methods[:5])})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            symbols.append(f"def {node.name}({', '.join(args)})")

    return "; ".join(symbols) if symbols else fallback


class DeveloperAgent(BaseAgent):
    role_name = "developer"

    def run(
        self,
        objective: str,
        architecture: SystemArchitecture,
        file_spec: FileSpec,
        completed_files: dict[str, str],
        reference_code: Optional[dict[str, str]] = None,
    ) -> GeneratedFile:
        file_tree = "\n".join(
            f"- {f.path}: {f.purpose} (components: {', '.join(f.key_components) or 'none'})"
            for f in architecture.directory_structure
        )
        endpoints = "\n".join(
            f"- {ep.method} {ep.path}: {ep.description}"
            for ep in architecture.api_endpoints
        ) or "None"

        prior_context = "\n".join(
            f"- {path}: {summary}" for path, summary in completed_files.items()
        ) or "None yet"

        ref_section = ""
        if reference_code:
            chunks = [
                f"### {path}\n{code[:3000]}"
                for path, code in reference_code.items()
            ]
            ref_section = (
                "\nImplemented Module Source Code (match these exact behaviors, formulas, and return values):\n"
                + "\n\n".join(chunks)
                + "\n"
            )

        user_prompt = (
            f"Objective: {objective}\n\n"
            f"System Overview: {architecture.system_overview}\n"
            f"Dependencies: {', '.join(architecture.dependencies)}\n"
            f"Data Models: {', '.join(architecture.data_models)}\n\n"
            f"API Endpoints:\n{endpoints}\n\n"
            f"Full Project File Tree:\n{file_tree}\n\n"
            f"Already Generated Files & Exported Signatures:\n{prior_context}\n"
            f"{ref_section}\n"
            f"NOW IMPLEMENT THIS EXACT FILE (output ONLY raw file content):\n"
            f"Path: {file_spec.path}\n"
            f"Purpose: {file_spec.purpose}\n"
            f"Key Components: {', '.join(file_spec.key_components) or 'N/A'}\n"
        )

        raw_content = self.gateway.generate_text(
            agent_role=self.role_name,
            model_cfg=self.model_cfg,
            system_prompt=DEVELOPER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        generated = GeneratedFile(
            path=file_spec.path,
            content=raw_content,
            summary=file_spec.purpose,
        )
        generated.summary = _extract_file_summary(
            file_spec.path, generated.content, file_spec.purpose
        )
        return generated

    def repair(
        self,
        objective: str,
        target_path: str,
        current_content: str,
        fix_instructions: str,
        pytest_output: str,
        peer_files: dict[str, str],
    ) -> GeneratedFile:
        peers_blob = "\n\n".join(
            f"### {path}\n{code[:2500]}"
            for path, code in peer_files.items()
            if path != target_path
        ) or "None"

        user_prompt = (
            f"Objective: {objective}\n\n"
            f"Target File to Fix: {target_path}\n"
            f"QA Fix Instructions:\n{fix_instructions}\n\n"
            f"Pytest Failure Output:\n{pytest_output}\n\n"
            f"Peer Workspace Files:\n{peers_blob}\n\n"
            f"Current Content of {target_path}:\n{current_content}\n\n"
            f"Output ONLY the complete fixed raw file content for {target_path}."
        )

        raw_content = self.gateway.generate_text(
            agent_role=self.role_name,
            model_cfg=self.model_cfg,
            system_prompt=REPAIR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        return GeneratedFile(
            path=target_path,
            content=raw_content,
            summary=f"Repaired {target_path}",
        )
