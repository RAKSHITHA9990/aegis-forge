from typing import Callable, Optional
from langgraph.graph import END, START, StateGraph
from forge.agents.architect import ArchitectAgent
from forge.agents.developer import DeveloperAgent
from forge.agents.pm import ProjectManagerAgent
from forge.agents.qa import QAAgent
from forge.graph.state import ForgeState
from forge.llm.gateway import ModelGateway
from forge.schemas.qa import FileFixInstruction
from forge.tools.environment import WorkspaceEnvManager
from forge.tools.filesystem import WorkspaceManager
from forge.tools.runner import run_pytest, run_static_checks


def _is_test_file(path: str) -> bool:
    norm = path.replace("\\", "/").lower()
    name = norm.rsplit("/", 1)[-1]
    return norm.startswith("tests/") or "/tests/" in norm or name.startswith("test_") or name.endswith("_test.py")


def build_planning_graph(gateway: ModelGateway):
    pm_agent = ProjectManagerAgent(gateway=gateway)
    architect_agent = ArchitectAgent(gateway=gateway)

    def pm_node(state: ForgeState) -> dict:
        plan = pm_agent.run(state["objective"])
        return {"project_plan": plan, "current_step": "architect"}

    def architect_node(state: ForgeState) -> dict:
        if state["project_plan"] is None:
            raise ValueError("Cannot run ArchitectAgent without a ProjectPlan in state.")
        architecture = architect_agent.run(
            objective=state["objective"],
            plan=state["project_plan"],
        )
        return {"architecture": architecture, "current_step": "complete"}

    workflow = StateGraph(ForgeState)
    workflow.add_node("pm", pm_node)
    workflow.add_node("architect", architect_node)
    workflow.add_edge(START, "pm")
    workflow.add_edge("pm", "architect")
    workflow.add_edge("architect", END)
    return workflow.compile()


def build_engineering_graph(
    gateway: ModelGateway,
    on_progress: Optional[Callable[[str], None]] = None,
):
    pm_agent = ProjectManagerAgent(gateway=gateway)
    architect_agent = ArchitectAgent(gateway=gateway)
    developer_agent = DeveloperAgent(gateway=gateway)
    qa_agent = QAAgent(gateway=gateway)

    def notify(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    def pm_node(state: ForgeState) -> dict:
        notify("PM Agent decomposing objective into engineering tasks...")
        plan = pm_agent.run(state["objective"])
        return {"project_plan": plan, "current_step": "architect"}

    def architect_node(state: ForgeState) -> dict:
        if state["project_plan"] is None:
            raise ValueError("Cannot run ArchitectAgent without a ProjectPlan in state.")
        notify("Architect Agent designing system blueprint and file layout...")
        architecture = architect_agent.run(
            objective=state["objective"],
            plan=state["project_plan"],
        )
        return {"architecture": architecture, "current_step": "developer"}

    def developer_node(state: ForgeState) -> dict:
        plan = state["project_plan"]
        arch = state["architecture"]
        if plan is None or arch is None:
            raise ValueError("DeveloperAgent requires both ProjectPlan and SystemArchitecture.")

        workspace = WorkspaceManager(project_name=plan.project_name)
        pending_fixes = state.get("files_to_fix") or []

        # Repair pass: patch only files flagged by QA or Static/Security Gate
        if pending_fixes:
            next_retry = state.get("retry_count", 0) + 1
            known_files = state.get("generated_files", [])
            peer_code: dict[str, str] = {}
            for p in known_files:
                try:
                    peer_code[p] = workspace.read_file(p)
                except FileNotFoundError:
                    pass

            # Supply the active failure log (static/security report if pytest already passed)
            failure_context = (
                state.get("static_output", "")
                if state.get("qa_passed") and not state.get("static_passed")
                else state.get("qa_output", "")
            )

            for idx, fix in enumerate(pending_fixes, start=1):
                clean_path = fix.path.replace("\\", "/").lstrip("./")
                notify(
                    f"Developer Agent [Repair {next_retry}/{state['max_retries']} - {idx}/{len(pending_fixes)}] "
                    f"patching {clean_path}..."
                )
                current_src = peer_code.get(clean_path, "")
                repaired = developer_agent.repair(
                    objective=state["objective"],
                    target_path=clean_path,
                    current_content=current_src,
                    fix_instructions=fix.fix_instructions,
                    pytest_output=failure_context,
                    peer_files=peer_code,
                )
                workspace.write_file(clean_path, repaired.content)
                peer_code[clean_path] = repaired.content
                if clean_path not in known_files:
                    known_files = [*known_files, clean_path]

            return {
                "generated_files": known_files,
                "files_to_fix": [],
                "retry_count": next_retry,
                "current_step": "qa",
            }

        # Initial build pass: clear stale files and build non-test files before tests
        workspace.clear()
        ordered_specs = sorted(
            arch.directory_structure,
            key=lambda s: (1 if _is_test_file(s.path) else 0),
        )

        completed_summaries: dict[str, str] = {}
        core_source_code: dict[str, str] = {}
        written_paths: list[str] = []
        total = len(ordered_specs)

        for idx, file_spec in enumerate(ordered_specs, start=1):
            notify(f"Developer Agent [{idx}/{total}] implementing {file_spec.path}...")
            ref_code = core_source_code if _is_test_file(file_spec.path) else None
            generated = developer_agent.run(
                objective=state["objective"],
                architecture=arch,
                file_spec=file_spec,
                completed_files=completed_summaries,
                reference_code=ref_code,
            )
            workspace.write_file(file_spec.path, generated.content)
            completed_summaries[file_spec.path] = generated.summary
            written_paths.append(file_spec.path)
            if file_spec.path.endswith(".py") and not _is_test_file(file_spec.path):
                core_source_code[file_spec.path] = generated.content

        return {
            "workspace_path": str(workspace.root),
            "generated_files": written_paths,
            "env_ready": False,
            "current_step": "qa",
        }

    def _collect_workspace_files(state: ForgeState) -> dict[str, str]:
        plan = state["project_plan"]
        workspace = WorkspaceManager(project_name=plan.project_name)
        workspace_files: dict[str, str] = {}
        for rel_path in state.get("generated_files", []):
            try:
                workspace_files[rel_path] = workspace.read_file(rel_path)
            except FileNotFoundError:
                pass
        return workspace_files

    def _normalize_fixes(raw_fixes: list[FileFixInstruction], workspace_files: dict[str, str]) -> list[FileFixInstruction]:
        known_lookup = {p.replace("\\", "/").lstrip("./"): p for p in workspace_files}
        valid_fixes: list[FileFixInstruction] = []
        for item in raw_fixes:
            norm = item.path.replace("\\", "/").lstrip("./")
            resolved_path = known_lookup.get(norm, norm)
            valid_fixes.append(
                FileFixInstruction(path=resolved_path, fix_instructions=item.fix_instructions)
            )
        return valid_fixes

    def qa_node(state: ForgeState) -> dict:
        workspace_path = state.get("workspace_path")
        arch = state.get("architecture")
        if not workspace_path:
            return {"qa_passed": False, "qa_output": "No workspace path found.", "current_step": "complete"}

        # 1. Provision isolated .venv once per build
        env_ready = state.get("env_ready", False)
        env_python = state.get("env_python")
        env_output = state.get("env_output", "")
        installed_packages = state.get("installed_packages", [])

        if not env_ready:
            deps = list(arch.dependencies) if arch and arch.dependencies else []
            notify(f"Provisioning isolated workspace .venv ({len(deps)} declared deps + QA tools)...")
            env_manager = WorkspaceEnvManager(workspace_path)
            env_res = env_manager.provision(dependencies=deps, include_qa_tools=True)
            env_ready = env_res.success
            env_python = env_res.python_executable
            env_output = env_res.output
            installed_packages = env_res.installed_packages

            if not env_ready:
                return {
                    "env_ready": False,
                    "env_python": env_python,
                    "env_output": env_output,
                    "installed_packages": [],
                    "qa_passed": False,
                    "qa_output": f"Isolated .venv provisioning failed ({env_res.installer_used}):\n{env_output}",
                    "files_to_fix": [],
                    "current_step": "complete",
                }

        env_state = {
            "env_ready": env_ready,
            "env_python": env_python,
            "env_output": env_output,
            "installed_packages": installed_packages,
        }

        # 2. Functional verification via isolated pytest
        notify("QA Runner executing pytest inside isolated workspace .venv...")
        result = run_pytest(workspace_path, python_executable=env_python)

        if not result.passed:
            if state.get("retry_count", 0) >= state.get("max_retries", 2):
                return {
                    **env_state,
                    "qa_passed": False,
                    "qa_output": result.output,
                    "files_to_fix": [],
                    "current_step": "complete",
                }

            notify("QA Agent diagnosing pytest failures for targeted repair...")
            workspace_files = _collect_workspace_files(state)
            repair_plan = qa_agent.diagnose(
                objective=state["objective"],
                pytest_output=result.output,
                workspace_files=workspace_files,
            )
            return {
                **env_state,
                "qa_passed": False,
                "qa_output": result.output,
                "qa_diagnosis": repair_plan.root_cause,
                "files_to_fix": _normalize_fixes(repair_plan.files_to_fix, workspace_files),
                "current_step": "developer",
            }

        # 3. Deterministic Static & Security Gate (Ruff + Bandit)
        if not state.get("static_gate_enabled", True):
            return {
                **env_state,
                "qa_passed": True,
                "qa_output": result.output,
                "static_passed": True,
                "static_output": "Skipped (--no-static-gate)",
                "ruff_issue_count": 0,
                "bandit_issue_count": 0,
                "files_to_fix": [],
                "current_step": "complete",
            }

        notify("Static & Security Gate running Ruff + Bandit inside isolated .venv...")
        static_res = run_static_checks(workspace_path, python_executable=env_python)

        if static_res.passed:
            return {
                **env_state,
                "qa_passed": True,
                "qa_output": result.output,
                "static_passed": True,
                "static_output": static_res.output,
                "ruff_issue_count": 0,
                "bandit_issue_count": 0,
                "files_to_fix": [],
                "current_step": "complete",
            }

        # Pytest passed, static/security failed: repair if budget remains
        if state.get("retry_count", 0) >= state.get("max_retries", 2):
            return {
                **env_state,
                "qa_passed": True,
                "qa_output": result.output,
                "static_passed": False,
                "static_output": static_res.output,
                "ruff_issue_count": static_res.ruff_issue_count,
                "bandit_issue_count": static_res.bandit_issue_count,
                "files_to_fix": [],
                "current_step": "complete",
            }

        notify("QA Agent planning remediation for Ruff/Bandit static & security findings...")
        workspace_files = _collect_workspace_files(state)
        diagnostic_prompt = (
            "UNIT TESTS PASSED (pytest exit 0).\n"
            "HOWEVER, the Static & Security Gate FAILED. Fix ONLY the reported Ruff/Bandit violations "
            "without breaking any existing behavior or tests:\n\n"
            f"{static_res.output}"
        )
        repair_plan = qa_agent.diagnose(
            objective=state["objective"],
            pytest_output=diagnostic_prompt,
            workspace_files=workspace_files,
        )
        return {
            **env_state,
            "qa_passed": True,
            "qa_output": result.output,
            "static_passed": False,
            "static_output": static_res.output,
            "ruff_issue_count": static_res.ruff_issue_count,
            "bandit_issue_count": static_res.bandit_issue_count,
            "qa_diagnosis": repair_plan.root_cause,
            "files_to_fix": _normalize_fixes(repair_plan.files_to_fix, workspace_files),
            "current_step": "developer",
        }

    def route_after_qa(state: ForgeState) -> str:
        if not state.get("env_ready", False):
            return END
        static_ok = (not state.get("static_gate_enabled", True)) or state.get("static_passed", False)
        if state.get("qa_passed") and static_ok:
            return END
        if state.get("retry_count", 0) >= state.get("max_retries", 2):
            return END
        if not state.get("files_to_fix"):
            return END
        return "developer"

    workflow = StateGraph(ForgeState)
    workflow.add_node("pm", pm_node)
    workflow.add_node("architect", architect_node)
    workflow.add_node("developer", developer_node)
    workflow.add_node("qa", qa_node)

    workflow.add_edge(START, "pm")
    workflow.add_edge("pm", "architect")
    workflow.add_edge("architect", "developer")
    workflow.add_edge("developer", "qa")
    workflow.add_conditional_edges("qa", route_after_qa, {"developer": "developer", END: END})
    return workflow.compile()