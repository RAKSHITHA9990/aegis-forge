from typing import Callable, Optional
from langgraph.graph import END, START, StateGraph
from forge.agents.architect import ArchitectAgent
from forge.agents.developer import DeveloperAgent
from forge.agents.pm import ProjectManagerAgent
from forge.agents.qa import QAAgent
from forge.graph.state import ForgeState
from forge.llm.gateway import ModelGateway
from forge.schemas.qa import FileFixInstruction
from forge.tools.filesystem import WorkspaceManager
from forge.tools.runner import run_pytest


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

        # Repair pass: patch only files flagged by QA
        if pending_fixes:
            next_retry = state.get("retry_count", 0) + 1
            known_files = state.get("generated_files", [])
            peer_code: dict[str, str] = {}
            for p in known_files:
                try:
                    peer_code[p] = workspace.read_file(p)
                except FileNotFoundError:
                    pass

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
                    pytest_output=state.get("qa_output", ""),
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
            "current_step": "qa",
        }

    def qa_node(state: ForgeState) -> dict:
        workspace_path = state.get("workspace_path")
        if not workspace_path:
            return {"qa_passed": False, "qa_output": "No workspace path found.", "current_step": "complete"}

        notify("QA Runner executing pytest inside generated workspace...")
        result = run_pytest(workspace_path)

        if result.passed:
            return {
                "qa_passed": True,
                "qa_output": result.output,
                "files_to_fix": [],
                "current_step": "complete",
            }

        # Stop immediately if retry budget is exhausted (save LLM tokens)
        if state.get("retry_count", 0) >= state.get("max_retries", 2):
            return {
                "qa_passed": False,
                "qa_output": result.output,
                "files_to_fix": [],
                "current_step": "complete",
            }

        notify("QA Agent diagnosing test failures for targeted repair...")
        plan = state["project_plan"]
        workspace = WorkspaceManager(project_name=plan.project_name)
        workspace_files: dict[str, str] = {}
        for rel_path in state.get("generated_files", []):
            try:
                workspace_files[rel_path] = workspace.read_file(rel_path)
            except FileNotFoundError:
                pass

        repair_plan = qa_agent.diagnose(
            objective=state["objective"],
            pytest_output=result.output,
            workspace_files=workspace_files,
        )

        # Normalize paths and ensure valid targets
        valid_fixes: list[FileFixInstruction] = []
        known_lookup = {p.replace("\\", "/").lstrip("./"): p for p in workspace_files}
        for item in repair_plan.files_to_fix:
            norm = item.path.replace("\\", "/").lstrip("./")
            resolved_path = known_lookup.get(norm, norm)
            valid_fixes.append(
                FileFixInstruction(path=resolved_path, fix_instructions=item.fix_instructions)
            )

        return {
            "qa_passed": False,
            "qa_output": result.output,
            "qa_diagnosis": repair_plan.root_cause,
            "files_to_fix": valid_fixes,
            "current_step": "developer",
        }

    def route_after_qa(state: ForgeState) -> str:
        if state.get("qa_passed"):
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
