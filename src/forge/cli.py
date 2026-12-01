import sys
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from forge.agents.pm import ProjectManagerAgent
from forge.core.config import load_agent_routing, settings
from forge.graph.workflow import build_engineering_graph, build_planning_graph
from forge.llm.gateway import ModelGateway

app = typer.Typer(
    name="forge",
    help="Aegis-Forge: Multi-Agent Autonomous AI Engineering System",
    no_args_is_help=True,
)
console = Console()


def _initial_state(
    objective: str,
    max_retries: int = 2,
    static_gate_enabled: bool = True,
) -> dict:
    return {
        "objective": objective,
        "project_plan": None,
        "architecture": None,
        "workspace_path": None,
        "generated_files": [],
        "env_ready": False,
        "env_python": None,
        "env_output": "",
        "installed_packages": [],
        "qa_passed": False,
        "qa_output": "",
        "qa_diagnosis": None,
        "static_gate_enabled": static_gate_enabled,
        "static_passed": False,
        "static_output": "",
        "ruff_issue_count": 0,
        "bandit_issue_count": 0,
        "files_to_fix": [],
        "retry_count": 0,
        "max_retries": max_retries,
        "current_step": "pm",
    }


def _print_telemetry(gateway: ModelGateway) -> None:
    """Render per-agent calls, tokens, latency, and estimated USD cost."""
    summary = gateway.telemetry_summary()
    if summary["total_calls"] == 0:
        return

    table = Table(title="LLM Telemetry & Cost Breakdown")
    table.add_column("Agent Role", style="magenta")
    table.add_column("Model", style="cyan")
    table.add_column("Calls", justify="right")
    table.add_column("In Tokens", justify="right")
    table.add_column("Out Tokens", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Est. Cost (USD)", justify="right", style="green")

    for role, stats in summary["by_role"].items():
        table.add_row(
            role.upper(),
            f"{stats['provider']}/{stats['model']}",
            str(stats["calls"]),
            f"{stats['prompt_tokens']:,}",
            f"{stats['completion_tokens']:,}",
            f"{stats['latency_ms']:.1f}",
            f"${stats['cost_usd']:.5f}",
        )

    console.print(table)
    console.print(
        f"[dim]Total: {summary['total_calls']} calls | "
        f"{summary['total_tokens']:,} tokens "
        f"({summary['total_prompt_tokens']:,} in / {summary['total_completion_tokens']:,} out) | "
        f"{summary['total_latency_ms']:.1f} ms | "
        f"Est. Cost: ${summary['total_cost_usd']:.5f}[/dim]"
    )


@app.command()
def doctor() -> None:
    """Verify environment configuration, Python runtime, and API provider readiness."""
    table = Table(title="Aegis-Forge System Diagnostics")
    table.add_column("Check", style="cyan", no_wrap=True)
    table.add_column("Status", style="bold")
    table.add_column("Details", style="dim")

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    table.add_row("Python Runtime", "[green]OK[/green]", py_ver)

    providers = settings.active_providers()
    if providers:
        table.add_row("LLM Providers", "[green]READY[/green]", ", ".join(providers))
    else:
        table.add_row("LLM Providers", "[red]MISSING[/red]", "Set GEMINI_API_KEY or GROQ_API_KEY in .env")

    try:
        routing = load_agent_routing()
        table.add_row("Agent Routing YAML", "[green]VALID[/green]", f"{len(routing)} agents configured")
    except Exception as exc:
        table.add_row("Agent Routing YAML", "[red]ERROR[/red]", str(exc))

    console.print(table)


@app.command()
def routing() -> None:
    """Display the active Agent -> Model routing matrix."""
    routes = load_agent_routing()
    table = Table(title="Agent Model Routing Matrix")
    table.add_column("Agent Role", style="magenta")
    table.add_column("Provider", style="cyan")
    table.add_column("Model", style="green")
    table.add_column("Temp", justify="right")

    for role, cfg in routes.items():
        table.add_row(role.upper(), cfg.provider, cfg.model_name, str(cfg.temperature))

    console.print(table)


@app.command()
def init_project(objective: str) -> None:
    """Initialize a new engineering workflow with a validated objective."""
    cleaned = objective.strip()
    if len(cleaned) < 10:
        raise typer.BadParameter("Objective must be at least 10 characters long.")

    console.print(
        Panel(
            f"[bold green]Objective Accepted:[/bold green]\n{cleaned}",
            title="Aegis-Forge Workspace",
            border_style="cyan",
        )
    )


@app.command()
def plan(objective: str) -> None:
    """Run the Project Manager Agent to decompose an objective into an execution plan."""
    gateway = ModelGateway()
    pm = ProjectManagerAgent(gateway=gateway)

    with console.status(f"[bold cyan]PM Agent ({pm.model_cfg.model_name}) analyzing objective...[/bold cyan]"):
        project_plan = pm.run(objective)

    console.print(
        Panel(
            f"[bold]{project_plan.project_name}[/bold]\n{project_plan.summary}",
            title="Generated Engineering Blueprint",
            border_style="green",
        )
    )

    table = Table(title="Decomposed Engineering Tasks")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Role", style="magenta")
    table.add_column("Priority", style="yellow")
    table.add_column("Depends On", style="dim")
    table.add_column("Title", style="white")

    for task in project_plan.tasks:
        deps = ", ".join(task.dependencies) if task.dependencies else "-"
        table.add_row(task.task_id, task.assigned_role.upper(), task.priority, deps, task.title)

    console.print(table)
    _print_telemetry(gateway)


@app.command()
def design(objective: str) -> None:
    """Run the LangGraph multi-agent pipeline (PM -> Architect) to generate a system blueprint."""
    gateway = ModelGateway()
    graph = build_planning_graph(gateway=gateway)

    with console.status("[bold cyan]Running LangGraph workflow: PM Agent -> Architect Agent...[/bold cyan]"):
        final_state = graph.invoke(_initial_state(objective))

    project_plan = final_state["project_plan"]
    arch = final_state["architecture"]

    console.print(
        Panel(
            f"[bold]{project_plan.project_name}[/bold]\n{arch.system_overview}",
            title="Multi-Agent System Architecture",
            border_style="green",
        )
    )

    files_table = Table(title=f"Target Directory Structure ({len(project_plan.tasks)} PM Tasks Mapped)")
    files_table.add_column("File Path", style="cyan", no_wrap=True)
    files_table.add_column("Purpose", style="white")
    files_table.add_column("Key Components", style="dim")

    for spec in arch.directory_structure:
        components = ", ".join(spec.key_components) if spec.key_components else "-"
        files_table.add_row(spec.path, spec.purpose, components)

    console.print(files_table)

    if arch.api_endpoints:
        api_table = Table(title="API Contract")
        api_table.add_column("Method", style="magenta", no_wrap=True)
        api_table.add_column("Path", style="cyan")
        api_table.add_column("Description", style="white")
        for ep in arch.api_endpoints:
            api_table.add_row(ep.method.upper(), ep.path, ep.description)
        console.print(api_table)

    _print_telemetry(gateway)


@app.command()
def build(
    objective: str,
    max_retries: int = typer.Option(2, "--max-retries", "-r", min=0, max=5, help="Max QA self-healing repair cycles."),
    static_gate: bool = typer.Option(True, "--static-gate/--no-static-gate", help="Run Ruff + Bandit gate after pytest."),
) -> None:
    """Run PM -> Architect -> Developer -> Isolated .venv QA + Static/Security Gate."""
    gateway = ModelGateway()

    with console.status("[bold cyan]Initializing Aegis-Forge isolated build pipeline...[/bold cyan]") as status:
        graph = build_engineering_graph(
            gateway=gateway,
            on_progress=lambda msg: status.update(f"[bold cyan]{msg}[/bold cyan]"),
        )
        final_state = graph.invoke(
            _initial_state(objective, max_retries=max_retries, static_gate_enabled=static_gate)
        )

    project_plan = final_state["project_plan"]
    workspace_path = final_state["workspace_path"]
    generated_files = final_state["generated_files"]
    qa_passed = final_state["qa_passed"]
    static_passed = final_state["static_passed"]
    retries = final_state["retry_count"]
    installed = final_state.get("installed_packages", [])

    qa_badge = "[bold green]PASSED[/bold green]" if qa_passed else "[bold red]FAILED[/bold red]"
    if not static_gate:
        static_badge = "[dim]SKIPPED[/dim]"
    elif not qa_passed:
        static_badge = "[dim]NOT RUN (blocked by pytest)[/dim]"
    elif static_passed:
        static_badge = "[bold green]PASSED[/bold green] (Ruff: 0 | Bandit: 0)"
    else:
        static_badge = (
            f"[bold yellow]FAILED[/bold yellow] "
            f"(Ruff: {final_state.get('ruff_issue_count', 0)} | Bandit: {final_state.get('bandit_issue_count', 0)})"
        )

    all_green = qa_passed and (not static_gate or static_passed)
    border = "green" if all_green else ("yellow" if qa_passed else "red")

    console.print(
        Panel(
            f"[bold]Project:[/bold] {project_plan.project_name}\n"
            f"[bold]Workspace:[/bold] {workspace_path}\n"
            f"[bold]Isolated Packages:[/bold] {', '.join(installed) if installed else 'none'}\n"
            f"[bold]Files Written:[/bold] {len(generated_files)}\n"
            f"[bold]Pytest Verification:[/bold] {qa_badge} (Repair Cycles Used: {retries}/{max_retries})\n"
            f"[bold]Static & Security Gate:[/bold] {static_badge}",
            title="Phase 6 Isolated Build, Self-Healing QA & Security Gate",
            border_style=border,
        )
    )

    table = Table(title="Generated Workspace Files")
    table.add_column("#", style="dim", justify="right")
    table.add_column("Relative Path", style="cyan")
    for idx, path in enumerate(generated_files, start=1):
        table.add_row(str(idx), path)
    console.print(table)

    if final_state.get("qa_output"):
        console.print(
            Panel(
                final_state["qa_output"],
                title="Pytest Verification Output",
                border_style="green" if qa_passed else "red",
            )
        )

    if static_gate and final_state.get("static_output"):
        console.print(
            Panel(
                final_state["static_output"],
                title="Static & Security Gate (Ruff + Bandit)",
                border_style="green" if static_passed else "yellow",
            )
        )

    _print_telemetry(gateway)


if __name__ == "__main__":
    app()