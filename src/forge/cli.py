import sys
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from forge.agents.pm import ProjectManagerAgent
from forge.core.config import load_agent_routing, settings
from forge.graph.workflow import build_planning_graph
from forge.llm.gateway import ModelGateway

app = typer.Typer(
    name="forge",
    help="Aegis-Forge: Multi-Agent Autonomous AI Engineering System",
    no_args_is_help=True,
)
console = Console()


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
    last_call = gateway.call_history[-1]
    console.print(f"[dim]Completed via {last_call.provider}/{last_call.model} in {last_call.latency_ms} ms[/dim]")


@app.command()
def design(objective: str) -> None:
    """Run the LangGraph multi-agent pipeline (PM -> Architect) to generate a system blueprint."""
    gateway = ModelGateway()
    graph = build_planning_graph(gateway=gateway)

    initial_state = {
        "objective": objective,
        "project_plan": None,
        "architecture": None,
        "current_step": "pm",
    }

    with console.status("[bold cyan]Running LangGraph workflow: PM Agent -> Architect Agent...[/bold cyan]"):
        final_state = graph.invoke(initial_state)

    project_plan = final_state["project_plan"]
    arch = final_state["architecture"]

    console.print(
        Panel(
            f"[bold]{project_plan.project_name}[/bold]\n{arch.system_overview}",
            title="Phase 3 Multi-Agent System Architecture",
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

    total_ms = round(sum(c.latency_ms for c in gateway.call_history), 2)
    console.print(
        f"[dim]Completed {len(gateway.call_history)} agent hops in {total_ms} ms "
        f"| Packages: {', '.join(arch.dependencies)}[/dim]"
    )


if __name__ == "__main__":
    app()
