import sys
import typer
from rich.console import Console
from rich.table import Table
from forge.core.config import load_agent_routing, settings
from rich.panel import Panel
from forge.agents.pm import ProjectManagerAgent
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
if __name__ == "__main__":
    app()