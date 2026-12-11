import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table
from evals.tasks import BENCHMARK_TASKS, BenchmarkTask
from forge.cli import _initial_state
from forge.graph.workflow import build_engineering_graph
from forge.llm.gateway import ModelGateway

console = Console()


class AblationConfig(BaseModel):
    name: str
    max_retries: int
    static_gate_enabled: bool


ABLATION_CONFIGS: list[AblationConfig] = [
    AblationConfig(name="B0_single_shot", max_retries=0, static_gate_enabled=False),
    AblationConfig(name="B1_self_heal", max_retries=2, static_gate_enabled=False),
    AblationConfig(name="B2_aegis_verified", max_retries=2, static_gate_enabled=True),
]


class TaskEvalRecord(BaseModel):
    ablation: str
    task_id: str
    category: str
    difficulty: str
    env_ready: bool
    self_reported_pass: bool
    static_security_pass: bool
    hidden_acceptance_pass: bool
    lucky_pass_gap: bool
    ruff_issues: int
    bandit_issues: int
    repair_cycles_used: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    est_cost_usd: float
    wall_time_ms: float
    hidden_test_output: str


def _grade_hidden_acceptance(
    workspace_path: str | None,
    env_python: str | None,
    task: BenchmarkTask,
) -> tuple[bool, str]:
    """Write unseen acceptance tests temporarily, run pytest in isolated .venv, and clean up."""
    if not workspace_path or not env_python:
        return False, "Workspace or isolated .venv unavailable."

    root = Path(workspace_path).resolve()
    hidden_file = root / "_aegis_hidden_acceptance_test.py"
    try:
        hidden_file.write_text(task.hidden_test_code.strip() + "\n", encoding="utf-8")

        env = os.environ.copy()
        env.pop("VIRTUAL_ENV", None)
        env["PYTHONUTF8"] = "1"
        env["PYTHONPATH"] = os.pathsep.join([str(root), str(root / "src")])

        proc = subprocess.run(
            [str(env_python), "-m", "pytest", "-q", "--tb=short", str(hidden_file)],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        combined = "\n".join(p for p in [proc.stdout.strip(), proc.stderr.strip()] if p)
        return (proc.returncode == 0), (combined[-3000:] if combined else "(no output)")
    except Exception as exc:
        return False, f"Hidden acceptance harness error: {exc}"
    finally:
        if hidden_file.exists():
            hidden_file.unlink()


def run_single_eval(cfg: AblationConfig, task: BenchmarkTask) -> TaskEvalRecord:
    gateway = ModelGateway()
    graph = build_engineering_graph(gateway=gateway)
    start = time.perf_counter()

    final_state = graph.invoke(
        _initial_state(
            objective=task.objective,
            max_retries=cfg.max_retries,
            static_gate_enabled=cfg.static_gate_enabled,
        )
    )
    wall_ms = round((time.perf_counter() - start) * 1000, 2)

    hidden_ok, hidden_out = _grade_hidden_acceptance(
        workspace_path=final_state.get("workspace_path"),
        env_python=final_state.get("env_python"),
        task=task,
    )

    telemetry = gateway.telemetry_summary()
    self_ok = bool(final_state.get("qa_passed", False))
    static_ok = bool(final_state.get("static_passed", False)) if cfg.static_gate_enabled else True

    return TaskEvalRecord(
        ablation=cfg.name,
        task_id=task.task_id,
        category=task.category,
        difficulty=task.difficulty,
        env_ready=bool(final_state.get("env_ready", False)),
        self_reported_pass=self_ok,
        static_security_pass=static_ok,
        hidden_acceptance_pass=hidden_ok,
        lucky_pass_gap=(self_ok and not hidden_ok),
        ruff_issues=int(final_state.get("ruff_issue_count", 0)),
        bandit_issues=int(final_state.get("bandit_issue_count", 0)),
        repair_cycles_used=int(final_state.get("retry_count", 0)),
        llm_calls=int(telemetry["total_calls"]),
        prompt_tokens=int(telemetry["total_prompt_tokens"]),
        completion_tokens=int(telemetry["total_completion_tokens"]),
        total_tokens=int(telemetry["total_tokens"]),
        est_cost_usd=float(telemetry["total_cost_usd"]),
        wall_time_ms=wall_ms,
        hidden_test_output=hidden_out,
    )


def _load_checkpoint(path: Path) -> dict[tuple[str, str], TaskEvalRecord]:
    completed: dict[tuple[str, str], TaskEvalRecord] = {}
    if not path.exists():
        return completed
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = TaskEvalRecord.model_validate_json(line)
        completed[(rec.ablation, rec.task_id)] = rec
    return completed


def _append_checkpoint(path: Path, rec: TaskEvalRecord) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(rec.model_dump_json() + "\n")
        f.flush()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Aegis-Forge controlled ablation benchmark.")
    parser.add_argument(
        "--ablation",
        choices=[c.name for c in ABLATION_CONFIGS],
        default=None,
        help="Run only one ablation config (resumes from checkpoint).",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=25.0,
        help="Seconds to pause between live tasks to stay under Groq TPM limits (default: 25s).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore and delete any existing checkpoint.jsonl before starting.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results_dir = Path("evals") / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = results_dir / "checkpoint.jsonl"

    if args.fresh and checkpoint_path.exists():
        checkpoint_path.unlink()

    completed = _load_checkpoint(checkpoint_path)
    selected_configs = (
        [c for c in ABLATION_CONFIGS if c.name == args.ablation]
        if args.ablation
        else ABLATION_CONFIGS
    )

    interrupted = False
    for cfg in selected_configs:
        for task in BENCHMARK_TASKS:
            key = (cfg.name, task.task_id)
            if key in completed:
                rec = completed[key]
                badge = "[green]PASS[/green]" if rec.hidden_acceptance_pass else "[red]FAIL[/red]"
                console.print(
                    f"[dim]Cached [{cfg.name}] -> {task.task_id} | Hidden: {badge} | "
                    f"Self-QA: {rec.self_reported_pass} | Repairs: {rec.repair_cycles_used}[/dim]"
                )
                continue

            console.print(f"[bold cyan]Running [{cfg.name}] -> {task.task_id}...[/bold cyan]")
            try:
                rec = run_single_eval(cfg, task)
            except Exception as exc:
                console.print(
                    f"[bold red]Halted on [{cfg.name}] -> {task.task_id}: {exc}[/bold red]\n"
                    f"[yellow]Progress is safely saved in {checkpoint_path}. "
                    f"Re-run the same command to resume from this exact task.[/yellow]"
                )
                interrupted = True
                break

            completed[key] = rec
            _append_checkpoint(checkpoint_path, rec)
            badge = "[green]PASS[/green]" if rec.hidden_acceptance_pass else "[red]FAIL[/red]"
            console.print(
                f"  Hidden Acceptance: {badge} | Self-QA: {rec.self_reported_pass} | "
                f"Repairs: {rec.repair_cycles_used} | Tokens: {rec.total_tokens:,} | Cost: ${rec.est_cost_usd:.5f}"
            )

            if args.cooldown > 0:
                console.print(f"[dim]  Cooling down {args.cooldown:.0f}s for API rate-limit window...[/dim]")
                time.sleep(args.cooldown)

        if interrupted:
            break

    records = [
        completed[(c.name, t.task_id)]
        for c in ABLATION_CONFIGS
        for t in BENCHMARK_TASKS
        if (c.name, t.task_id) in completed
    ]
    if not records:
        return

    summary_table = Table(title="Aegis-Forge Controlled Ablation Scorecard (Hidden Acceptance Evaluation)")
    summary_table.add_column("Configuration", style="magenta")
    summary_table.add_column("Tasks", justify="right")
    summary_table.add_column("Self-QA Pass", justify="right")
    summary_table.add_column("Hidden Pass@K", justify="right", style="bold green")
    summary_table.add_column("Lucky-Pass Gap", justify="right", style="yellow")
    summary_table.add_column("Avg Repairs", justify="right")
    summary_table.add_column("Avg Tokens", justify="right")
    summary_table.add_column("Total Cost (USD)", justify="right", style="cyan")

    md_lines = [
        "# Aegis-Forge Empirical Ablation Scorecard",
        "",
        "| Configuration | Tasks | Self-QA Pass | Hidden Pass@K | Lucky-Pass Gap | Avg Repairs | Avg Tokens | Total Cost (USD) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cfg in ABLATION_CONFIGS:
        subset = [r for r in records if r.ablation == cfg.name]
        if not subset:
            continue
        n = len(subset)
        self_rate = 100.0 * sum(r.self_reported_pass for r in subset) / n
        hidden_rate = 100.0 * sum(r.hidden_acceptance_pass for r in subset) / n
        gap_rate = 100.0 * sum(r.lucky_pass_gap for r in subset) / n
        avg_repairs = sum(r.repair_cycles_used for r in subset) / n
        avg_tokens = sum(r.total_tokens for r in subset) / n
        tot_cost = sum(r.est_cost_usd for r in subset)

        summary_table.add_row(
            cfg.name,
            f"{n}/{len(BENCHMARK_TASKS)}",
            f"{self_rate:.1f}%",
            f"{hidden_rate:.1f}%",
            f"{gap_rate:.1f}%",
            f"{avg_repairs:.2f}",
            f"{avg_tokens:,.0f}",
            f"${tot_cost:.5f}",
        )
        md_lines.append(
            f"| `{cfg.name}` | {n}/{len(BENCHMARK_TASKS)} | {self_rate:.1f}% | **{hidden_rate:.1f}%** | {gap_rate:.1f}% | "
            f"{avg_repairs:.2f} | {avg_tokens:,.0f} | ${tot_cost:.5f} |"
        )

    console.print(summary_table)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = results_dir / f"ablation_{ts}.json"
    md_path = results_dir / "latest_scorecard.md"

    json_path.write_text(json.dumps([r.model_dump() for r in records], indent=2), encoding="utf-8")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    console.print(f"[dim]Saved raw telemetry to {json_path} and Markdown table to {md_path}[/dim]")


if __name__ == "__main__":
    main()