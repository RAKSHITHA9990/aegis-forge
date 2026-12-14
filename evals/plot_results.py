import json
from pathlib import Path
from rich.console import Console
from rich.table import Table
from evals.run_benchmark import ABLATION_CONFIGS, _load_checkpoint

console = Console()

DISPLAY_LABELS = {
    "B0_single_shot": "B0: Single-Shot\n(No Repair)",
    "B1_self_heal": "B1: Self-Heal\n(Pytest Loop)",
    "B2_aegis_verified": "B2: Aegis-Verified\n(+Ruff & Bandit)",
}


def main() -> None:
    results_dir = Path("evals") / "results"
    checkpoint_path = results_dir / "checkpoint.jsonl"
    completed = _load_checkpoint(checkpoint_path)

    if not completed:
        console.print(f"[bold red]No benchmark records found at {checkpoint_path}.[/bold red]")
        return

    records = list(completed.values())

    diag_table = Table(title="Per-Task Empirical Breakdown (Self-QA vs. Hidden Acceptance)")
    diag_table.add_column("Task ID", style="cyan")
    diag_table.add_column("Ablation", style="magenta")
    diag_table.add_column("Self-QA", justify="center")
    diag_table.add_column("Hidden Pass", justify="center")
    diag_table.add_column("Lucky Gap", justify="center")
    diag_table.add_column("Repairs", justify="right")
    diag_table.add_column("Tokens", justify="right")
    diag_table.add_column("Cost (USD)", justify="right")

    for cfg in ABLATION_CONFIGS:
        for r in [rec for rec in records if rec.ablation == cfg.name]:
            self_badge = "[green]PASS[/green]" if r.self_reported_pass else "[red]FAIL[/red]"
            hid_badge = "[green]PASS[/green]" if r.hidden_acceptance_pass else "[red]FAIL[/red]"
            gap_badge = "[bold yellow]YES[/bold yellow]" if r.lucky_pass_gap else "[dim]-[/dim]"
            diag_table.add_row(
                r.task_id,
                r.ablation,
                self_badge,
                hid_badge,
                gap_badge,
                str(r.repair_cycles_used),
                f"{r.total_tokens:,}",
                f"${r.est_cost_usd:.5f}",
            )
    console.print(diag_table)

    labels: list[str] = []
    self_rates: list[float] = []
    hidden_rates: list[float] = []
    lucky_gaps: list[float] = []
    avg_costs: list[float] = []
    avg_tokens: list[float] = []

    for cfg in ABLATION_CONFIGS:
        subset = [r for r in records if r.ablation == cfg.name]
        if not subset:
            continue
        n = len(subset)
        labels.append(DISPLAY_LABELS.get(cfg.name, cfg.name))
        self_rates.append(100.0 * sum(r.self_reported_pass for r in subset) / n)
        hidden_rates.append(100.0 * sum(r.hidden_acceptance_pass for r in subset) / n)
        lucky_gaps.append(100.0 * sum(r.lucky_pass_gap for r in subset) / n)
        avg_costs.append(sum(r.est_cost_usd for r in subset) / n)
        avg_tokens.append(sum(r.total_tokens for r in subset) / n)

    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Self-QA vs Hidden Acceptance Pass Rate & Lucky-Pass Gap
    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    b1 = ax.bar(x - width, self_rates, width, label="Self-Reported QA Pass (%)", color="#64748b")
    b2 = ax.bar(x, hidden_rates, width, label="Hidden Acceptance Pass@K (%)", color="#16a34a")
    b3 = ax.bar(x + width, lucky_gaps, width, label="Lucky-Pass Gap (%)", color="#f59e0b")

    ax.set_ylabel("Percentage of Benchmark Tasks (%)")
    ax.set_title("Aegis-Forge Ablation: Self-QA vs. Hidden Acceptance Verification")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig1_path = results_dir / "fig1_ablation_pass_rates.png"
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)

    # Figure 2: Cost-Efficiency & Token Footprint vs. Functional Correctness
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)

    bars_cost = ax1.bar(labels, [c * 1000 for c in avg_costs], color=["#94a3b8", "#3b82f6", "#0f766e"], width=0.5)
    ax1.set_ylabel("Mean Cost per Task ($ × 10⁻³ USD)")
    ax1.set_title("Mean Inference Cost per Task")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars_cost:
        h = bar.get_height()
        ax1.annotate(
            f"${h:.2f}m",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    ax2.scatter([t / 1000 for t in avg_tokens], hidden_rates, s=140, color="#16a34a", zorder=4)
    for idx, lbl in enumerate(labels):
        clean_lbl = lbl.replace("\n", " ")
        ax2.annotate(
            clean_lbl,
            (avg_tokens[idx] / 1000, hidden_rates[idx]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8.5,
        )
    ax2.set_xlabel("Mean Total Tokens per Task (Thousands)")
    ax2.set_ylabel("Hidden Acceptance Pass@K (%)")
    ax2.set_title("Token Footprint vs. Functional Correctness")
    ax2.set_ylim(0, 110)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig2_path = results_dir / "fig2_cost_vs_accuracy.png"
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)

    summary_payload = {
        "configs": [
            {
                "ablation": cfg.name,
                "self_qa_pass_pct": round(self_rates[i], 2),
                "hidden_pass_pct": round(hidden_rates[i], 2),
                "lucky_pass_gap_pct": round(lucky_gaps[i], 2),
                "avg_cost_usd": round(avg_costs[i], 6),
                "avg_tokens": round(avg_tokens[i], 1),
            }
            for i, cfg in enumerate(ABLATION_CONFIGS)
            if i < len(labels)
        ]
    }
    (results_dir / "paper_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    console.print(f"[bold green]Generated figures:[/bold green] {fig1_path} and {fig2_path}")


if __name__ == "__main__":
    main()