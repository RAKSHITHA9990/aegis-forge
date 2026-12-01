from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys


@dataclass
class TestRunResult:
    passed: bool
    exit_code: int
    output: str
    no_tests_found: bool = False


@dataclass
class StaticAnalysisResult:
    passed: bool
    ruff_issue_count: int
    bandit_issue_count: int
    output: str


def _sandbox_env(root: Path, isolated: bool) -> dict[str, str]:
    """Build a clean subprocess environment scoped to the workspace."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    extra_paths = [str(root), str(root / "src")]
    if isolated:
        env.pop("VIRTUAL_ENV", None)
        env["PYTHONPATH"] = os.pathsep.join(extra_paths)
    else:
        existing_pp = env.get("PYTHONPATH", "")
        if existing_pp:
            extra_paths.append(existing_pp)
        env["PYTHONPATH"] = os.pathsep.join(extra_paths)
    return env


def run_pytest(
    workspace_root: str | Path,
    python_executable: str | Path | None = None,
    timeout_seconds: int = 45,
) -> TestRunResult:
    """Run pytest inside the generated workspace (using isolated .venv if provided)."""
    root = Path(workspace_root).resolve()
    py_exe = str(python_executable) if python_executable else sys.executable
    env = _sandbox_env(root, isolated=python_executable is not None)

    try:
        proc = subprocess.run(
            [py_exe, "-m", "pytest", "-q", "--tb=short"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        combined = "\n".join(part for part in [proc.stdout.strip(), proc.stderr.strip()] if part)
        no_tests = proc.returncode == 5
        return TestRunResult(
            passed=(proc.returncode == 0 or no_tests),
            exit_code=proc.returncode,
            output=combined[-4000:] if combined else "(no output)",
            no_tests_found=no_tests,
        )
    except subprocess.TimeoutExpired:
        return TestRunResult(
            passed=False,
            exit_code=-1,
            output=f"pytest timed out after {timeout_seconds}s.",
        )


def _rel_display(path_str: str, root: Path) -> str:
    try:
        return Path(path_str).resolve().relative_to(root).as_posix()
    except Exception:
        return path_str.replace("\\", "/")


def run_static_checks(
    workspace_root: str | Path,
    python_executable: str | Path | None = None,
    timeout_seconds: int = 45,
) -> StaticAnalysisResult:
    """Run Ruff (static correctness) and Bandit (medium/high security) inside the workspace."""
    root = Path(workspace_root).resolve()
    py_exe = str(python_executable) if python_executable else sys.executable
    env = _sandbox_env(root, isolated=python_executable is not None)

    sections: list[str] = []
    ruff_count = 0
    bandit_count = 0

    # 1. Ruff static analysis (default E4, E7, E9, F rules catch real bugs without line-length noise)
    try:
        ruff_proc = subprocess.run(
            [py_exe, "-m", "ruff", "check", "--exclude", ".venv", "--output-format", "json", "."],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        raw_stdout = ruff_proc.stdout.strip()
        if raw_stdout.startswith("["):
            issues = json.loads(raw_stdout)
            ruff_count = len(issues)
            if issues:
                lines = []
                for item in issues[:25]:
                    rel = _rel_display(item.get("filename", ""), root)
                    loc = item.get("location", {})
                    row = loc.get("row", "?")
                    col = loc.get("column", "?")
                    code = item.get("code", "RUFF")
                    msg = item.get("message", "")
                    lines.append(f"  - {rel}:{row}:{col} [{code}] {msg}")
                sections.append(f"Ruff Static Violations ({ruff_count}):\n" + "\n".join(lines))
        elif ruff_proc.returncode not in (0, 1):
            ruff_count = 1
            sections.append(f"Ruff execution error:\n{(ruff_proc.stderr or ruff_proc.stdout).strip()}")
    except Exception as exc:
        ruff_count = 1
        sections.append(f"Ruff check failed to execute: {exc}")

    # 2. Bandit security audit (Medium & High severity only, skipping test asserts B101 and .venv)
    try:
        exclude_dirs = f"{root / '.venv'},{root / 'tests'}"
        bandit_proc = subprocess.run(
            [py_exe, "-m", "bandit", "-r", ".", "-x", exclude_dirs, "-s", "B101", "-ll", "-f", "json"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        raw_stdout = bandit_proc.stdout.strip()
        if raw_stdout.startswith("{"):
            payload = json.loads(raw_stdout)
            raw_results = payload.get("results", [])
            filtered = []
            for r in raw_results:
                rel = _rel_display(r.get("filename", ""), root)
                if rel.startswith(".venv/") or rel.startswith("tests/"):
                    continue
                filtered.append((rel, r))
            bandit_count = len(filtered)
            if filtered:
                lines = []
                for rel, r in filtered[:25]:
                    sev = r.get("issue_severity", "MEDIUM")
                    test_id = r.get("test_id", "B000")
                    line_no = r.get("line_number", "?")
                    text = r.get("issue_text", "")
                    lines.append(f"  - [{sev}][{test_id}] {rel}:{line_no} - {text}")
                sections.append(f"Bandit Security Findings ({bandit_count}):\n" + "\n".join(lines))
        elif bandit_proc.returncode not in (0, 1):
            bandit_count = 1
            sections.append(f"Bandit execution error:\n{(bandit_proc.stderr or bandit_proc.stdout).strip()}")
    except Exception as exc:
        bandit_count = 1
        sections.append(f"Bandit check failed to execute: {exc}")

    passed = (ruff_count == 0 and bandit_count == 0)
    output = "\n\n".join(sections) if sections else "Ruff: 0 issues | Bandit (Medium/High): 0 findings"
    return StaticAnalysisResult(
        passed=passed,
        ruff_issue_count=ruff_count,
        bandit_issue_count=bandit_count,
        output=output[-4000:],
    )