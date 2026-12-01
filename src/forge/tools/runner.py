from dataclasses import dataclass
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


def run_pytest(workspace_root: str | Path, timeout_seconds: int = 30) -> TestRunResult:
    """Run pytest inside the generated workspace and capture concise diagnostics."""
    root = Path(workspace_root).resolve()
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    extra_paths = [str(root), str(root / "src")]
    if existing_pp:
        extra_paths.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(extra_paths)

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        combined = "\n".join(part for part in [proc.stdout.strip(), proc.stderr.strip()] if part)
        # Pytest exit code 5 means no tests were collected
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
