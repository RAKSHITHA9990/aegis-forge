import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from pydantic import BaseModel

_IGNORED_PACKAGES = {
    "python",
    "pip",
    "setuptools",
    "wheel",
    "stdlib",
    "standard library",
    "none",
}

_BASE_QA_TOOLS = ["pytest", "ruff", "bandit"]


class EnvSetupResult(BaseModel):
    """Result of provisioning an isolated virtual environment for a workspace."""
    venv_dir: str
    python_executable: str
    installer_used: str
    installed_packages: list[str]
    success: bool
    output: str
    duration_ms: float


class WorkspaceEnvManager:
    """Provisions and manages an isolated .venv inside a generated project workspace."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.venv_dir = self.workspace_root / ".venv"

    @property
    def python_executable(self) -> Path:
        if os.name == "nt":
            return self.venv_dir / "Scripts" / "python.exe"
        return self.venv_dir / "bin" / "python"

    @staticmethod
    def _extract_package_name(spec: str) -> str:
        """Pulls the normalized distribution name out of a requirement specifier."""
        cleaned = spec.strip().split("#", 1)[0].strip()
        if not cleaned:
            return ""
        base = re.split(r"[<>=!~;\[\s]", cleaned, maxsplit=1)[0].strip()
        return base.lower().replace("-", "_")

    @classmethod
    def sanitize_dependencies(cls, raw_deps: list[str] | None) -> list[str]:
        """Filters out stdlib modules, blanks, and duplicates from LLM-proposed deps."""
        if not raw_deps:
            return []

        stdlib_names = {name.lower() for name in sys.stdlib_module_names}
        cleaned: list[str] = []
        seen: set[str] = set()

        for dep in raw_deps:
            spec = dep.strip().split("#", 1)[0].strip()
            if not spec:
                continue
            pkg_name = cls._extract_package_name(spec)
            if (
                not pkg_name
                or pkg_name in _IGNORED_PACKAGES
                or pkg_name in stdlib_names
                or pkg_name in seen
            ):
                continue
            seen.add(pkg_name)
            cleaned.append(spec)

        return cleaned

    def _clean_env(self) -> dict[str, str]:
        """Return a subprocess environment isolated from the host aegis-forge venv."""
        env = os.environ.copy()
        env.pop("VIRTUAL_ENV", None)
        env.pop("PYTHONPATH", None)
        env["PYTHONUTF8"] = "1"
        return env

    def provision(
        self,
        dependencies: list[str] | None = None,
        include_qa_tools: bool = True,
        timeout_seconds: int = 180,
    ) -> EnvSetupResult:
        """Creates .venv (if absent), writes requirements.txt, and installs packages."""
        start = time.perf_counter()
        project_deps = self.sanitize_dependencies(dependencies)

        # Write reproducible requirements.txt for the generated project
        req_file = self.workspace_root / "requirements.txt"
        if project_deps:
            req_file.write_text("\n".join(project_deps) + "\n", encoding="utf-8")

        # Merge project dependencies with QA/static-analysis tools (deduplicated)
        install_list = list(project_deps)
        existing_names = {self._extract_package_name(d) for d in install_list}
        if include_qa_tools:
            for tool in _BASE_QA_TOOLS:
                if tool not in existing_names:
                    install_list.append(tool)
                    existing_names.add(tool)

        uv_bin = shutil.which("uv")
        installer_used = "uv" if uv_bin else "venv+pip"
        env = self._clean_env()
        logs: list[str] = []

        try:
            # 1. Create the isolated virtual environment if not already present
            if not self.python_executable.exists():
                if uv_bin:
                    create_cmd = [uv_bin, "venv", str(self.venv_dir), "--python", sys.executable]
                else:
                    create_cmd = [sys.executable, "-m", "venv", str(self.venv_dir)]

                create_proc = subprocess.run(
                    create_cmd,
                    cwd=self.workspace_root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
                logs.append((create_proc.stdout + "\n" + create_proc.stderr).strip())
                if create_proc.returncode != 0:
                    return EnvSetupResult(
                        venv_dir=str(self.venv_dir),
                        python_executable=str(self.python_executable),
                        installer_used=installer_used,
                        installed_packages=[],
                        success=False,
                        output="\n".join(filter(None, logs)),
                        duration_ms=round((time.perf_counter() - start) * 1000, 2),
                    )

            # 2. Install project deps + QA tools strictly inside the workspace venv
            if install_list:
                if uv_bin:
                    install_cmd = [
                        uv_bin,
                        "pip",
                        "install",
                        "--python",
                        str(self.python_executable),
                        *install_list,
                    ]
                else:
                    install_cmd = [
                        str(self.python_executable),
                        "-m",
                        "pip",
                        "install",
                        "--disable-pip-version-check",
                        "-q",
                        *install_list,
                    ]

                install_proc = subprocess.run(
                    install_cmd,
                    cwd=self.workspace_root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
                logs.append((install_proc.stdout + "\n" + install_proc.stderr).strip())
                success = install_proc.returncode == 0
            else:
                success = True

        except subprocess.TimeoutExpired as exc:
            logs.append(f"Environment setup timed out after {timeout_seconds}s: {exc}")
            success = False
        except Exception as exc:
            logs.append(f"Environment setup failed: {exc}")
            success = False

        return EnvSetupResult(
            venv_dir=str(self.venv_dir),
            python_executable=str(self.python_executable),
            installer_used=installer_used,
            installed_packages=install_list if success else [],
            success=success,
            output="\n".join(filter(None, logs)),
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
        )