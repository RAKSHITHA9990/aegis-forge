from pathlib import Path
import re
import shutil


class WorkspaceManager:
    def __init__(self, project_name: str, base_dir: str = "workspace") -> None:
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "-", project_name.strip().lower()).strip("-") or "project"
        self.base_root = Path(base_dir).resolve()
        self.root = (self.base_root / safe_name).resolve()
        if not self.root.is_relative_to(self.base_root):
            raise ValueError(f"Unsafe workspace directory: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)

    def clear(self) -> None:
        """Remove stale files from previous runs inside this project's workspace."""
        for child in self.root.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()

    def write_file(self, relative_path: str, content: str) -> Path:
        clean_rel = relative_path.lstrip("/\\")
        target = (self.root / clean_rel).resolve()

        if not target.is_relative_to(self.root):
            raise ValueError(f"Blocked unsafe path traversal attempt: {relative_path}")

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def read_file(self, relative_path: str) -> str:
        target = (self.root / relative_path.lstrip("/\\")).resolve()
        if not target.is_relative_to(self.root):
            raise ValueError(f"Blocked unsafe path read: {relative_path}")
        return target.read_text(encoding="utf-8")
