"""Report export — markdown file, PDF via browser print."""

import os
import time
from pathlib import Path


def export_markdown(
    content: str, output_path: str | None = None, run_id: str | None = None,
) -> str:
    """Save report as markdown file. Returns the file path."""
    if output_path:
        path = Path(output_path)
    else:
        output_dir = Path(os.getcwd()) / "research-output"
        output_dir.mkdir(parents=True, exist_ok=True)
        # Runs can finish in the same second, so the run id keeps their files apart
        suffix = f"-{run_id}" if run_id else ""
        path = output_dir / f"report-{int(time.time())}{suffix}.md"

    path.write_text(content, encoding="utf-8")
    return str(path.resolve())
