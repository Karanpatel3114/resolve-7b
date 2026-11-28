"""Render a Kaggle job folder: stamp the current commit and the job's entry commands.

uv run python kaggle/render.py <job> <out_dir>
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

KAGGLE = Path(__file__).resolve().parent


def render(job: str, commit: str) -> str:
    entries = [
        line.strip()
        for line in (KAGGLE / job / "entry.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    template = (KAGGLE / "job_template.py").read_text()
    return template.replace("__RESOLVE_COMMIT__", commit).replace("__ENTRIES__", json.dumps(entries))


if __name__ == "__main__":
    job, out = sys.argv[1], Path(sys.argv[2])
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(KAGGLE / job / "kernel-metadata.json", out / "kernel-metadata.json")
    (out / "job.py").write_text(render(job, commit.stdout.strip()))
    print(f"Rendered {job} at {commit.stdout.strip()} into {out}")
