"""Kaggle GPU job for Resolve-7B (2x T4). Generated per job; see kaggle/README.md.

Clones the public repo at a pinned commit, installs vLLM in its own environment
and the resolve package in another, fetches tau2-bench data at its pinned
commit, then runs one package entry point. No secrets are used or printed.
"""

import os
import subprocess
from pathlib import Path

REPO = "https://github.com/Karanpatel3114/resolve-7b.git"
COMMIT = "__RESOLVE_COMMIT__"  # stamped at push time; must already be on GitHub
VLLM_VERSION = "0.34.0"
WORK = Path("/tmp/resolve-7b")  # outside /kaggle/working so it isn't saved as output
VLLM_ENV = Path("/tmp/vllm-env")
OUT = Path("/kaggle/working/results")
ENTRIES: list[str] = __ENTRIES__  # package commands from the job's entry.txt, one per line


def sh(cmd: str, **kwargs: object) -> None:
    print(f"+ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kwargs)  # noqa: S602 (fixed commands)


OUT.mkdir(parents=True, exist_ok=True)
smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
(OUT / "nvidia-smi.txt").write_text(smi)
print(smi, flush=True)

sh(f"git clone --quiet {REPO} {WORK}")
sh(f"git -C {WORK} checkout --quiet {COMMIT}")
sh("pip install --quiet uv")
sh(f"uv venv --quiet --python 3.12 {VLLM_ENV}")
sh(f"uv pip install --quiet --python {VLLM_ENV}/bin/python vllm=={VLLM_VERSION}")
sh("uv sync --frozen --quiet", cwd=WORK)

env = {
    **os.environ,
    "TAU2_DATA_DIR": str(WORK / "data" / "tau2"),
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "VLLM_BIN": str(VLLM_ENV / "bin" / "vllm"),
    "OUT": str(OUT),
}
sh("uv run python -m resolve.tau2_data", cwd=WORK, env=env)
failed = []
for entry in ENTRIES:  # later commands still run if an earlier one fails...
    required = entry.startswith("!")  # ...unless it is marked required with "!"
    command = entry.removeprefix("!").strip()
    try:
        sh(f"uv run {command}", cwd=WORK, env=env)
    except subprocess.CalledProcessError as exc:
        print(f"FAILED ({exc.returncode}): {command}", flush=True)
        failed.append(command)
        if required:
            print("A required step failed; stopping to save GPU quota.", flush=True)
            break
print("Job finished; results in", OUT, flush=True)
if failed:
    raise SystemExit(f"{len(failed)} of {len(ENTRIES)} commands failed")
