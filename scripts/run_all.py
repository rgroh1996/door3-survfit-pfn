"""End-to-end runner: offline pytest -> live TabPFN-4 + Autofit benchmarks -> figures -> executed demo.ipynb."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    py = sys.executable
    _run([py, "-m", "pytest", "tests/", "-v"])
    _run([py, "scripts/run_benchmarks.py", *sys.argv[1:]])
    _run([py, "scripts/render_visuals.py"])
    _run([py, "scripts/build_notebook.py"])
    print("\nAll SurvFit-PFN benchmarks, visuals, and demo.ipynb built successfully!")


if __name__ == "__main__":
    main()
