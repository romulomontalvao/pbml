"""Execute the course notebooks and collect their headline numbers.

Each notebook is stored as a jupytext percent script (notebooks/NN_name.py).
This script executes it, saves the executed notebook with its outputs next to
the script (full mode only), and merges every notebook's results/<stem>.json
into results/results.json together with the hardware and library versions.

    uv run python scripts/run_all.py                 # all notebooks, full training
    uv run python scripts/run_all.py --only 05_helmholtz_inverse
    uv run python scripts/run_all.py --smoke         # short runs, nothing saved
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
RESULTS_DIR = ROOT / "results"
RESULT_LINE = re.compile(r"^RESULT (\w+) = (\S+)\s*$", re.M)


def execute_notebook(py_path: Path, results_dir: Path, smoke: bool) -> nbformat.NotebookNode:
    """Run one jupytext script as a notebook; it writes results_dir/<stem>.json."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    nb = jupytext.read(py_path)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    env_backup = {k: os.environ.get(k) for k in ("PBML_SMOKE", "PBML_RESULTS_DIR", "MPLBACKEND")}
    os.environ["PBML_SMOKE"] = "1" if smoke else "0"
    os.environ["PBML_RESULTS_DIR"] = str(results_dir.resolve())
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    try:
        NotebookClient(nb, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(py_path.parent)}}).execute()
    finally:
        for k, v in env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return nb


def all_output_text(nb: nbformat.NotebookNode) -> str:
    """Concatenate the text of every stream and text/plain output."""
    parts = []
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                parts.append(out.get("text", ""))
            elif "data" in out and "text/plain" in out["data"]:
                parts.append(out["data"]["text/plain"])
    return "\n".join(parts)


def printed_results(nb: nbformat.NotebookNode) -> dict[str, str]:
    """The 'RESULT key = value' lines a notebook printed, as strings."""
    return dict(RESULT_LINE.findall(all_output_text(nb)))


def _processor() -> str:
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def merge_results(results_dir: Path) -> dict:
    """Merge results_dir/<stem>.json files into results_dir/results.json."""
    import flax
    import jax
    import optax

    results_dir = Path(results_dir)
    merged = {
        "meta": {
            "date": _dt.date.today().isoformat(),
            "platform": platform.platform(),
            "processor": _processor(),
            "python": platform.python_version(),
            "jax": jax.__version__,
            "flax": flax.__version__,
            "optax": optax.__version__,
            "jax_backend": jax.default_backend(),
        }
    }
    for path in sorted(results_dir.glob("*.json")):
        if path.name != "results.json":
            merged[path.stem] = json.loads(path.read_text())
    (results_dir / "results.json").write_text(json.dumps(merged, indent=2) + "\n")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="STEM", help="notebook stems to run")
    parser.add_argument("--smoke", action="store_true", help="short runs into a temporary folder")
    args = parser.parse_args()

    paths = sorted(NOTEBOOK_DIR.glob("[0-9][0-9]_*.py"))
    if args.only:
        paths = [p for p in paths if p.stem in args.only]
        missing = set(args.only) - {p.stem for p in paths}
        if missing:
            parser.error(f"unknown notebooks: {sorted(missing)}")

    results_dir = Path(tempfile.mkdtemp()) if args.smoke else RESULTS_DIR
    for path in paths:
        t0 = time.perf_counter()
        print(f"running {path.stem} ...", flush=True)
        nb = execute_notebook(path, results_dir, smoke=args.smoke)
        if not args.smoke:
            nbformat.write(nb, path.with_suffix(".ipynb"))
        print(f"  done in {time.perf_counter() - t0:.0f} s", flush=True)
    if not args.smoke:
        merge_results(results_dir)
        print(f"wrote {results_dir / 'results.json'}")


if __name__ == "__main__":
    main()
