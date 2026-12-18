"""Reproduce the analysis end to end.

    python reproduce.py

What this does:

1. Checks that the official BLS QCEW open-data API is reachable.
2. Executes ``Final_project.ipynb`` from top to bottom in a fresh kernel that
   uses the current Python interpreter. The notebook downloads the QCEW data,
   runs every estimate using ``src/analysis.py``, and rewrites ``results.json``.
3. Compares the regenerated ``results.json`` with the version that was in the
   repository before the run. Numbers must agree within floating-point
   tolerance; text and integer fields must match exactly.
4. On success, saves the executed notebook (with fresh outputs) in place.

If data retrieval, notebook execution or validation fails, the script exits
with a non-zero status, restores the original ``results.json``, and leaves
the notebook unchanged. When validation fails, the regenerated values are
written to ``results.reproduced.json`` for inspection.

Internet access is required.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "Final_project.ipynb"
RESULTS = ROOT / "results.json"
MISMATCH = ROOT / "results.reproduced.json"
PROBE_URL = "https://data.bls.gov/cew/data/api/2022/1/industry/4571.csv"

# Floating-point agreement required between saved and regenerated results.
REL_TOL = 1e-6
ABS_TOL = 1e-9

HEADLINE = [
    ("effect_pct", "Baseline DiD effect (%)", "{:+.2f}"),
    ("jobs_effect", "Approximate jobs effect", "{:+,.0f}"),
    ("ci_low_pct", "95% CI lower (%)", "{:+.2f}"),
    ("ci_high_pct", "95% CI upper (%)", "{:+.2f}"),
    ("pretrend_adjusted_pct", "Pre-trend-adjusted effect (%)", "{:+.2f}"),
    ("placebo_p", "Placebo-rank p-value", "{:.2f}"),
    ("states", "States (Oregon + controls)", "{}"),
    ("n", "Observations", "{:,}"),
]


def fail(message: str, original: bytes | None = None) -> None:
    """Print an error, restore results.json if needed, and exit with status 1."""
    if original is not None and RESULTS.read_bytes() != original:
        RESULTS.write_bytes(original)
        message += "\nThe original results.json has been restored."
    print(f"\nREPRODUCTION FAILED: {message}", file=sys.stderr)
    sys.exit(1)


def check_bls_access() -> None:
    import requests

    try:
        response = requests.get(PROBE_URL, timeout=60, stream=True)
        response.raise_for_status()
        response.close()
    except requests.RequestException as exc:
        fail(
            "Could not reach the BLS QCEW API "
            f"({PROBE_URL}).\n{type(exc).__name__}: {exc}\n"
            "Reproduction requires internet access to data.bls.gov."
        )


def execute_notebook(timeout: int):
    """Execute the notebook with a kernel bound to this Python interpreter."""
    import nbformat
    from ipykernel.kernelspec import write_kernel_spec
    from jupyter_client.kernelspec import KernelSpecManager
    from jupyter_client.manager import KernelManager
    from nbclient import NotebookClient

    nb = nbformat.read(NOTEBOOK, as_version=4)

    with tempfile.TemporaryDirectory() as kernel_dir:
        # A private kernelspec pointing at sys.executable, so the notebook runs
        # in this environment rather than whatever "python3" kernel is installed.
        write_kernel_spec(path=str(Path(kernel_dir) / "python3"))
        ksm = KernelSpecManager(kernel_dirs=[kernel_dir], ensure_native_kernel=False)
        km = KernelManager(kernel_name="python3", kernel_spec_manager=ksm)

        client = NotebookClient(
            nb,
            km=km,
            timeout=timeout,
            resources={"metadata": {"path": str(ROOT)}},
        )
        client.execute()

    return nb


def compare(reference: dict, regenerated: dict) -> list[str]:
    problems = []
    for key in sorted(set(reference) | set(regenerated)):
        if key not in regenerated:
            problems.append(f"{key}: missing from regenerated results")
            continue
        if key not in reference:
            problems.append(f"{key}: not in saved results")
            continue
        old, new = reference[key], regenerated[key]
        if isinstance(old, float) or isinstance(new, float):
            if not math.isclose(float(old), float(new), rel_tol=REL_TOL, abs_tol=ABS_TOL):
                problems.append(f"{key}: saved {old!r}, regenerated {new!r}")
        elif old != new:
            problems.append(f"{key}: saved {old!r}, regenerated {new!r}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--timeout", type=int, default=1800,
        help="Per-cell execution timeout in seconds (default: 1800).",
    )
    args = parser.parse_args()

    for path in (NOTEBOOK, ROOT / "src" / "analysis.py", RESULTS):
        if not path.exists():
            fail(f"Required file not found: {path.relative_to(ROOT)}")

    original = RESULTS.read_bytes()
    reference = json.loads(original)

    print("[1/3] Checking access to the BLS QCEW API ...")
    check_bls_access()

    print(f"[2/3] Executing {NOTEBOOK.name} (downloads 16 quarterly QCEW files) ...")
    try:
        executed = execute_notebook(args.timeout)
    except Exception as exc:  # CellExecutionError, kernel start-up errors, timeouts
        detail = re.sub(r"\x1b\[[0-9;]*m", "", str(exc))  # strip ANSI colours
        fail(f"Notebook execution stopped.\n{type(exc).__name__}: {detail}", original)

    print("[3/3] Validating regenerated results.json against the saved estimates ...")
    try:
        regenerated = json.loads(RESULTS.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"Could not read regenerated results.json: {exc}", original)

    if RESULTS.read_bytes() == original:
        print("      (regenerated file is byte-identical to the saved one)")

    problems = compare(reference, regenerated)
    if problems:
        MISMATCH.write_text(json.dumps(regenerated, indent=2) + "\n")
        fail(
            "Regenerated results differ from the saved estimates "
            f"(rel_tol={REL_TOL}, abs_tol={ABS_TOL}):\n  - "
            + "\n  - ".join(problems)
            + f"\nRegenerated values were written to {MISMATCH.name}. "
            "A likely cause is a revision of the BLS QCEW source data.",
            original,
        )

    import nbformat
    nbformat.write(executed, NOTEBOOK)

    print("\nHeadline results (regenerated):")
    for key, label, fmt in HEADLINE:
        print(f"  {label:<32} {fmt.format(regenerated[key])}")
    print(
        f"\nREPRODUCTION SUCCEEDED: all {len(reference)} fields in results.json match "
        f"the saved estimates (rel_tol={REL_TOL}).\n"
        f"Executed notebook saved to {NOTEBOOK.name}."
    )


if __name__ == "__main__":
    main()
