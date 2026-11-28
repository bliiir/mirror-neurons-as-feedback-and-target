#!/usr/bin/env python3
"""Verify the archived simulation or reproduce it in a temporary directory."""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "simulation"


def run(directory, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
    subprocess.run([sys.executable, *args], cwd=directory, env=env, check=True)


def equal(a, b, atol, rtol):
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return (math.isnan(x) and math.isnan(y)) or math.isclose(x, y, abs_tol=atol, rel_tol=rtol)


def compare(expected, actual, atol, rtol):
    names = {p.name for p in expected.glob("*.csv")}
    generated = {p.name for p in actual.glob("*.csv")}
    if names != generated:
        raise AssertionError(f"CSV file mismatch: {names ^ generated}")
    for name in sorted(names):
        with (expected / name).open(newline="") as x, (actual / name).open(newline="") as y:
            a, b = csv.reader(x), csv.reader(y)
            if next(a) != next(b):
                raise AssertionError(f"Header mismatch: {name}")
            from itertools import zip_longest
            for i, (row_a, row_b) in enumerate(zip_longest(a, b), 2):
                if row_a is None or row_b is None or len(row_a) != len(row_b):
                    raise AssertionError(f"Row mismatch: {name}:{i}")
                for j, (v, w) in enumerate(zip(row_a, row_b), 1):
                    if not equal(v, w, atol, rtol):
                        raise AssertionError(f"Mismatch: {name}:{i}:{j}: {v!r} vs {w!r}")
        print(f"PASS {name}", flush=True)
    print(f"Verified {len(names)} regenerated CSVs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--regenerate", action="store_true", help="regenerate all simulations")
    mode.add_argument("--supplement-only", action="store_true", help="reuse V10 CSVs and regenerate V16 additions")
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--rtol", type=float, default=1e-8)
    args = parser.parse_args()
    run(SOURCE, "-m", "pytest", "-q", "-p", "no:cacheprovider")
    if args.regenerate or args.supplement_only:
        with tempfile.TemporaryDirectory(prefix="mirror-verify-") as temp:
            work = Path(temp) / "simulation"
            shutil.copytree(SOURCE, work, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "dp_misgrounding_seeds.csv"))
            if args.regenerate:
                shutil.rmtree(work / "results")
                run(work, "simulate.py")
                run(work, "partial_sharing.py")
            run(work, "dp_misgrounding.py")
            run(work, "seed_checks.py")
            run(work, "review_analysis.py")
            run(work, "-m", "pytest", "-q", "-p", "no:cacheprovider")
            compare(SOURCE / "results", work / "results", args.atol, args.rtol)


if __name__ == "__main__":
    main()
