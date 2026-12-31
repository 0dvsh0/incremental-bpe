"""Run after installing the selected wheel into this interpreter."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(name, *args):
    subprocess.run([sys.executable, "-I", "-B", str(ROOT / name), *args], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["blood", "tiktoken"])
    parser.add_argument("--full", action="store_true", help="native campaign and ctypes stress")
    args = parser.parse_args()
    os.environ["IBPE_BACKEND"] = args.backend
    run("tests/test_public.py")
    check = "evidence/release-review/check_release.py"
    if args.full:
        run(check, "--campaign")
        run(check, "--campaign", "--profile", "o200k_base")
    if args.backend == "blood":
        run(check)
        if args.full:
            run(check, "--interval", "0.00001")
            run(check, "--ctypes")
            run(check, "--ctypes", "--interval", "0.00001")
            run("scripts/smoke_ctypes.py")
