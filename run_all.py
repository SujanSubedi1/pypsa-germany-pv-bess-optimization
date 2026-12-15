"""Run the eight scripts sequentially using the active Python environment."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = sorted((ROOT / "scripts").glob("[0-9][0-9]_*.py"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", type=int, choices=range(1,9),
                        default=list(range(1,9)), help="Select stages; upstream inputs must exist.")
    args = parser.parse_args()
    if len(SCRIPTS) != 8:
        raise SystemExit("Expected eight numbered modelling scripts.")
    if 2 in args.stages and not (ROOT / "data/germany_day_ahead_2025.csv").is_file():
        raise SystemExit("Missing data/germany_day_ahead_2025.csv. See data/README.md.")
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    for path in SCRIPTS:
        if int(path.name[:2]) not in args.stages:
            continue
        print(f"\n=== {path.name} ===", flush=True)
        subprocess.run([sys.executable, str(path)], cwd=ROOT, env=env, check=True)
    print("Selected stages finished.")

if __name__ == "__main__":
    main()
