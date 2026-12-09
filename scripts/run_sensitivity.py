#!/usr/bin/env python3
"""Run top-parameter and ESS sensitivity analyses without retuning."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dwts_voting.paths import OUTPUTS, PROCESSED_DATA  # noqa: E402
from dwts_voting.sensitivity import run_sensitivity  # noqa: E402
from dwts_voting.serialization import json_safe  # noqa: E402


def main() -> None:
    """Parse arguments and run the sensitivity analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tuning",
        type=Path,
        default=OUTPUTS / "models" / "hyperparameter_tuning.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUTS / "sensitivity"
    )
    parser.add_argument("--n-configs", type=int, default=3)
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--keep-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=202602)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="use 4000 draws and 800 retained particles for a smoke run",
    )
    args = parser.parse_args()
    if args.quick:
        args.draws = 4000
        args.keep_samples = 800

    summary = run_sensitivity(
        panel=pd.read_csv(PROCESSED_DATA / "panel.csv"),
        events=pd.read_csv(PROCESSED_DATA / "events.csv"),
        tuning=pd.read_csv(args.tuning),
        output_dir=args.output_dir,
        n_configs=args.n_configs,
        draws=args.draws,
        keep_samples=args.keep_samples,
        seed=args.seed,
    )
    print(json.dumps(json_safe(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
