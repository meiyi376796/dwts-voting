#!/usr/bin/env python3
"""Run the foundation pipeline and all research models."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    """Run the foundation pipeline and all research models."""
    from dwts_voting.research_pipeline import main as run

    run()


if __name__ == "__main__":
    main()
