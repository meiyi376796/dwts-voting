#!/usr/bin/env python3
"""Repository-local entry point; no package installation is required."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    """Run the foundation pipeline."""
    from dwts_voting.pipeline import main as run

    run()


if __name__ == "__main__":
    main()
