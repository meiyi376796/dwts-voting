"""Command-line pipeline for deterministic foundation tables and diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .audit import audit_data, write_audit
from .descriptive import descriptive_tables
from .paths import OUTPUTS, PROCESSED_DATA, PROJECT_ROOT, RAW_DATA
from .preprocess import load_raw, preprocess


def sha256(path: str | Path) -> str:
    """Return a file's SHA-256 digest without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    """Keep generated metadata portable across machines."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def run_pipeline(
    raw_path: str | Path = RAW_DATA,
    processed_dir: str | Path = PROCESSED_DATA,
    output_dir: str | Path = OUTPUTS,
) -> dict:
    """Generate deterministic processed tables, audits and descriptive outputs."""
    raw_path = Path(raw_path).resolve()
    processed_dir = Path(processed_dir).resolve()
    output_dir = Path(output_dir).resolve()
    processed_dir.mkdir(parents=True, exist_ok=True)
    for child in ("audit", "tables"):
        (output_dir / child).mkdir(parents=True, exist_ok=True)

    raw = load_raw(raw_path)
    data = preprocess(raw)
    tables = {
        "contestants": data.contestants,
        "panel": data.panel,
        "events": data.events,
        "identity_map": data.identity_map,
    }
    for filename, table in tables.items():
        table.to_csv(
            processed_dir / f"{filename}.csv", index=False, encoding="utf-8-sig"
        )

    summary, anomalies = audit_data(raw, data)
    summary["input"] = {"path": _display_path(raw_path), "sha256": sha256(raw_path)}
    write_audit(summary, anomalies, output_dir / "audit")

    descriptions = descriptive_tables(data)
    for filename, table in descriptions.items():
        table.to_csv(
            output_dir / "tables" / f"{filename}.csv", index=False, encoding="utf-8-sig"
        )
    run_summary = {
        "status": "success",
        "input_sha256": summary["input"]["sha256"],
        "contestants": len(data.contestants),
        "active_contestant_weeks": len(data.panel),
        "settlement_events": int(data.events.kind.ne("administrative").sum()),
        "administrative_records": int(data.events.kind.eq("administrative").sum()),
        "anomaly_rows": len(anomalies),
        "processed_dir": _display_path(processed_dir),
        "output_dir": _display_path(output_dir),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return run_summary


def main() -> None:
    """Parse arguments and run the foundation pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_DATA, help="raw CSV path")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    args = parser.parse_args()
    result = run_pipeline(args.raw, args.processed_dir, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
