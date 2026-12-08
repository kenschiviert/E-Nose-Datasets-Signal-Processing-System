from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from enose_sps.loaders import DATASET_FOLDERS, export_unified_csv, load_dataset


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Export audited e-nose records as unified CSV files.")
    parser.add_argument("--data-root", type=Path, default=project_root / "Datasets" / "Datasets")
    parser.add_argument("--output", type=Path, default=project_root / "results" / "data")
    args = parser.parse_args()
    manifest: dict[str, object] = {"datasets": {}, "format": "unified-csv-v1"}

    for dataset in DATASET_FOLDERS:
        result = load_dataset(dataset, args.data_root)
        output_folder = args.output / dataset
        labels = Counter(record.label for record in result.records if record.label is not None)
        nonfinite = sum(int((~np.isfinite(record.signals)).sum()) for record in result.records)
        for record in result.records:
            export_unified_csv(record, output_folder / f"{record.name}.csv")
        manifest["datasets"][dataset] = {
            "record_count": len(result.records),
            "signal_rows": sum(len(record.axis) for record in result.records),
            "channel_counts": sorted({len(record.channels) for record in result.records}),
            "record_lengths": {
                "min": min(len(record.axis) for record in result.records),
                "max": max(len(record.axis) for record in result.records),
            },
            "labels": dict(sorted(labels.items())),
            "nonfinite_signal_values": nonfinite,
            "warnings": result.warnings,
        }
        print(f"{dataset}: exported {len(result.records)} recordings to {output_folder}")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Manifest: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()