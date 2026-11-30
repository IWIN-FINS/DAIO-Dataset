"""Resolve released DAIO trajectories from the shared index."""
import csv
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/dataset.yaml"


def records(config=CONFIG, data_root=None):
    settings = yaml.safe_load(Path(config).read_text(encoding="utf8"))
    root = Path(data_root or ROOT / settings["data_root"]).resolve()
    with (root / settings["index"]).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    sources = {}
    tests = set()
    for row in rows:
        split = row["split"]
        path = (root / row["file"]).resolve()
        if split not in ("train", "val", "test") or path.parent != root / split or not path.is_file():
            raise ValueError(f"Invalid {split} trajectory: {path}")
        if path in seen or sources.setdefault(row["recording"], split) != split:
            raise ValueError(f"Duplicate or overlapping record: {path}")
        seen.add(path)
        if split == "test":
            number = int(row["test"])
            if number in tests:
                raise ValueError(f"Duplicate test number {number}")
            tests.add(number)
        elif row["test"]:
            raise ValueError(f"Unexpected test number for {path}")
        row["path"] = path
    return rows


def splits(config=CONFIG, data_root=None):
    rows = records(config, data_root)
    return {split: [r["path"] for r in sorted(rows, key=lambda r: int(r["test"] or 0))
                    if r["split"] == split] for split in ("train", "val", "test")}


def test_path(number):
    return next(r["path"] for r in records() if r["test"] == str(number))
