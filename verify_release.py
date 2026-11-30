"""Verify the DAIO Dataset using only the Python standard library."""
import csv
import hashlib
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_segment(row, meta, hashes):
    relative = row["file"]
    path = DATA / relative
    count = int(row["samples"])
    check(relative == f'{row["split"]}/{path.name}', relative)
    check(row["sha256"] == hashes["data/" + relative] == meta["sha256"], relative)
    check(meta["segment_id"] == path.stem and meta["source_relative_path"] == row["recording"], relative)
    check(count == int(meta["frame_count"]), relative)
    mapping = meta["row_map_relative_path"]
    check(mapping == "metadata/row_maps/" + relative and "data/" + mapping in hashes, mapping)
    indices, times, source_rows = (json.loads(meta[key]) for key in
        ("rpm_saturation_sample_indices", "rpm_saturation_times_s", "rpm_saturation_source_rows"))
    check(len(indices) == len(set(indices)) == len(times) == len(source_rows), relative)
    anomalies = dict(zip(indices, zip(times, source_rows)))
    repaired = set(json.loads(meta["repaired_sample_indices"]))
    intervals = json.loads(meta["network_window_exclusion_end_intervals_s"])
    check(all(0 <= i < count for i in repaired | set(indices)), relative)
    check(all(a <= b for a, b in intervals), relative)
    with path.open(encoding="utf-8-sig", newline="") as data, (DATA / mapping).open(encoding="utf8", newline="") as maps:
        samples = csv.reader(data)
        time_col = next(samples).index("sample_time_s")
        length = 0
        for i, (sample, entry) in enumerate(zip_longest(samples, csv.DictReader(maps))):
            check(sample is not None and entry is not None, mapping)
            t = float(sample[time_col])
            check(int(entry["sample_index"]) == i and abs(float(entry["sample_time_s"]) - t) < 1e-8, mapping)
            if i in anomalies:
                expected, source = anomalies[i]
                check(abs(t - expected) < 1e-8 and int(entry["source_csv_line"]) == source, mapping)
                check(any(a <= t <= b for a, b in intervals), relative)
            length += 1
    check(length == count, relative)


def main():
    hashes = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT) and name not in hashes and digest(path) == expected, name)
        hashes[name] = expected
    rows = read_rows(DATA / "index.csv")
    metadata = read_rows(DATA / "metadata/manifest.csv")
    meta = {r["processed_relative_path"]: r for r in metadata}
    check(Counter(r["split"] for r in rows) == {"train": 49, "val": 2, "test": 4}, "Split counts")
    check(len(meta) == len(metadata) == len(rows) == len({r["sha256"] for r in rows}) == 55, "Segment count")
    check(set(meta) == {r["file"] for r in rows}, "Metadata membership")
    actual = {p.relative_to(DATA).as_posix() for split in ("train", "val", "test") for p in (DATA/split).glob("*.csv")}
    check(actual == set(meta), "Split directories")
    check(len({r["recording"] for r in rows}) == len({(r["recording"], r["split"]) for r in rows}) == 54, "Source split leakage")
    tests = sorted((r["test"], r["recording"]) for r in rows if r["split"] == "test")
    check(tests == list(zip("1234", ["025_demo.csv", "028_demo.csv", "029_demo.csv", "030_demo.csv"])), "Test numbering")
    check({r["recording"] for r in rows if r["split"] == "val"} == {"026_demo.csv", "027_demo.csv"}, "Validation membership")
    for row in rows:
        verify_segment(row, meta[row["file"]], hashes)
    models = read_rows(ROOT / "models/index.csv")
    check(len({m["file"] for m in models}) == len(models) == 8, "Model count")
    for m in models:
        check(hashes[m["file"]] == m["sha256"], m["file"])
    print(f"Verified {len(hashes)} files, 55 segments, 54 source recordings and 8 checkpoints.")


if __name__ == "__main__":
    main()
