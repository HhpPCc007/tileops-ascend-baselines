"""Validate reservation evidence and replay all 15 official profiling windows."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from complete_profile import replay_coverage

OP = "DSASeparateKVFwdOp"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("case_id")
    args = parser.parse_args()
    root = args.run.resolve()
    guard = json.loads((root / "guard.json").read_bytes())
    assert guard["phase"] == "finished"
    assert guard["exit_code"] == guard["workload_exit_code"] == 0
    assert guard["performance_valid"] and guard["workload_completed"]
    assert not guard["conflict_detected"] and not guard["visibility_lost"]

    rows = [
        json.loads(line)
        for line in (root / "evidence" / f"{OP}.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 1
    (row,) = rows
    assert (row["op"], row["case_id"], row["status"]) == (OP, args.case_id, "passed")
    checks, measurement = row["correctness"], row["measurement"]
    assert checks["checked_outputs"] == checks["total_outputs"] > 0
    assert not checks.get("unchecked_reason")
    assert (row["warmup"], row["repeats"], row["flush_bytes"]) == (3, 15, 1 << 30)
    samples = measurement["latency_samples_ms"]
    assert len(samples) == len(replay_coverage(dict(measurement, repeats=15))) == 15
    median_ms = statistics.median(samples)
    if "latency_median_ms" in measurement:
        assert math.isclose(median_ms, measurement["latency_median_ms"], rel_tol=1e-10)
    if row.get("provider") in ("tileops", "cann-sdpa", "cann-fia", "cann-fas"):
        assert row["all_mask_row_zero"]

    sums = []
    for path in sorted((root / "evidence").rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            sums.append(f"{digest}  {path.relative_to(root).as_posix()}")
    with (root / "guard.json").open("rb") as stream:
        sums.append(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  guard.json")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"{args.case_id}: replay PASS 15/15, median={median_ms * 1000:.3f} us")


if __name__ == "__main__":
    main()
