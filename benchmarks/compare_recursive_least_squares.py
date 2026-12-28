"""Compare matched RLS Release binaries in alternating process pairs."""

import argparse
import csv
from pathlib import Path
import re
import statistics
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    executables = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    pattern = re.compile(r"^RLS, parameters=(\d+), observations=192, median_ms=([\d.eE+-]+),")
    dimensions = (4, 16, 64, 128)
    pairs = 11
    records = {key: {} for key in executables}
    raw = []
    for pair in range(1, pairs + 1):
        order = ("baseline", "candidate") if pair % 2 else ("candidate", "baseline")
        for variant in order:
            output = subprocess.run(
                [str(executables[variant])], check=True, capture_output=True, text=True
            ).stdout
            raw.extend((f"PAIR {pair} {variant}\n", output))
            samples = {}
            for line in output.splitlines():
                match = pattern.match(line)
                if match is None:
                    raise ValueError(f"Unexpected benchmark output: {line}")
                dim, duration = int(match[1]), float(match[2])
                if dim in samples or not duration > 0.0:
                    raise ValueError(f"Invalid workload or timing: {line}")
                samples[dim] = duration
            if set(samples) != set(dimensions):
                raise ValueError(f"Unexpected dimensions in pair {pair}, {variant}")
            records[variant][pair] = samples

    args.output_directory.mkdir(parents=True, exist_ok=True)
    (args.output_directory / "raw.txt").write_text("".join(raw), encoding="utf-8")
    rows = []
    for dim in dimensions:
        old = [records["baseline"][p][dim] for p in range(1, pairs + 1)]
        new = [records["candidate"][p][dim] for p in range(1, pairs + 1)]
        ratios = [a / b for a, b in zip(old, new)]
        rows.append({
            "parameters": dim,
            "baseline_median_ms": statistics.median(old),
            "candidate_median_ms": statistics.median(new),
            "paired_ratio": statistics.median(ratios),
            "candidate_faster_pairs": sum(r > 1 for r in ratios),
            "baseline_min_ms": min(old),
            "baseline_max_ms": max(old),
            "candidate_min_ms": min(new),
            "candidate_max_ms": max(new),
        })
    with (args.output_directory / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
