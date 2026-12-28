"""Compare matched inverse kinematics benchmark binaries."""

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
    parser.add_argument("--rejected", action="store_true", help="measure rejected trials")
    args = parser.parse_args()
    executables = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    pattern = re.compile(
        r"IK, dof=(\d+), median_ms=([\d.eE+-]+), iterations=(\d+), "
        r"position_error=([\d.eE+-]+), orientation_error=([\d.eE+-]+)"
    )
    dimensions = (6, 12, 24, 48)
    pairs = 11
    records = {key: {} for key in executables}
    raw = []
    for pair in range(1, pairs + 1):
        order = ("baseline", "candidate") if pair % 2 else ("candidate", "baseline")
        for variant in order:
            output = subprocess.run(
                [str(executables[variant]), "--ik-rejected" if args.rejected else "--ik"],
                check=True, capture_output=True, text=True
            ).stdout
            raw.extend((f"PAIR {pair} {variant}\n", output))
            samples = {}
            for line in output.splitlines():
                match = pattern.fullmatch(line)
                if match is None:
                    raise ValueError(f"Unexpected benchmark output: {line}")
                n, duration, iterations, position, orientation = match.groups()
                n, duration = int(n), float(duration)
                if n in samples or not duration > 0.0:
                    raise ValueError(f"Invalid workload or timing: {line}")
                samples[n] = (duration, int(iterations), float(position), float(orientation))
            if set(samples) != set(dimensions):
                raise ValueError(f"Unexpected dimensions in pair {pair}, {variant}")
            records[variant][pair] = samples

    args.output_directory.mkdir(parents=True, exist_ok=True)
    (args.output_directory / "raw.txt").write_text("".join(raw), encoding="utf-8")
    rows = []
    for n in dimensions:
        old = [records["baseline"][p][n] for p in range(1, pairs + 1)]
        new = [records["candidate"][p][n] for p in range(1, pairs + 1)]
        old_ms, new_ms = [r[0] for r in old], [r[0] for r in new]
        ratios = [a / b for a, b in zip(old_ms, new_ms)]
        rows.append({
            "dof": n,
            "baseline_median_ms": statistics.median(old_ms),
            "candidate_median_ms": statistics.median(new_ms),
            "paired_ratio": statistics.median(ratios),
            "candidate_faster_pairs": sum(r > 1 for r in ratios),
            "baseline_min_ms": min(old_ms),
            "baseline_max_ms": max(old_ms),
            "candidate_min_ms": min(new_ms),
            "candidate_max_ms": max(new_ms),
            "baseline_iterations": max(r[1] for r in old),
            "candidate_iterations": max(r[1] for r in new),
            "max_position_error": max(r[2] for r in old + new),
            "max_orientation_error": max(r[3] for r in old + new),
        })
    with (args.output_directory / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
