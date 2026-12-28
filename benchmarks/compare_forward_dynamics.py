"""Pair matched rigid-body dynamics benchmark binaries and summarize forward solves."""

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
    pattern = re.compile(
        r"^Rigid-body dynamics, dof=(\d+),[^\n]*\n[^\n]*\n[^\n]*\n"
        r"Forward dynamics ([\d.eE+-]+) ms[^\n]*\n"
        r"Arbitrary-force forward error ([\d.eE+-]+), scaled residual ([\d.eE+-]+)",
        re.MULTILINE,
    )
    dimensions = (2, 8, 24, 32, 48, 64, 128)
    pairs = 11
    records = {}
    raw = []
    for pair in range(1, pairs + 1):
        order = ("baseline", "candidate") if pair % 2 else ("candidate", "baseline")
        for variant in order:
            output = subprocess.run(
                [str(executables[variant])], check=True, capture_output=True, text=True
            ).stdout
            raw.extend((f"PAIR {pair} {variant}\n", output))
            seen = set()
            for match in pattern.finditer(output):
                n = int(match[1])
                timing, error, residual = map(float, match.groups()[1:])
                if n in seen or timing <= 0.0:
                    raise ValueError(f"Invalid record in pair {pair}, {variant}, n={n}")
                seen.add(n)
                records[pair, variant, n] = (timing, error, residual)
            if seen != set(dimensions):
                raise ValueError(f"Unexpected dimensions in pair {pair}, {variant}")

    args.output_directory.mkdir(parents=True, exist_ok=True)
    (args.output_directory / "raw.txt").write_text("".join(raw), encoding="utf-8")
    rows = []
    for n in dimensions:
        old = [records[p, "baseline", n] for p in range(1, pairs + 1)]
        new = [records[p, "candidate", n] for p in range(1, pairs + 1)]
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
            "candidate_max_forward_error": max(r[1] for r in new),
            "candidate_max_residual": max(r[2] for r in new),
        })
    with (args.output_directory / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
