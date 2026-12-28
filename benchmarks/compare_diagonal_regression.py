"""Compare matched diagonal-regression benchmark builds in alternating process pairs."""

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
    pattern = re.compile(r"^(GLS|Bayes), observations=(\d+), parameters=12, median_ms=([\d.eE+-]+),")
    workload_keys = {(method, n) for method in ("GLS", "Bayes") for n in (128, 512, 1024)}
    pairs = 7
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
            for line in output.splitlines():
                match = pattern.match(line)
                if match is None:
                    raise ValueError(f"Unexpected benchmark output: {line}")
                method, count, duration = match.groups()
                key = (method, int(count))
                if key in seen or float(duration) <= 0:
                    raise ValueError(f"Duplicate workload or invalid timing: {line}")
                seen.add(key)
                records[pair, variant, key] = float(duration)
            if seen != workload_keys:
                raise ValueError(f"Unexpected workloads in pair {pair}, {variant}")

    args.output_directory.mkdir(parents=True, exist_ok=True)
    (args.output_directory / "raw.txt").write_text("".join(raw), encoding="utf-8")
    rows = []
    for key in sorted(workload_keys):
        old = [records[p, "baseline", key] for p in range(1, pairs + 1)]
        new = [records[p, "candidate", key] for p in range(1, pairs + 1)]
        ratios = [a / b for a, b in zip(old, new)]
        rows.append({
            "method": key[0],
            "observations": key[1],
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
