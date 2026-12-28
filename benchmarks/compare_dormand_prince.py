"""Compare matched benchmark_model_numerics builds on the Dormand–Prince workload."""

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
    pairs = 11
    dimensions = (2, 16, 64)
    pattern = re.compile(
        r"^Dormand-Prince, dimension (\d+),.*\n"
        r"Elapsed: ([\d.eE+-]+) ms, accepted steps per solve (\d+), "
        r"rejected steps per solve (\d+), RHS calls per solve (\d+), "
        r"max endpoint error ([\d.eE+-]+)", re.MULTILINE
    )
    records = {}
    raw = []
    for pair in range(1, pairs + 1):
        order = ("baseline", "candidate") if pair % 2 else ("candidate", "baseline")
        for variant in order:
            output = subprocess.run(
                [str(executables[variant]), "--dormand-prince"],
                check=True, capture_output=True, text=True,
            ).stdout
            raw.extend((f"PAIR {pair} {variant}\n", output))
            seen = set()
            for match in pattern.finditer(output):
                dimension, duration, accepted, rejected, rhs_calls, error = match.groups()
                n = int(dimension)
                accepted, rejected, rhs_calls = int(accepted), int(rejected), int(rhs_calls)
                if n in seen or rhs_calls != 6 * (accepted + rejected) + 1 or float(duration) <= 0:
                    raise ValueError(f"Invalid work counts or timing in pair {pair}, {variant}, n={n}")
                seen.add(n)
                records[pair, variant, n] = (float(duration), accepted, rejected, rhs_calls, float(error))
            if seen != set(dimensions):
                raise ValueError(f"Unexpected dimensions in pair {pair}, {variant}")

    args.output_directory.mkdir(parents=True, exist_ok=True)
    (args.output_directory / "raw.txt").write_text("".join(raw), encoding="utf-8")
    summary = []
    for n in dimensions:
        old = [records[p, "baseline", n] for p in range(1, pairs + 1)]
        new = [records[p, "candidate", n] for p in range(1, pairs + 1)]
        old_ms, new_ms = [r[0] for r in old], [r[0] for r in new]
        ratios = [a / b for a, b in zip(old_ms, new_ms)]
        summary.append({
            "states": n,
            "baseline_median_ms": statistics.median(old_ms),
            "candidate_median_ms": statistics.median(new_ms),
            "paired_ratio": statistics.median(ratios),
            "candidate_faster_pairs": sum(r > 1 for r in ratios),
            "baseline_range_ms": f"{min(old_ms)}–{max(old_ms)}",
            "candidate_range_ms": f"{min(new_ms)}–{max(new_ms)}",
            "work_counts_match": all(a[1:4] == b[1:4] for a, b in zip(old, new)),
            "baseline_rhs_calls": old[0][3],
            "candidate_rhs_calls": new[0][3],
            "baseline_max_endpoint_error": max(r[4] for r in old),
            "candidate_max_endpoint_error": max(r[4] for r in new),
        })
    with (args.output_directory / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
