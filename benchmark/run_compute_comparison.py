#!/usr/bin/env python3
"""Run each compute configuration with a balanced rotation of backend order."""

import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess


DEFAULT_ELEMENTS = (1024, 65536, 1048576)
DEFAULT_PASSES = (1, 4, 16, 64)
DEFAULT_REPETITIONS = 10
DEFAULT_SEED = 0
DEFAULT_WARMUP_SECONDS = 0.5
DEFAULT_MIN_TIME = "1s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path(
        "out/build/unixlike-clang-benchmark/benchmark/vkexec_compute_comparison_benchmark"))
    parser.add_argument("--output", type=Path, default=Path("out/results/compute-comparison"))
    parser.add_argument("--experiment", choices=("execution", "recording"), default="execution")
    parser.add_argument("--elements", type=int, nargs="+", choices=DEFAULT_ELEMENTS, default=DEFAULT_ELEMENTS)
    parser.add_argument("--passes", type=int, nargs="+", choices=DEFAULT_PASSES, default=DEFAULT_PASSES)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--min-time", default=DEFAULT_MIN_TIME)
    parser.add_argument("--warmup", type=float, default=DEFAULT_WARMUP_SECONDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.repetitions <= 0 or args.warmup <= 0:
        parser.error("repetitions and warmup must be positive")
    binary = args.binary.resolve(strict=True)
    # A separate directory per invocation prevents accidental result replacement.
    args.output.mkdir(parents=True, exist_ok=False)
    backends = ["RawVulkanMatched", "RawVulkanOptimized", "VkexecRecordInto"]
    if args.experiment == "execution":
        backends.append("VkexecOwned")
    random.Random(args.seed).shuffle(backends)
    prefix = "Compute" if args.experiment == "execution" else "ComputeRecording"
    manifest = {
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "seed": args.seed,
        "experiment": args.experiment,
        "environment": {key: value for key, value in os.environ.items()
                        if key.startswith(("VK_", "NIX_CFLAGS", "NIX_ENFORCE"))},
        "runs": [],
    }
    manifest_path = args.output / "manifest.json"
    for elements in args.elements:
        for passes in args.passes:
            # Each backend occupies every order position once for each workload.
            # Repetitions within one invocation are retained in its JSON output.
            for round_index in range(len(backends)):
                order = backends[round_index:] + backends[:round_index]
                for position, backend in enumerate(order):
                    name = f"{prefix}/{backend}/{elements}/{passes}"
                    output = args.output / f"{elements}-{passes}-{round_index}-{position}-{backend}.json"
                    command = [str(binary), f"--benchmark_filter=^{re.escape(name)}(/|$)",
                               f"--benchmark_min_time={args.min_time}",
                               f"--benchmark_min_warmup_time={args.warmup}",
                               f"--benchmark_repetitions={args.repetitions}",
                               "--benchmark_display_aggregates_only=true",
                               "--benchmark_report_aggregates_only=false",
                               f"--benchmark_out={output.resolve()}", "--benchmark_out_format=json"]
                    run = {"name": name, "round": round_index, "position": position,
                           "command": command, "status": "running"}
                    manifest["runs"].append(run)
                    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                    print(f"Running {name}, round {round_index}, position {position}", flush=True)
                    completed = subprocess.run(command, check=False)
                    run["returncode"] = completed.returncode
                    run["status"] = "failed"
                    if completed.returncode == 0 and output.exists():
                        rows = json.loads(output.read_text()).get("benchmarks", [])
                        if rows and not any(row.get("error_occurred", False) for row in rows):
                            run["status"] = "complete"
                    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                    if run["status"] != "complete":
                        raise SystemExit(f"Benchmark failed or returned no data: {name}; see {output}")


if __name__ == "__main__":
    main()
