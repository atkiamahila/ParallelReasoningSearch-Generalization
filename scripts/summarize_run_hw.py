#!/usr/bin/env python3

import csv
import json
import sys


if len(sys.argv) != 4:
    raise SystemExit(
        "Usage: summarize_run_hw.py "
        "BATCH_METRICS.jsonl KVSAMPLE.csv GPUSAMPLE.csv"
    )

metrics_path, kv_path, gpu_path = sys.argv[1:4]


def to_float(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    rows.sort(
        key=lambda row: (
            to_float(row.get("t_local"))
            if to_float(row.get("t_local")) is not None
            else float("inf")
        )
    )
    return rows


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None

    index = round((len(values) - 1) * fraction)
    return values[index]


def describe(label, values, scale=1.0, suffix=""):
    values = [v for v in values if v is not None]

    if not values:
        print(f"  {label:<28} no samples")
        return

    values = [scale * v for v in values]

    print(
        f"  {label:<28} "
        f"mean={sum(values) / len(values):8.2f}{suffix}  "
        f"p95={percentile(values, 0.95):8.2f}{suffix}  "
        f"max={max(values):8.2f}{suffix}  "
        f"n={len(values)}"
    )


intervals = []

with open(metrics_path) as f:
    for line in f:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue

        if row.get("event") != "batch_metrics":
            continue

        start = to_float(row.get("timestamp_pre"))
        end = to_float(row.get("timestamp_post"))

        if start is not None and end is not None:
            intervals.append((start, end))

intervals.sort()

if not intervals:
    raise SystemExit("No batch_metrics intervals found")

run_start = min(start for start, _ in intervals)
run_end = max(end for _, end in intervals)


def rows_in_run(rows):
    selected = []

    for row in rows:
        t = to_float(row.get("t_local"))

        if t is not None and run_start <= t <= run_end:
            selected.append(row)

    return selected


def rows_during_generation(rows):
    selected = []
    interval_index = 0

    for row in rows:
        t = to_float(row.get("t_local"))

        if t is None:
            continue

        while (
            interval_index < len(intervals)
            and t > intervals[interval_index][1]
        ):
            interval_index += 1

        if interval_index >= len(intervals):
            break

        start, end = intervals[interval_index]

        if start <= t <= end:
            selected.append(row)

    return selected


kv_all = read_csv(kv_path)
gpu_all = read_csv(gpu_path)

kv_run = rows_in_run(kv_all)
gpu_run = rows_in_run(gpu_all)

kv_active = rows_during_generation(kv_run)
gpu_active = rows_during_generation(gpu_run)

print(f"Controller run: {run_start:.4f} -> {run_end:.4f}")

if kv_all:
    print(
        "KV file range: "
        f"{to_float(kv_all[0].get('t_local'))} -> "
        f"{to_float(kv_all[-1].get('t_local'))}"
    )

if gpu_all:
    print(
        "GPU file range: "
        f"{to_float(gpu_all[0].get('t_local'))} -> "
        f"{to_float(gpu_all[-1].get('t_local'))}"
    )

print("\nSamples inside controller run:")
print(f"  KV:  {len(kv_run)} total, {len(kv_active)} during generation")
print(f"  GPU: {len(gpu_run)} total, {len(gpu_active)} during generation")

kv_usage = [
    to_float(row.get("vllm:kv_cache_usage_perc"))
    for row in kv_active
]
kv_usage = [value for value in kv_usage if value is not None]

kv_scale = 100.0 if kv_usage and max(kv_usage) <= 1.5 else 1.0

print("\nActual vLLM metrics during generation:")

describe(
    "KV cache usage",
    kv_usage,
    scale=kv_scale,
    suffix="%",
)

describe(
    "requests running",
    [
        to_float(row.get("vllm:num_requests_running"))
        for row in kv_active
    ],
)

describe(
    "requests waiting",
    [
        to_float(row.get("vllm:num_requests_waiting"))
        for row in kv_active
    ],
)

print("\nGPU metrics during generation:")

describe(
    "SM utilization",
    [
        to_float(row.get("sm_util_pct"))
        for row in gpu_active
    ],
    suffix="%",
)

describe(
    "memory I/O utilization",
    [
        to_float(row.get("mem_io_util_pct"))
        for row in gpu_active
    ],
    suffix="%",
)

describe(
    "power",
    [
        to_float(row.get("power_w"))
        for row in gpu_active
    ],
    suffix=" W",
)

describe(
    "SM clock",
    [
        to_float(row.get("sm_clock_mhz"))
        for row in gpu_active
    ],
    suffix=" MHz",
)
