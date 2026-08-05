#!/usr/bin/env python3
"""
scripts/kv_sampler.py

Background sampler for the gauges that batch_metrics cannot see.

WHY: kv_cache_usage_perc / num_requests_running are *instantaneous* gauges. The
controller reads them at `timestamp_post`, i.e. after generate_batch() returned
and the engine went idle -- which is exactly when they are guaranteed to be 0.
This samples continuously instead, so the peak KV occupancy inside each round is
recoverable offline by joining on timestamp_pre <= t <= timestamp_post.

TWO MODES
---------
--mode metrics   Run this on the CONTROLLER box, alongside the controller.
                 Polls the server's /metrics over the network. Samples land on
                 the controller's clock, so the join against batch_metrics is
                 exact with no skew correction. This is the important one.

--mode gpu       Run this on the SERVER box (needs local nvidia-smi). Samples
                 SM utilisation / memory bandwidth / power. Writes a clock-offset
                 probe against the controller so traces can be aligned offline.
                 On a single node (Polaris) run both; offset will be ~0.

USAGE
-----
  # controller box, alongside the run:
  python scripts/kv_sampler.py --mode metrics \
      --url http://WORKSTATION_IP:18000 --hz 10 \
      --out runlogs/prmbatch/batched_W8B8/kvsample_$(date +%Y%m%d_%H%M%S).csv

  # server box, same run:
  python scripts/kv_sampler.py --mode gpu --hz 10 --gpu-index 0 \
      --out gpusample_$(date +%Y%m%d_%H%M%S).csv

Stop with Ctrl-C; the file is flushed per sample so a kill loses nothing.
"""

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time

import requests


# Gauges worth sampling continuously. Counters are already handled correctly by
# the controller's pre/post delta, so they are not duplicated here -- except
# num_preemptions_total, which you want as a running total to see *when* eviction
# starts relative to tree growth.
GAUGES = [
    "vllm:kv_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:num_preemptions_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
]

_stop = False


def _handle_sigint(signum, frame):
    global _stop
    _stop = True


def parse_prom(text, wanted):
    """Sum all label variants of each wanted metric name."""
    out = {w: 0.0 for w in wanted}
    seen = {w: False for w in wanted}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            head, val = line.rsplit(" ", 1)
            v = float(val)
        except ValueError:
            continue
        name = head.split("{", 1)[0]
        if name in out:
            out[name] += v
            seen[name] = True
    return {k: (out[k] if seen[k] else None) for k in wanted}


def write_manifest(url, out_path):
    """
    Capture the server config that directory names cannot carry: KV capacity,
    block size, model, vLLM version. Without num_gpu_blocks you cannot express
    KV footprint as a fraction of capacity, and workstation vs Polaris runs
    become incomparable.
    """
    man = {"sampler_start_unix": time.time(), "metrics_url": url}
    try:
        text = requests.get(url.rstrip("/") + "/metrics", timeout=10).text
        for line in text.splitlines():
            if line.startswith("vllm:cache_config_info") and "{" in line:
                body = line[line.index("{") + 1: line.rindex("}")]
                cfg = {}
                for part in body.split('",'):
                    if "=" in part:
                        k, v = part.split("=", 1)
                        cfg[k.strip()] = v.strip().strip('"')
                man["cache_config"] = cfg
                try:
                    nb = int(cfg.get("num_gpu_blocks"))
                    bs = int(cfg.get("block_size"))
                    man["kv_capacity_tokens"] = nb * bs
                except (TypeError, ValueError):
                    pass
                break
    except Exception as e:
        man["cache_config_error"] = str(e)

    try:
        m = requests.get(url.rstrip("/") + "/v1/models", timeout=10).json()
        man["model"] = m["data"][0]["id"]
    except Exception:
        pass

    try:
        man["server_version"] = requests.get(
            url.rstrip("/") + "/version", timeout=5).json()
    except Exception:
        pass

    p = os.path.splitext(out_path)[0] + ".manifest.json"
    with open(p, "w") as f:
        json.dump(man, f, indent=2)
    print(f"[manifest] {p}")
    if "kv_capacity_tokens" in man:
        print(f"[manifest] KV capacity = {man['kv_capacity_tokens']:,} tokens")
    return man


def clock_probe(url, n=20):
    """
    Estimate (server_clock - local_clock) using NTP-style round-trip midpoint
    against the server's Date header. Only needed for --mode gpu, where the GPU
    samples are taken on a different box than the controller's timestamps.
    Accurate to roughly half the RTT, which on a LAN is well under 10ms -- fine
    against 100ms sampling.
    """
    from email.utils import parsedate_to_datetime
    offsets = []
    for _ in range(n):
        t0 = time.time()
        try:
            r = requests.get(url.rstrip("/") + "/metrics", timeout=5)
            t1 = time.time()
            d = r.headers.get("Date")
            if not d:
                continue
            srv = parsedate_to_datetime(d).timestamp()
            offsets.append(srv - (t0 + t1) / 2.0)
        except Exception:
            continue
        time.sleep(0.05)
    if not offsets:
        return None
    offsets.sort()
    return offsets[len(offsets) // 2]


def run_metrics(args):
    write_manifest(args.url, args.out)
    url = args.url.rstrip("/") + "/metrics"
    period = 1.0 / args.hz
    cols = ["t_local"] + GAUGES + ["scrape_s"]

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        n = 0
        nxt = time.time()
        while not _stop:
            t = time.time()
            try:
                r = requests.get(url, timeout=2.0)
                vals = parse_prom(r.text, GAUGES)
                dt = time.time() - t
            except Exception:
                vals = {g: None for g in GAUGES}
                dt = time.time() - t
            w.writerow([f"{t:.4f}"] + [vals[g] for g in GAUGES] + [f"{dt:.4f}"])
            f.flush()
            n += 1
            if n % (args.hz * 30) == 0:
                print(f"[metrics] {n} samples, "
                      f"kv={vals.get('vllm:kv_cache_usage_perc')}, "
                      f"preempt={vals.get('vllm:num_preemptions_total')}")
            nxt += period
            sleep = nxt - time.time()
            if sleep > 0:
                time.sleep(sleep)
            else:
                nxt = time.time()  # fell behind; resync rather than spiral
    print(f"[metrics] wrote {n} samples -> {args.out}")


def run_gpu(args):
    """
    nvidia-smi query loop. dcgmi gives SM occupancy and DRAM bandwidth separately
    and is preferable where available, but nvidia-smi is universal and its
    utilization.memory field is a usable bandwidth-pressure proxy.
    """
    if args.url:
        off = clock_probe(args.url)
        p = os.path.splitext(args.out)[0] + ".clockoffset.json"
        with open(p, "w") as f:
            json.dump({"server_minus_local_s": off,
                       "probed_unix": time.time(),
                       "note": "add to t_local of THIS file to align with "
                               "controller batch_metrics timestamps"}, f, indent=2)
        print(f"[clock] offset = {off} s -> {p}")

    q = ("utilization.gpu,utilization.memory,memory.used,memory.total,"
         "power.draw,clocks.sm")
    cmd = ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits",
           "-i", str(args.gpu_index)]
    period = 1.0 / args.hz

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_local", "sm_util_pct", "mem_io_util_pct", "mem_used_mib",
                    "mem_total_mib", "power_w", "sm_clock_mhz"])
        n = 0
        nxt = time.time()
        while not _stop:
            t = time.time()
            try:
                out = subprocess.check_output(cmd, timeout=2.0).decode().strip()
                row = [x.strip() for x in out.split(",")]
            except Exception:
                row = [""] * 6
            w.writerow([f"{t:.4f}"] + row)
            f.flush()
            n += 1
            nxt += period
            sleep = nxt - time.time()
            if sleep > 0:
                time.sleep(sleep)
            else:
                nxt = time.time()
    print(f"[gpu] wrote {n} samples -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["metrics", "gpu"], required=True)
    ap.add_argument("--url", default=None,
                    help="vLLM base URL. Required for --mode metrics; "
                         "optional for --mode gpu (enables the clock probe).")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-index", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "metrics" and not args.url:
        sys.exit("--mode metrics requires --url")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    if args.mode == "metrics":
        run_metrics(args)
    else:
        run_gpu(args)


if __name__ == "__main__":
    main()
