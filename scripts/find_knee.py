#!/usr/bin/env python
# scripts/find_knee.py
"""
Find the throughput knee of a vLLM endpoint on this node.

Sweeps offered concurrency (closed-loop: C worker threads, each fires the
next request immediately after its previous one returns) and measures, per
level: achieved request throughput, generated-token throughput, and request
latency (mean/p50/p95). The knee is where throughput stops scaling with
concurrency and latency starts absorbing the increase instead -- that is the
saturation point of continuous batching for this (model, request-shape) pair.

Two request shapes:
  --shape gen : generator-like (prompt ~prompt_tokens, max_tokens=100)
  --shape prm : scoring-like  (prompt ~prompt_tokens, max_tokens=1,
                               prompt_logprobs=20) -- prefill-dominated

Why per-shape: decode-bound and prefill-bound requests saturate at very
different concurrencies, so the generator knee and the PRM knee are separate
numbers, and both are needed to size W x B x batch_problems and to interpret
pipeline queue-depth traces.

Usage:
  python scripts/find_knee.py --url http://127.0.0.1:18000 \
      --model meta-llama/Llama-3.2-3B-Instruct --shape gen \
      --out runlogs/<run>/knee_gen.csv
  python scripts/find_knee.py --url http://127.0.0.1:18001 \
      --model peiyi9979/math-shepherd-mistral-7b-prm --shape prm \
      --out runlogs/<run>/knee_prm.csv
"""
import argparse
import csv
import statistics
import threading
import time

import requests

WORDS = ("the sum of squares over the interval yields a partial result that "
         "we carry forward into the next reasoning step where ").split()


def make_prompt(n_tokens_approx: int) -> str:
    # ~1 token per short word is close enough for load shaping
    reps = (n_tokens_approx // len(WORDS)) + 1
    return "Problem: compute. Solution: " + " ".join(WORDS * reps)[: n_tokens_approx * 5]


def run_level(url, model, shape, concurrency, duration_s, prompt):
    stop_at = time.monotonic() + duration_s
    lat, toks = [], []
    errors = [0]
    lock = threading.Lock()

    def payload():
        p = {"model": model, "prompt": prompt, "temperature": 1.0}
        if shape == "gen":
            p["max_tokens"] = 100
        else:
            p["max_tokens"] = 1
            p["prompt_logprobs"] = 20
        return p

    def worker():
        s = requests.Session()
        while time.monotonic() < stop_at:
            t0 = time.monotonic()
            try:
                r = s.post(f"{url}/v1/completions", json=payload(), timeout=300)
                r.raise_for_status()
                usage = r.json().get("usage") or {}
                dt = time.monotonic() - t0
                with lock:
                    lat.append(dt)
                    toks.append(usage.get("completion_tokens") or 0)
            except Exception:
                with lock:
                    errors[0] += 1

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    t_start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t_start

    n = len(lat)
    if n == 0:
        return None
    lat_sorted = sorted(lat)
    return {
        "concurrency": concurrency,
        "requests": n,
        "errors": errors[0],
        "req_per_s": n / wall,
        "gen_tok_per_s": sum(toks) / wall,
        "lat_mean_s": statistics.mean(lat),
        "lat_p50_s": lat_sorted[n // 2],
        "lat_p95_s": lat_sorted[min(n - 1, int(0.95 * n))],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shape", choices=["gen", "prm"], default="gen")
    ap.add_argument("--prompt_tokens", type=int, default=400,
                    help="approx prompt length; match your workload "
                         "(parent context for gen, question+solution for prm)")
    ap.add_argument("--levels", default="1,8,16,32,64,128,256,512")
    ap.add_argument("--duration_s", type=float, default=30.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    prompt = make_prompt(args.prompt_tokens)
    levels = [int(x) for x in args.levels.split(",")]

    rows = []
    prev_tput = None
    knee = None
    print(f"{'C':>5} {'req/s':>8} {'tok/s':>10} {'lat_mean':>9} {'lat_p95':>9} {'err':>4}")
    for c in levels:
        r = run_level(args.url, args.model, args.shape, c, args.duration_s, prompt)
        if r is None:
            print(f"{c:>5}  all requests failed -- stopping sweep")
            break
        rows.append(r)
        tput = r["gen_tok_per_s"] if args.shape == "gen" else r["req_per_s"]
        marker = ""
        if prev_tput is not None and tput < prev_tput * 1.10 and knee is None:
            knee = rows[-2]["concurrency"]
            marker = "   <-- knee (throughput gain < 10%)"
        prev_tput = tput
        print(f"{r['concurrency']:>5} {r['req_per_s']:>8.2f} {r['gen_tok_per_s']:>10.1f} "
              f"{r['lat_mean_s']:>9.2f} {r['lat_p95_s']:>9.2f} {r['errors']:>4}{marker}")

    if knee is not None:
        print(f"\nknee estimate: concurrency ~{knee} for shape={args.shape} "
              f"(last level with >=10% marginal throughput)")
    else:
        print("\nno knee within tested levels -- extend --levels upward")

    if args.out and rows:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
