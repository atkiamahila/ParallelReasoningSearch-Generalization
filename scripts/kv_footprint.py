#!/usr/bin/env python3
"""
scripts/kv_footprint.py

Computes the W-vs-B KV asymmetry from batch_metrics logs you ALREADY have.
No reruns, no server required.

THREE DISTINCT QUANTITIES -- DO NOT CONFLATE
--------------------------------------------
Prefix-cache *hit rate* does not discriminate W from B at batch size 1: vLLM V1
caches generated tokens too, so ancestor paths are already cached and hit rate
pins near 1.0 for every config. The discriminating quantities are below. They
measure different things and imply different failure modes.

(1) CONCURRENT LIVE KV -- tokens held for sequences actually in flight during a
    round, refcount > 0, not evictable. This is what drives *scheduler
    preemption* (vllm:num_preemptions_total). Reported here as a bracket, since
    cross-parent prefix sharing is not recoverable from the logs:
      live_hi = SUM over requests of (prompt_tokens * children + output_tokens)
                -- assumes no sharing at all
      live_lo = SUM over requests of (prompt_tokens + output_tokens)
                -- assumes each parent's B children fully share the parent
                   prefix, and distinct parents share nothing
    True value lies between. Peak concurrent = max over rounds.

(2) CACHE RETENTION DEMAND -- distinct tokens the allocator would like to keep
    cached so future expansions hit. These blocks have refcount 0 once their
    sequence finishes: evictable, and evicting them is FREE unless a later
    expansion needs them back. Accumulates as new_output_tokens per round.
    When this exceeds capacity, APC is forced to drop blocks; in tree search
    those blocks are genuinely wanted (the frontier can reselect any node), so
    the cost appears as a HIT-RATE DROP and a RECOMPUTED-TOKEN SPIKE -- never
    as preemption.

(3) ACTUAL RESIDENCY -- vllm:kv_cache_usage_perc. The only ground truth. It is
    an instantaneous gauge and reads 0.0 in batch_metrics because the controller
    samples it after the engine goes idle. Use scripts/kv_sampler.py, then join
    on timestamp_pre <= t <= timestamp_post. (1) and (2) are estimates to be
    VALIDATED against (3), not substitutes for it.

Cumulative token creation is NOT a residency measure: a run can create many times
capacity while never holding a live set larger than capacity. Earlier versions of
this script reported cumulative creation as "peak footprint". That was wrong.

Sharing factor (live_hi / new tokens) still captures the W-vs-B structural claim:
B-heavy shares deeply off one parent prefix; W-heavy holds divergent paths. But it
is a measure of redundancy avoided, not of memory occupied.

Block granularity: at block_size=16 every unshared node tail wastes up to 15
tokens, so true block occupancy runs a few percent above any token count here.

Pass --capacity (num_gpu_blocks * block_size) to express both as a fraction of
capacity -- the only form comparable across machines.

USAGE
  python scripts/kv_footprint.py runlogs/prmbatch/batched_W8B8/batch_metrics_*.jsonl \
      --capacity 25840 --label W8B8

  # compare the iso-compute slice:
  for d in W8B1 W4B2 W2B4 W1B8; do
    python scripts/kv_footprint.py runlogs/prmbatch/batched_$d/batch_metrics_*.jsonl \
        --capacity 25840 --label $d --brief
  done
"""

import argparse
import glob
import json
import sys


def load(paths):
    gen, post = [], []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("event") == "batch_metrics":
                    gen.append(r)
                elif r.get("event") == "batch_postprocess_metrics":
                    post.append(r)
    gen.sort(key=lambda r: r.get("timestamp_pre") or 0)
    return gen, post


def analyse(gen, post, capacity=None):
    rows = []
    cum_unique = 0
    cum_naive = 0
    root_counted = set()

    for r in gen:
        reqs = r.get("requests") or []

        # (1) CONCURRENT LIVE KV during this round, bracketed.
        #     live_hi: no sharing -- every child holds its own full context.
        #     live_lo: each parent's children fully share the parent prefix.
        #     Cross-parent ancestor sharing is not recoverable from these logs,
        #     so the truth sits between. This is the preemption-relevant number.
        live_hi = 0
        live_lo = 0
        for q in reqs:
            pt = q.get("prompt_tokens") or 0
            nc = q.get("children_returned") or 0
            ot = q.get("output_tokens_sum") or 0
            live_hi += pt * nc + ot
            live_lo += pt + ot

        # (2) CACHE RETENTION DEMAND added this round: only newly generated tokens
        #     are new distinct cache entries. Root prompts count once per problem.
        #     Cumulative, this is demand -- NOT peak residency.
        unique = r.get("returned_output_tokens_sum") or 0
        for q in reqs:
            pid = q.get("problem_id")
            if pid not in root_counted and (q.get("depth") == 0):
                unique += q.get("prompt_tokens") or 0
                root_counted.add(pid)

        cum_unique += unique
        cum_naive += live_hi

        # server-side cross-check: prefix_cache_queries counts context tokens
        # looked up, which should track naive prefill demand closely.
        queries = r.get("delta_prefix_cache_queries")
        hits = r.get("delta_prefix_cache_hits")
        recomputed = (queries - hits) if (queries is not None and hits is not None) else None

        # transport overhead: client-measured wall minus server-measured e2e
        bw = r.get("batch_wall_s")
        e2e = r.get("e2e_mean_s_window")
        overhead = (bw - e2e) if (bw is not None and e2e is not None) else None

        rows.append({
            "batch_id": r.get("batch_id"),
            "phase": r.get("batch_phase"),
            "depth_mean": r.get("depth_mean"),
            "n_parents": r.get("num_parent_requests"),
            "n_children": r.get("num_child_generations_returned"),
            "new_tokens": unique,
            "live_lo": live_lo,
            "live_hi": live_hi,
            "live_hi_cap_frac": (live_hi / capacity) if capacity else None,
            "live_lo_cap_frac": (live_lo / capacity) if capacity else None,
            "cum_retention_demand": cum_unique,
            "cum_live_hi": cum_naive,
            "sharing": (live_hi / unique) if unique else None,
            "cum_sharing": (cum_naive / cum_unique) if cum_unique else None,
            "demand_cap_frac": (cum_unique / capacity) if capacity else None,
            "hit_rate": r.get("prefix_hit_rate_window"),
            "queries": queries,
            "recomputed": recomputed,
            "kv_gauge": r.get("kv_cache_usage_perc_post"),
            "preemptions": r.get("delta_preemptions"),
            "batch_wall_s": bw,
            "e2e_s": e2e,
            "overhead_s": overhead,
        })

    # PRM share of round walltime, joined by batch_id
    prm = {p.get("batch_id"): p for p in post}
    for row in rows:
        p = prm.get(row["batch_id"])
        if p and row["batch_wall_s"]:
            t_prm = p.get("batch_prm_time_s") or 0.0
            row["prm_s"] = t_prm
            row["prm_frac"] = t_prm / (row["batch_wall_s"] + (p.get("postprocess_wall_s") or 0.0))
        else:
            row["prm_s"] = None
            row["prm_frac"] = None
    return rows


def report(rows, label, capacity, brief=False):
    if not rows:
        print(f"{label}: no batch_metrics records found")
        return
    last = rows[-1]
    peak_lo = max(rows, key=lambda r: r["live_lo"])
    peak_hi = max(rows, key=lambda r: r["live_hi"])

    if not brief:
        print(f"\n=== {label} ===")
        hdr = (f"{'bid':>4} {'phase':>9} {'d':>4} {'W':>3} {'ch':>4} "
               f"{'new':>7} {'liveLo':>7} {'liveHi':>7} {'live%cap':>9} "
               f"{'share':>6} {'demand':>8} {'dem%':>6} {'hit':>5} {'recomp':>7} {'prm%':>5}")
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            lc = (f"{100*r['live_lo_cap_frac']:.0f}-{100*r['live_hi_cap_frac']:.0f}"
                  if r["live_hi_cap_frac"] is not None else "-")
            print(f"{r['batch_id']:>4} {str(r['phase'])[:9]:>9} "
                  f"{(r['depth_mean'] if r['depth_mean'] is not None else -1):>4.0f} "
                  f"{r['n_parents'] or 0:>3} {r['n_children'] or 0:>4} "
                  f"{r['new_tokens']:>7} {r['live_lo']:>7} {r['live_hi']:>7} "
                  f"{lc:>9} {(r['sharing'] or 0):>6.2f} "
                  f"{r['cum_retention_demand']:>8} "
                  f"{(100*r['demand_cap_frac']) if r['demand_cap_frac'] is not None else 0:>6.1f} "
                  f"{(r['hit_rate'] or 0):>5.3f} "
                  f"{(r['recomputed'] if r['recomputed'] is not None else 0):>7.0f} "
                  f"{(100*r['prm_frac']) if r['prm_frac'] is not None else 0:>5.1f}")

    print(f"\n--- {label} summary ---")
    print(f"  rounds                      {len(rows)}")

    print(f"\n  (1) PEAK CONCURRENT LIVE KV  [drives preemption]")
    print(
        f"      lower-bound peak round  batch {peak_lo['batch_id']} "
        f"(depth {peak_lo['depth_mean']:.0f}, {peak_lo['n_children']} seqs)"
    )
    print(
        f"      upper-bound peak round  batch {peak_hi['batch_id']} "
        f"(depth {peak_hi['depth_mean']:.0f}, {peak_hi['n_children']} seqs)"
    )
    print(
        f"      estimate range          "
        f"{peak_lo['live_lo']:,} - {peak_hi['live_hi']:,} tokens"
    )
    if capacity:
        lo_frac = peak_lo["live_lo"] / capacity
        hi_frac = peak_hi["live_hi"] / capacity

        print(
            f"      as % of capacity         "
            f"{100 * lo_frac:.1f}% - {100 * hi_frac:.1f}%"
        )

        if peak_lo["live_lo"] > capacity:
            print(
                "      *** even the LOWER estimate exceeds capacity -- "
                "preemption is forced. Confirm with delta_preemptions. ***"
            )
        elif peak_hi["live_hi"] > capacity:
            print(
                "      *** upper estimate exceeds capacity -- preemption "
                "POSSIBLE depending on prefix sharing. Confirm with "
                "delta_preemptions and the kv_sampler gauge. ***"
            )

    print(f"\n  (2) CACHE RETENTION DEMAND   [drives APC block eviction]")
    print(f"      cumulative distinct      {last['cum_retention_demand']:,} tokens")
    print(f"      vs no-sharing total      {last['cum_live_hi']:,} tokens "
          f"({last['cum_sharing']:.2f}x redundancy avoided)")
    if capacity:
        f = last["cum_retention_demand"] / capacity
        print(f"      as % of capacity         {100*f:.1f}%")
        if f > 1.0:
            print("      NOTE: demand exceeds capacity, so APC must drop some "
                  "cached blocks. This is FREE unless the controller revisits an "
                  "evicted subtree -- look for a hit-rate drop or recomputed-token "
                  "spike below, NOT for preemption.")

    print(f"\n  (3) ACTUAL RESIDENCY         [ground truth]")
    gauges = [r["kv_gauge"] for r in rows if r["kv_gauge"] is not None]
    if gauges and all(g == 0.0 for g in gauges):
        print("      UNMEASURED -- kv_cache_usage_perc is 0.0 on every round "
              "(sampled while the engine was idle). Run kv_sampler.py and join "
              "on timestamp_pre/post. (1) and (2) above are UNVALIDATED estimates "
              "until you do.")
    elif gauges:
        print(f"      kv_cache_usage_perc      max {max(gauges):.3f}, "
              f"mean {sum(gauges)/len(gauges):.3f} (idle-sampled; prefer kv_sampler)")

    print(f"\n  --- eviction-cost evidence ---")
    hits = [r["hit_rate"] for r in rows if r["hit_rate"] is not None]
    if hits:
        print(f"      prefix hit rate          mean {sum(hits)/len(hits):.4f}, "
              f"min {min(hits):.4f}")
        tail = hits[len(hits)//2:]
        head = hits[:len(hits)//2]
        if head and tail and (sum(tail)/len(tail)) < (sum(head)/len(head)) - 0.02:
            print("      *** hit rate DEGRADES over the run -- consistent with "
                  "retention demand outgrowing capacity. ***")
    recs = [r["recomputed"] for r in rows if r["recomputed"] is not None]
    queries = [
        r["queries"]
        for r in rows
        if r["queries"] is not None
    ]

    if recs and queries and sum(queries) > 0:
        total_recomputed = sum(recs)
        total_queries = sum(queries)

        print(
            f"      tokens actually prefilled "
            f"{total_recomputed:,.0f} of {total_queries:,.0f} queried "
            f"({100 * (1 - total_recomputed / total_queries):.1f}% avoided)"
        )
    pre = [
        r["preemptions"]
        for r in rows
        if r["preemptions"] is not None
    ]
    if pre:
        print(f"      preemptions              {sum(pre):.0f} total")
    else:
        print("      preemptions              not logged "
              "(add vllm:num_preemptions_total to the controller)")

    print(f"\n  --- timing ---")
    prm = [r["prm_frac"] for r in rows if r["prm_frac"] is not None]
    if prm:
        print(f"      PRM share of round wall  {100*sum(prm)/len(prm):.1f}% mean, "
              f"{100*max(prm):.1f}% max")
    ov = [r["overhead_s"] for r in rows if r["overhead_s"] is not None]
    if ov:
        print(f"      client-server transport  {1000*sum(ov)/len(ov):.0f} ms/round mean")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--capacity", type=int, default=None,
                    help="num_gpu_blocks * block_size (e.g. 1615*16 = 25840)")
    ap.add_argument("--label", default="run")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--csv", default=None, help="write per-round rows here")
    args = ap.parse_args()

    paths = []
    for p in args.paths:
        paths.extend(sorted(glob.glob(p)) or [p])

    gen, post = load(paths)
    if not gen:
        sys.exit(f"no batch_metrics records in {paths}")
    rows = analyse(gen, post, args.capacity)
    report(rows, args.label, args.capacity, args.brief)

    if args.csv:
        import csv as _csv
        with open(args.csv, "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
