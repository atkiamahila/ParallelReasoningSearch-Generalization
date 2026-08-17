#!/usr/bin/env python
# scripts/gate1_prm_microbench.py
"""
Gate 1: per-node PRM scoring cost vs. depth, isolated PRM server, no search.

Three arms (server restarted between APC states by the operator):

  full_apcoff  : baseline full recompute. One request per node: cumulative
                 ids of the prefix through depth k, prompt_logprobs=K.
                 Server MUST run with --no-enable-prefix-caching
                 (prompt_logprobs x APC returns None entries).
  incr_apcoff  : incremental request shape (max_tokens=1, trailing tag),
                 cache disabled. Isolates the cost of the prompt_logprobs
                 machinery vs. arm 1; still prefills the full prefix.
  incr_apcon   : same requests against the production server (APC on,
                 vLLM V1 default). Parent blocks are warm because chains
                 are traversed in tree order. Isolates cache reuse.

Predictions (write down before running; check after):
  full_apcoff, incr_apcoff : latency grows ~linearly with prompt tokens
  incr_apcon               : ~flat in depth; cached-token fraction per
                             request ~ parent_len/total_len (block-rounded)

Protocol: sequential single-in-flight requests, --warmup dummy calls
before timing, ONE pass per chain (a repeat pass would find the full
prompt cached and be unrealistically fast), per-request /metrics deltas
for any counter whose name contains 'prefix_cache'.

Scores (p_good) are recorded in every arm. Comparing incr_apcon scores
against Gate 0's APC-off parity closes the one gap Gate 0 left open:
incremental-under-APC-on has not been parity-checked until now.

bench:
  python scripts/gate1_prm_microbench.py bench \
      --arm full_apcoff --chains runlogs/<RUN>/gate0_chains.jsonl \
      --prm_url http://127.0.0.1:18001 --out runlogs/gate1/full_apcoff.csv
report:
  python scripts/gate1_prm_microbench.py report \
      --csv runlogs/gate1/full_apcoff.csv runlogs/gate1/incr_apcoff.csv \
            runlogs/gate1/incr_apcon.csv \
      --tol 0.02
"""
import argparse
import csv
import json
import statistics as st
import sys
import time
from collections import defaultdict

import requests

sys.path.insert(0, ".")

from src.prm.vllm_shepherd_incremental import (  # noqa: E402
    VLLMShepherdIncremental,
    canonical_text,
)

ARMS = ("full_apcoff", "incr_apcoff", "incr_apcon")


# --------------------------------------------------------------------- #
# /metrics scraping: return {name: summed_value} for prefix_cache metrics
# --------------------------------------------------------------------- #
def scrape_prefix_cache(prm_url, session):
    out = {}
    try:
        r = session.get(f"{prm_url}/metrics", timeout=10)
        r.raise_for_status()
    except Exception:
        return out
    for line in r.text.splitlines():
        if line.startswith("#") or "prefix_cache" not in line:
            continue
        try:
            name = line.split("{")[0].split(" ")[0]
            val = float(line.rsplit(" ", 1)[1])
        except (ValueError, IndexError):
            continue
        out[name] = out.get(name, 0.0) + val
    return out


def metric_delta(before, after):
    return {k: after.get(k, 0.0) - before.get(k, 0.0)
            for k in set(before) | set(after)}


def pick(delta, *substrings):
    """Sum of deltas over metrics whose name contains all substrings."""
    tot, found = 0.0, False
    for k, v in delta.items():
        if all(s in k for s in substrings):
            tot += v
            found = True
    return tot if found else None


# --------------------------------------------------------------------- #
def score_full(inc, ids, k_logprobs, prm_url, session, timeout_s):
    """Full-recompute per-node request: prompt_logprobs over prefix,
    p_good read at the trailing tag (last id). Hard-fails on None
    entries (APC interaction) like the Gate 0 reference."""
    import math
    payload = {
        "model": inc.model_id, "prompt": ids, "max_tokens": 1,
        "temperature": 0.0, "prompt_logprobs": k_logprobs,
        "logprobs": k_logprobs,
    }
    r = session.post(f"{prm_url}/v1/completions", json=payload,
                     timeout=timeout_s)
    r.raise_for_status()
    choice = r.json()["choices"][0]
    top = (((choice.get("logprobs") or {}).get("top_logprobs")) or [None])[0]
    if not top:
        raise RuntimeError("no completion logprobs on full arm")
    plp = choice.get("prompt_logprobs")
    if plp is not None:
        for t, tid in enumerate(ids[:-1]):
            if tid == inc.step_tag_id and t + 1 < len(plp) and plp[t + 1] is None:
                raise RuntimeError(
                    "None prompt_logprobs at an interior tag: server has "
                    "prefix caching enabled. full_apcoff REQUIRES "
                    "--no-enable-prefix-caching."
                )
    lg = top.get(inc._good_str)
    lb = top.get(inc._bad_str)
    lg = -20.0 if lg is None else lg
    lb = -20.0 if lb is None else lb
    m = max(lg, lb)
    eg, eb = math.exp(lg - m), math.exp(lb - m)
    return eg / (eg + eb), r.json().get("usage", {})


def bench(args):
    inc = VLLMShepherdIncremental(
        args.model_id, base_url=args.prm_url, step_tag=args.step_tag,
        logprobs_k=args.logprobs_k, ids_mode="retok",
    )
    session = requests.Session()

    chains = []
    for line in open(args.chains):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("question") and r.get("steps"):
            chains.append(r)
        if len(chains) >= args.n:
            break
    print(f"[gate1:{args.arm}] {len(chains)} chains from {args.chains}")

    # warmup (untimed, throwaway prompt so it doesn't pre-warm chain blocks)
    warm_ids = inc.tokenizer(
        canonical_text("Warmup question?", ["## Step 1: warm. "], args.step_tag),
        add_special_tokens=True)["input_ids"]
    for _ in range(args.warmup):
        try:
            inc.score_step(warm_ids)
        except Exception as e:
            sys.exit(f"[gate1] warmup failed -- server up at {args.prm_url}? {e}")

    rows = []
    t0 = time.time()
    for ci, ch in enumerate(chains):
        q, steps = ch["question"], ch["steps"]
        for k in range(1, len(steps) + 1):
            ids = inc.tokenizer(
                canonical_text(q, steps[:k], args.step_tag),
                add_special_tokens=True)["input_ids"]
            m_before = scrape_prefix_cache(args.prm_url, session)
            t = time.time()
            if args.arm == "full_apcoff":
                score, usage = score_full(inc, ids, args.logprobs_k,
                                          args.prm_url, session,
                                          args.timeout_s)
            else:
                score = inc.score_step(ids)
                usage = {}
            wall = time.time() - t
            m_after = scrape_prefix_cache(args.prm_url, session)
            d = metric_delta(m_before, m_after)
            rows.append({
                "arm": args.arm, "chain": ci,
                "problem_id": ch.get("problem_id", ""),
                "depth": k, "prompt_tokens": len(ids),
                "new_step_tokens": (len(ids) - rows[-1]["prompt_tokens"]
                                    if rows and rows[-1]["chain"] == ci
                                    else len(ids)),
                "wall_s": round(wall, 5), "p_good": round(score, 6),
                "cache_query_toks": pick(d, "prefix_cache", "queries"),
                "cache_hit_toks": pick(d, "prefix_cache", "hits"),
            })
        if (ci + 1) % 10 == 0:
            print(f"[gate1:{args.arm}] {ci+1}/{len(chains)} chains "
                  f"({time.time()-t0:.0f}s)")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[gate1:{args.arm}] wrote {len(rows)} rows -> {args.out} "
          f"(topK misses={inc.miss_count}/{inc.request_count})")
    _depth_table(rows)


def _depth_table(rows):
    by_d = defaultdict(list)
    for r in rows:
        by_d[r["depth"]].append(r)
    print(f"\n{'depth':>5} {'n':>4} {'med wall_s':>10} {'p95 wall_s':>10} "
          f"{'med ptoks':>9} {'hit frac':>8}")
    for d in sorted(by_d):
        rs = by_d[d]
        walls = sorted(x["wall_s"] for x in rs)
        p95 = walls[min(len(walls) - 1, int(0.95 * len(walls)))]
        hq = [x for x in rs if x["cache_query_toks"]]
        hf = (sum(x["cache_hit_toks"] or 0 for x in hq)
              / max(1e-9, sum(x["cache_query_toks"] for x in hq))
              if hq else float("nan"))
        print(f"{d:>5} {len(rs):>4} {st.median(walls):>10.4f} {p95:>10.4f} "
              f"{st.median([x['prompt_tokens'] for x in rs]):>9.0f} "
              f"{hf:>8.3f}")


def report(args):
    arms = {}
    for path in args.csv:
        for row in csv.DictReader(open(path)):
            row["depth"] = int(row["depth"])
            row["wall_s"] = float(row["wall_s"])
            row["p_good"] = float(row["p_good"])
            row["prompt_tokens"] = int(float(row["prompt_tokens"]))
            for k in ("cache_query_toks", "cache_hit_toks"):
                v = row.get(k)
                row[k] = float(v) if v not in (None, "", "None") else None
            row["chain"] = int(row["chain"])
            arms.setdefault(row["arm"], []).append(row)
    for arm, rows in arms.items():
        print(f"\n=== {arm} ===")
        _depth_table(rows)

    # cross-arm score parity keyed by (chain, depth)
    def keyed(rows):
        return {(r["chain"], r["depth"]): r["p_good"] for r in rows}
    names = list(arms)
    if len(names) >= 2:
        print("\n=== cross-arm score parity ===")
        base = keyed(arms[names[0]])
        for other in names[1:]:
            o = keyed(arms[other])
            deltas = [abs(base[k] - o[k]) for k in base.keys() & o.keys()]
            if deltas:
                mx = max(deltas)
                flag = "OK" if mx < args.tol else "EXCEEDS TOL"
                print(f"{names[0]} vs {other}: n={len(deltas)} "
                      f"max|dp|={mx:.4f}  [{flag}]")

    if all(a in arms for a in ARMS):
        med = {a: st.median([r["wall_s"] for r in arms[a]]) for a in ARMS}
        print("\n=== decomposition (median per-node wall) ===")
        print(f"full_apcoff={med['full_apcoff']:.4f}s  "
              f"incr_apcoff={med['incr_apcoff']:.4f}s  "
              f"incr_apcon={med['incr_apcon']:.4f}s")
        print(f"prompt_logprobs machinery: "
              f"{med['full_apcoff']-med['incr_apcoff']:+.4f}s")
        print(f"cache reuse:               "
              f"{med['incr_apcoff']-med['incr_apcon']:+.4f}s")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--arm", choices=ARMS, required=True)
    b.add_argument("--chains", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--n", type=int, default=50)
    b.add_argument("--model_id",
                   default="peiyi9979/math-shepherd-mistral-7b-prm")
    b.add_argument("--prm_url", default="http://127.0.0.1:18001")
    b.add_argument("--step_tag", default="ки")
    b.add_argument("--logprobs_k", type=int, default=20)
    b.add_argument("--warmup", type=int, default=3)
    b.add_argument("--timeout_s", type=float, default=300.0)
    r = sub.add_parser("report")
    r.add_argument("--csv", nargs="+", required=True)
    r.add_argument("--tol", type=float, default=0.02)
    args = ap.parse_args()
    bench(args) if args.cmd == "bench" else report(args)


if __name__ == "__main__":
    main()
