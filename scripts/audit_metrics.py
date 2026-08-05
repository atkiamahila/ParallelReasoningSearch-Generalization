#!/usr/bin/env python3
"""
scripts/audit_metrics.py

Step-1 blocker check for the hardware-footprint experiments.

Verifies, against a *running* vLLM server, that every metric the controller's
batch_metrics block reads actually exists, and that prefix caching is enabled.
Without this, `prefix_hit_rate_window` and `kv_cache_usage_perc_post` silently
log as None/0 and the whole W-vs-B KV story is unmeasurable.

Usage:
    python scripts/audit_metrics.py --url http://127.0.0.1:18000
    python scripts/audit_metrics.py --url http://127.0.0.1:18000 --warm   # send 2 dummy reqs first
"""

import argparse
import json
import sys
import requests


# Names the controller currently queries (tot_harness/batched_controller.py)
REQUIRED = {
    "prefix_cache_hits":   ["vllm:prefix_cache_hits_total",
                            "vllm:gpu_prefix_cache_hits_total"],
    "prefix_cache_queries":["vllm:prefix_cache_queries_total",
                            "vllm:gpu_prefix_cache_queries_total"],
    "kv_usage":            ["vllm:kv_cache_usage_perc",
                            "vllm:gpu_cache_usage_perc"],
    "ttft":                ["vllm:time_to_first_token_seconds"],
    "prefill_time":        ["vllm:request_prefill_time_seconds"],
    "e2e":                 ["vllm:e2e_request_latency_seconds"],
    "prefill_kv_computed": ["vllm:request_prefill_kv_computed_tokens"],
    "n_running":           ["vllm:num_requests_running"],
    "n_waiting":           ["vllm:num_requests_waiting"],
}

# Nice-to-have, needed for the prefill/decode token decomposition (item #3)
WANTED = {
    "prompt_tokens_total":     ["vllm:prompt_tokens_total"],
    "generation_tokens_total": ["vllm:generation_tokens_total"],
    "iteration_tokens":        ["vllm:iteration_tokens_total"],
    "preemptions":             ["vllm:num_preemptions_total"],
    "decode_time":             ["vllm:request_decode_time_seconds"],
    "queue_time":              ["vllm:request_queue_time_seconds"],
}


def fetch(url):
    r = requests.get(url.rstrip("/") + "/metrics", timeout=10)
    r.raise_for_status()
    return r.text


def present_names(text):
    """Set of bare metric names present (strips labels, _bucket/_count/_sum suffixes)."""
    names = set()
    raw = set()
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        head = line.rsplit(" ", 1)[0]
        name = head.split("{", 1)[0]
        raw.add(name)
        for suf in ("_bucket", "_count", "_sum", "_total"):
            if name.endswith(suf) and suf != "_total":
                name = name[: -len(suf)]
                break
        names.add(name)
    return names, raw


def resolve(group, names, raw):
    out = {}
    for key, candidates in group.items():
        hit = None
        for c in candidates:
            if c in names or c in raw:
                hit = c
                break
        out[key] = hit
    return out


def cache_config(text):
    """vLLM emits vllm:cache_config_info as a labelled gauge carrying the launch config."""
    for line in text.splitlines():
        if line.startswith("vllm:cache_config_info"):
            if "{" not in line:
                return {}
            body = line[line.index("{") + 1 : line.rindex("}")]
            cfg = {}
            for part in body.split('",'):
                if "=" not in part:
                    continue
                k, v = part.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"')
            return cfg
    return None


def warm(url, model=None):
    """Send two identical-prefix requests so prefix-cache counters become non-zero."""
    if model is None:
        m = requests.get(url.rstrip("/") + "/v1/models", timeout=10).json()
        model = m["data"][0]["id"]
    payload = {"model": model,
               "prompt": ["Solve step by step. Problem: what is 2+2? Solution:"] * 2,
               "max_tokens": 16, "temperature": 0.0}
    requests.post(url.rstrip("/") + "/v1/completions", json=payload, timeout=120)
    requests.post(url.rstrip("/") + "/v1/completions", json=payload, timeout=120)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--warm", action="store_true",
                    help="send two shared-prefix requests before reading, so counters move")
    ap.add_argument("--dump", default=None, help="write the raw /metrics text here")
    args = ap.parse_args()

    if args.warm:
        model = warm(args.url)
        print(f"[warm] issued 2 shared-prefix requests to model={model}\n")

    text = fetch(args.url)
    if args.dump:
        open(args.dump, "w").write(text)

    names, raw = present_names(text)
    print(f"server exposes {len(names)} distinct metric names\n")

    cfg = cache_config(text)
    print("--- cache config ---")
    if cfg is None:
        print("  vllm:cache_config_info NOT exposed (older vLLM). "
              "Confirm --enable-prefix-caching from the server launch command instead.")
    else:
        for k in ("enable_prefix_caching", "block_size", "num_gpu_blocks",
                  "gpu_memory_utilization", "num_gpu_blocks_override"):
            if k in cfg:
                print(f"  {k:26s} = {cfg[k]}")
        epc = cfg.get("enable_prefix_caching")
        if epc is not None and str(epc).lower() not in ("true", "1"):
            print("  *** PREFIX CACHING IS OFF — item #2 is unmeasurable until you "
                  "relaunch with --enable-prefix-caching ***")
    print()

    print("--- metrics the controller REQUIRES ---")
    req = resolve(REQUIRED, names, raw)
    missing = [k for k, v in req.items() if v is None]
    for k, v in req.items():
        flag = "OK " if v else "MISSING"
        print(f"  [{flag:7s}] {k:22s} -> {v or '(none of: ' + ', '.join(REQUIRED[k]) + ')'}")
    print()

    print("--- metrics you WANT for prefill/decode decomposition ---")
    wnt = resolve(WANTED, names, raw)
    for k, v in wnt.items():
        flag = "OK " if v else "absent"
        print(f"  [{flag:7s}] {k:24s} -> {v or ''}")
    print()

    # counter liveness: are the prefix-cache counters actually moving?
    print("--- counter liveness ---")
    for key in ("prefix_cache_hits", "prefix_cache_queries"):
        nm = req[key]
        if not nm:
            print(f"  {key}: no such metric")
            continue
        tot = 0.0
        for line in text.splitlines():
            if line.startswith(nm):
                try:
                    tot += float(line.rsplit(" ", 1)[1])
                except Exception:
                    pass
        print(f"  {nm} = {tot}")
        if tot == 0.0:
            print("    (zero — rerun with --warm; if still zero, prefix caching is off "
                  "or this build reports a hit-rate gauge instead of counters)")
    print()

    resolved = {k: v for k, v in {**req, **wnt}.items() if v}
    print("--- paste this into tot_harness/vllm_metrics.py as METRIC_NAMES ---")
    print(json.dumps(resolved, indent=2))

    if missing:
        print(f"\nFAIL: {len(missing)} required metric(s) missing: {missing}")
        sys.exit(1)
    print("\nPASS")


if __name__ == "__main__":
    main()
