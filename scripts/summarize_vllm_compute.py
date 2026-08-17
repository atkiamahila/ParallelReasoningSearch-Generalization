#!/usr/bin/env python3
import argparse, csv, re

LINE_RE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|Inf|-Inf)\s*$')

WANTED = [
    "vllm:request_prompt_tokens_sum",
    "vllm:request_prompt_tokens_count",
    "vllm:request_generation_tokens_sum",
    "vllm:request_generation_tokens_count",
    "vllm:request_prefill_kv_computed_tokens_sum",
    "vllm:request_prefill_kv_computed_tokens_count",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_prefill_time_seconds_count",
    "vllm:request_decode_time_seconds_sum",
    "vllm:request_decode_time_seconds_count",
    "vllm:request_queue_time_seconds_sum",
    "vllm:request_queue_time_seconds_count",
]

def parse(path):
    vals = {k: 0.0 for k in WANTED}
    found = set()
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            m = LINE_RE.match(line.strip())
            if not m:
                continue
            name, raw = m.groups()
            if name in vals:
                try:
                    vals[name] += float(raw)
                    found.add(name)
                except ValueError:
                    pass
    return vals, found

def div(a,b):
    return a/b if b else None

def summarize(label, before, after):
    b,bf = parse(before)
    a,af = parse(after)
    d = {k:a[k]-b[k] for k in WANTED}
    prompt = d["vllm:request_prompt_tokens_sum"]
    gen = d["vllm:request_generation_tokens_sum"]
    kv = d["vllm:request_prefill_kv_computed_tokens_sum"]
    prefill = d["vllm:request_prefill_time_seconds_sum"]
    decode = d["vllm:request_decode_time_seconds_sum"]
    queue = d["vllm:request_queue_time_seconds_sum"]
    n = d["vllm:request_prompt_tokens_count"]
    recompute = div(kv,prompt)
    return {
        "service": label,
        "requests": n,
        "prompt_tokens": prompt,
        "generation_tokens": gen,
        "kv_computed_prefill_tokens": kv,
        "prompt_tokens_per_request": div(prompt,n),
        "kv_computed_tokens_per_request": div(kv,n),
        "generation_tokens_per_request": div(gen,n),
        "kv_recompute_pct": 100*recompute if recompute is not None else None,
        "kv_reuse_pct_proxy": 100*(1-recompute) if recompute is not None else None,
        "prefill_time_total_s": prefill,
        "decode_time_total_s": decode,
        "queue_time_total_s": queue,
        "prefill_time_per_request_ms": 1000*div(prefill,n) if n else None,
        "decode_time_per_request_ms": 1000*div(decode,n) if n else None,
        "queue_time_per_request_ms": 1000*div(queue,n) if n else None,
        "prefill_share_pct": 100*div(prefill,prefill+decode) if (prefill+decode) else None,
        "missing_metrics": ";".join(k for k in WANTED if k not in bf or k not in af),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gen-before",required=True)
    ap.add_argument("--gen-after",required=True)
    ap.add_argument("--prm-before",required=True)
    ap.add_argument("--prm-after",required=True)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    rows=[summarize("generator",args.gen_before,args.gen_after),
          summarize("prm",args.prm_before,args.prm_after)]
    with open(args.out,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)
    print("wrote",args.out)

if __name__=="__main__":
    main()
