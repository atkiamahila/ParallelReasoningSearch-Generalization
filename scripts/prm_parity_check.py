#!/usr/bin/env python
# scripts/prm_parity_check.py
"""
Score the same (question, tagged-solution) pairs through the HF backend and
the vLLM backend and report deltas. Expect close agreement, not bit-exact:
different kernels/dtype paths, and the vLLM path reads top-K prompt logprobs
rather than full logits.

Inputs come from a real trace (preferred -- distributionally honest) or a
tiny built-in fallback.

Usage (controller env, PRM vLLM server already up):
  python scripts/prm_parity_check.py \
      --trace runlogs/<run>/batched_trace_*.jsonl \
      --n 40 \
      --prm_url http://127.0.0.1:18001 \
      --hf_device cuda:0        # give the controller a GPU for this one check

Pass/fail guidance:
  max |delta| < 0.02  -> clean, migrate
  max |delta| < 0.05  -> acceptable; note in RUN.md
  bigger, or misses>0 concentrated on real steps -> stop, investigate
  (tag-position count mismatch would indicate the tokenizer/step-tag-id
   derivation diverging between paths -- report shows counts per item)
"""
import argparse
import glob
import json
import sys

sys.path.insert(0, ".")

from src.prm.format_steps import to_step_tagged  # noqa: E402

FALLBACK = [
    ("Natalia sold clips to 48 friends in April, and then she sold half as many in May. How many clips did she sell altogether?",
     "## Step 1: April sales are 48 clips.\n## Step 2: May sales are 48/2 = 24 clips.\n## Step 3: Total is 48 + 24 = 72.\n<<FINAL>> 72 <</FINAL>>"),
    ("What is 15% of 80?",
     "## Step 1: 10% of 80 is 8.\n## Step 2: 5% of 80 is 4.\n## Step 3: 15% is 8 + 4 = 12.\n<<FINAL>> 12 <</FINAL>>"),
]


def from_trace(pattern: str, n: int):
    files = sorted(glob.glob(pattern))
    if not files:
        return []
    pairs = []
    for line in open(files[-1]):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        q = r.get("question")
        sol = r.get("solution") or r.get("completion") or r.get("child_text")
        if q and sol and len(sol) > 40:
            pairs.append((q, sol))
        if len(pairs) >= n:
            break
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default=None, help="glob for batched_trace_*.jsonl")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--model_id", default="peiyi9979/math-shepherd-mistral-7b-prm")
    ap.add_argument("--prm_url", default="http://127.0.0.1:18001")
    ap.add_argument("--hf_device", default="cuda:0")
    ap.add_argument("--step_tag", default="ки")
    ap.add_argument("--good_token", default="+")
    ap.add_argument("--bad_token", default="-")
    ap.add_argument("--aggregation", default="min")
    args = ap.parse_args()

    pairs = from_trace(args.trace, args.n) if args.trace else []
    if not pairs:
        print("[parity] no trace pairs found -- using built-in fallback set")
        pairs = FALLBACK
    print(f"[parity] scoring {len(pairs)} items on both backends")

    from src.prm.math_shepherd import MathShepherdPRM
    from src.prm.vllm_shepherd import VLLMShepherdPRM

    kw = dict(step_tag=args.step_tag, good_token=args.good_token,
              bad_token=args.bad_token, mini_step=False)
    hf = MathShepherdPRM(args.model_id, device=args.hf_device, prm_dtype="float16", **kw)
    vl = VLLMShepherdPRM(args.model_id, base_url=args.prm_url, **kw)

    qs = [q for q, _ in pairs]
    sols = [to_step_tagged(s, args.step_tag) for _, s in pairs]

    hf_steps = hf.step_scores_batch(qs, sols, batch_size=8)
    vl_steps = vl.step_scores_batch(qs, sols)

    deltas, rows = [], []
    for i, (h, v) in enumerate(zip(hf_steps, vl_steps)):
        ha = hf.aggregate(h, args.aggregation)
        va = vl.aggregate(v, args.aggregation)
        d = abs(ha - va) if (ha == ha and va == va) else float("nan")
        deltas.append(d)
        rows.append((i, len(h), len(v), ha, va, d))

    print(f"\n{'idx':>4} {'hf_steps':>8} {'vl_steps':>8} {'hf_agg':>8} {'vl_agg':>8} {'|delta|':>8}")
    for i, nh, nv, ha, va, d in rows:
        flag = ""
        if nh != nv:
            flag = "  <-- STEP COUNT MISMATCH"
        elif d == d and d > 0.05:
            flag = "  <-- LARGE DELTA"
        print(f"{i:>4} {nh:>8} {nv:>8} {ha:>8.4f} {va:>8.4f} {d:>8.4f}{flag}")

    clean = [d for d in deltas if d == d]
    mism = sum(1 for _, nh, nv, *_ in rows if nh != nv)
    print(f"\nsummary: n={len(clean)} mean|d|={sum(clean)/max(1,len(clean)):.4f} "
          f"max|d|={max(clean) if clean else float('nan'):.4f} "
          f"step-count mismatches={mism} "
          f"topK misses={vl.miss_count}/{vl.request_count} requests")
    if mism == 0 and clean and max(clean) < 0.02:
        print("VERDICT: PASS -- migrate")
    elif mism == 0 and clean and max(clean) < 0.05:
        print("VERDICT: ACCEPTABLE -- note deltas in RUN.md")
    else:
        print("VERDICT: INVESTIGATE before migrating")


if __name__ == "__main__":
    main()
