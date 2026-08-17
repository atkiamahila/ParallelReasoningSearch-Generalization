#!/usr/bin/env python
# scripts/gate0_incremental_parity.py
"""
Gate 0 for incremental PRM scoring: token-seam checks (0a) and
full-recompute vs. incremental score parity (0b), per node, on real or
synthetic step chains. (0c, end-to-end accuracy parity, is a run config
of the harness, not this script.)

This is DIFFERENT from prm_parity_check.py:
  prm_parity_check.py  -> HF backend  vs  vLLM backend   (same full text)
  this script          -> full recompute vs incremental  (same vLLM server)

What is asserted, per chain of steps [s1..sK]:

  SEAM-A (prefix stability of canonical retokenization):
      enc(canon(s1..sk))[:len(enc(canon(s1..s_{k-1})))]
          == enc(canon(s1..s_{k-1}))            for all k
      If this fails, retokenize-full ids do NOT extend the parent's ids
      and APC hits are not guaranteed even in "retok" mode.

  SEAM-B (concat == canonical):
      root_ids + piece(s1) + ... + piece(sk) == enc(canon(s1..sk))
      If this fails, "concat" mode diverges from the canonical text; the
      failure RATE and LOCATION decide whether concat mode is usable.

  PARITY (the exactness claim, on whichever ids production will use):
      full path:  ONE request with cumulative ids, prompt_logprobs=K,
                  read p_good at every tag position           -> [f1..fK]
      incr path:  K requests, each cumulative ids through step k,
                  max_tokens=1, read first-completion-token   -> [i1..iK]
      assert |f_k - i_k| < tol at every k, and
             |min(f_1..k) - running_min(i)| < tol at every k.

Pass/fail guidance (mirrors prm_parity_check.py conventions):
  max |delta| < 0.02 and 0 seam failures    -> PASS, use concat mode
  max |delta| < 0.02, SEAM-B failures only  -> PASS, use retok mode,
                                               report concat failure rate
  SEAM-A failures or bigger deltas          -> STOP, investigate

Reference-path caveat: prompt_logprobs interacts badly with prefix
caching in some vLLM versions (None entries at cached positions). This
script HARD-FAILS on None prompt_logprobs entries at tag positions
instead of skipping them. If you see that failure, restart the PRM
server with --no-enable-prefix-caching for the reference run only.

Usage (PRM vLLM server already up):
  python scripts/gate0_incremental_parity.py \
      --chains runlogs/gate0_chains.jsonl \
      --prm_url http://127.0.0.1:18001 \
      --model_id peiyi9979/math-shepherd-mistral-7b-prm \
      --tol 0.02

chains.jsonl schema, one problem per line:
  {"question": "...", "steps": ["## Step 1: ...", "## Step 2: ...", ...]}
Produce it from a one-step-per-node trace, or run with --demo to use a
built-in synthetic set for plumbing checks.
"""
import argparse
import json
import math
import sys

import requests

sys.path.insert(0, ".")

from src.prm.vllm_shepherd_incremental import (  # noqa: E402
    VLLMShepherdIncremental,
    canonical_text,
)

DEMO = [
    {
        "question": ("Natalia sold clips to 48 of her friends in April, and "
                     "then she sold half as many clips in May. How many "
                     "clips did Natalia sell altogether in April and May?"),
        "steps": [
            "## Step 1: In April, Natalia sold 48 clips.",
            "## Step 2: In May she sold half as many, 48/2 = 24 clips.",
            "## Step 3: Altogether she sold 48 + 24 = 72 clips.\n<<FINAL>> 72 <</FINAL>>",
        ],
    },
    {
        "question": "What is 15% of 80?",
        "steps": [
            "## Step 1: 10% of 80 is 8.",
            "## Step 2: 5% of 80 is 4, so 15% is 8 + 4 = 12.\n<<FINAL>> 12 <</FINAL>>",
        ],
    },
]


# ---------------------------------------------------------------------- #
# full-recompute reference over token ids (prompt_logprobs path)
# ---------------------------------------------------------------------- #
def full_reference_scores(inc, ids, k_logprobs, prm_url, timeout_s=300.0):
    """One request, cumulative ids for the WHOLE chain, prompt_logprobs=K.
    Returns per-tag p_good list. Hard-fails on None entries at tag
    positions (see module docstring)."""
    payload = {
        "model": inc.model_id,
        "prompt": ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": k_logprobs,
        "allowed_token_ids": [inc._good_id, inc._bad_id],
        "logprobs": 2,
        "return_tokens_as_token_ids": True,
    }
    r = requests.post(f"{prm_url}/v1/completions", json=payload,
                      timeout=timeout_s)
    r.raise_for_status()
    choice = r.json()["choices"][0]
    plp = choice.get("prompt_logprobs")
    if plp is None:
        raise RuntimeError("server did not return prompt_logprobs")

    def lookup(entry, token_id):
        v = entry.get(token_id, entry.get(str(token_id)))
        if v is None:
            return None
        return float(v["logprob"]) if isinstance(v, dict) else float(v)

    scores = []
    n = min(len(ids), len(plp))
    for t in range(n):
        if ids[t] != inc.step_tag_id:
            continue
        if t + 1 < len(plp):
            entry = plp[t + 1]
            if entry is None:
                raise RuntimeError(
                    f"None prompt_logprobs at tag position {t}: likely a "
                    "prefix-caching interaction. Restart the PRM server "
                    "with --no-enable-prefix-caching for this reference run."
                )
            lg, lb = lookup(entry, inc._good_id), lookup(entry, inc._bad_id)
        else:
            top = (((choice.get("logprobs") or {}).get("top_logprobs"))
                   or [None])[0]
            if not top:
                raise RuntimeError("trailing tag but no completion logprobs")
            lg = top.get(f"token_id:{inc._good_id}")
            lb = top.get(f"token_id:{inc._bad_id}")
        if lg is None or lb is None:
            raise RuntimeError(
                    f"Reference path missing exact PRM IDs "
                    f"{inc._good_id}/{inc._bad_id} at tag position {t}: "
                    f"good={lg}, bad={lb}. "
                    f"Increase --logprobs_k or inspect server output."
                )
        m = max(lg, lb)
        eg, eb = math.exp(lg - m), math.exp(lb - m)
        scores.append(eg / (eg + eb))
    return scores


# ---------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", default=None,
                    help="jsonl of {question, steps}; omit with --demo")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--model_id",
                    default="peiyi9979/math-shepherd-mistral-7b-prm")
    ap.add_argument("--prm_url", default="http://127.0.0.1:18001")
    ap.add_argument("--step_tag", default="ки")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--logprobs_k", type=int, default=20)
    args = ap.parse_args()

    if args.demo or not args.chains:
        chains = DEMO
        print("[gate0] using built-in demo chains (plumbing check only; "
              "rerun on a real one-step-per-node trace before signing off)")
    else:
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
        print(f"[gate0] loaded {len(chains)} chains from {args.chains}")

    inc = VLLMShepherdIncremental(
        args.model_id, base_url=args.prm_url, step_tag=args.step_tag,
        logprobs_k=args.logprobs_k, ids_mode="retok",
    )

    seam_a_fail = seam_b_fail = 0
    node_deltas, agg_deltas = [], []
    per_chain_rows = []

    for ci, ch in enumerate(chains):
        q, steps = ch["question"], ch["steps"]

        # --- build canonical (retok) ids at every prefix, check SEAM-A
        retok = []
        for k in range(1, len(steps) + 1):
            retok.append(inc.tokenizer(
                canonical_text(q, steps[:k], args.step_tag),
                add_special_tokens=True)["input_ids"])
        chain_seam_a = 0
        for k in range(1, len(retok)):
            if retok[k][:len(retok[k - 1])] != retok[k - 1]:
                chain_seam_a += 1
        seam_a_fail += chain_seam_a

        # --- pure-concat ids, check SEAM-B against canonical
        concat = [inc.encode_question(q)]
        for k, s in enumerate(steps):
            concat.append(concat[-1] + inc.piece_ids(s, is_first_step=(k == 0)))
        chain_seam_b = sum(
            1 for k in range(1, len(concat)) if concat[k] != retok[k - 1]
        )
        seam_b_fail += chain_seam_b

        # --- PARITY on canonical ids
        full = full_reference_scores(inc, retok[-1], args.logprobs_k,
                                     args.prm_url)
        incr = [inc.score_step(retok[k]) for k in range(len(steps))]

        if len(full) != len(incr):
            print(f"chain {ci}: TAG COUNT MISMATCH full={len(full)} "
                  f"incr={len(incr)} -- check canonical layout")
            per_chain_rows.append((ci, len(steps), chain_seam_a,
                                   chain_seam_b, float("nan"), float("nan")))
            continue

        run_min = float("inf")
        worst_node = worst_agg = 0.0
        for k, (f, i) in enumerate(zip(full, incr)):
            run_min = min(run_min, i)
            worst_node = max(worst_node, abs(f - i))
            worst_agg = max(worst_agg, abs(min(full[:k + 1]) - run_min))
        node_deltas.append(worst_node)
        agg_deltas.append(worst_agg)
        per_chain_rows.append((ci, len(steps), chain_seam_a, chain_seam_b,
                               worst_node, worst_agg))

    print(f"\n{'chain':>5} {'steps':>5} {'seamA':>5} {'seamB':>5} "
          f"{'max|node d|':>12} {'max|agg d|':>11}")
    for row in per_chain_rows:
        print(f"{row[0]:>5} {row[1]:>5} {row[2]:>5} {row[3]:>5} "
              f"{row[4]:>12.4f} {row[5]:>11.4f}")

    mx_node = max(node_deltas) if node_deltas else float("nan")
    mx_agg = max(agg_deltas) if agg_deltas else float("nan")
    print(f"\nsummary: chains={len(chains)} seamA_fail={seam_a_fail} "
          f"seamB_fail={seam_b_fail} max|node d|={mx_node:.4f} "
          f"max|agg d|={mx_agg:.4f} "
          f"topK misses={inc.miss_count}/{inc.request_count}")

    ok_parity = node_deltas and mx_node < args.tol and mx_agg < args.tol
    if ok_parity and seam_a_fail == 0 and seam_b_fail == 0:
        print("VERDICT: PASS -- ship incremental scoring in CONCAT mode")
    elif ok_parity and seam_a_fail == 0:
        print("VERDICT: PASS -- ship in RETOK mode; report concat seam "
              "failure rate in RUN.md before attempting concat")
    else:
        print("VERDICT: INVESTIGATE -- seam-A failures or parity deltas "
              "exceed tolerance; do not migrate")


if __name__ == "__main__":
    main()
