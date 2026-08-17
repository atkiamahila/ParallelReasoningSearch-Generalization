#!/usr/bin/env python
# scripts/make_gate0_chains.py
"""
Reconstruct root->leaf step chains from a one-step-per-node trace and emit
the chains.jsonl consumed by scripts/gate0_incremental_parity.py.

Reads `expand` events (parent_id, node_id, child_completion,
child_extract_answer, depth) and rebuilds the tree per problem. Emits, per
problem, up to --per_problem chains: candidate leaves first (those whose
child_extract_answer is non-empty), then the deepest non-candidate leaf.

The question is taken from the `summary` event's "question" field (add it
there -- one-line edit, see Gate 0 instructions) or, as a fallback, from
--dataset (the same jsonl passed to run_tierA_batched.py --dataset_path),
matched on problem id.

Usage:
  python scripts/make_gate0_chains.py \
      --trace "runlogs/<run>/trace_*.jsonl" \
      --dataset data/<slice>.jsonl \
      --out runlogs/gate0_chains.jsonl \
      --per_problem 2 --min_steps 2
"""
import argparse
import glob
import json
import sys
from collections import defaultdict


def load_events(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"[chains] no trace files match {pattern!r}")
    for f in files:
        for line in open(f):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def dataset_questions(path):
    qmap = {}
    if not path:
        return qmap
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        pid = r.get("id") or r.get("problem_id")
        q = r.get("question") or r.get("problem")
        if pid and q:
            qmap[str(pid)] = q
    return qmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True, help="glob for trace jsonl(s)")
    ap.add_argument("--dataset", default=None,
                    help="dataset jsonl for question fallback")
    ap.add_argument("--out", default="runlogs/gate0_chains.jsonl")
    ap.add_argument("--per_problem", type=int, default=2)
    ap.add_argument("--min_steps", type=int, default=2)
    ap.add_argument("--max_chains", type=int, default=100)
    args = ap.parse_args()

    # per problem: node_id -> (parent_id, completion, depth, is_candidate)
    nodes = defaultdict(dict)
    children = defaultdict(lambda: defaultdict(set))
    questions = {}

    for ev in load_events(args.trace):
        pid = str(ev.get("problem_id"))
        if ev.get("event") == "expand":
            nid = ev["node_id"]
            nodes[pid][nid] = (
                ev.get("parent_id"),
                (ev.get("child_completion") or ""),
                int(ev.get("depth", 0)),
                bool(ev.get("child_extract_answer")),
            )
            children[pid][ev.get("parent_id")].add(nid)
        elif ev.get("event") == "summary" and ev.get("question"):
            questions[pid] = ev["question"]

    qmap = dataset_questions(args.dataset)
    out, skipped_no_q = [], 0

    for pid, nmap in nodes.items():
        q = questions.get(pid) or qmap.get(pid)
        if not q:
            skipped_no_q += 1
            continue

        def path_steps(leaf):
            steps, cur, guard = [], leaf, 0
            while cur in nmap and guard < 10_000:
                parent, comp, _, _ = nmap[cur]
                steps.append(comp.strip())
                cur, guard = parent, guard + 1
            return list(reversed(steps))

        leaves = [nid for nid in nmap if not children[pid].get(nid)]
        cand = sorted((n for n in leaves if nmap[n][3]),
                      key=lambda n: -nmap[n][2])
        noncand = sorted((n for n in leaves if not nmap[n][3]),
                         key=lambda n: -nmap[n][2])

        picked = (cand + noncand)[: args.per_problem]
        for leaf in picked:
            steps = [s for s in path_steps(leaf) if s]
            if len(steps) >= args.min_steps:
                out.append({"problem_id": pid, "leaf": leaf,
                            "question": q, "steps": steps})
        if len(out) >= args.max_chains:
            break

    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")

    depths = [len(r["steps"]) for r in out]
    print(f"[chains] wrote {len(out)} chains -> {args.out}")
    if depths:
        print(f"[chains] steps/chain: min={min(depths)} "
              f"max={max(depths)} mean={sum(depths)/len(depths):.1f}")
    if skipped_no_q:
        print(f"[chains] WARNING: {skipped_no_q} problems skipped -- no "
              "question found; add 'question' to the summary event or pass "
              "--dataset")


if __name__ == "__main__":
    main()
