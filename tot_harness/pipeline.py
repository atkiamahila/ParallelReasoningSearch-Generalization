# tot_harness/pipeline.py
"""
Producer-consumer round executor.

Replaces PHASE 2 (blocking generate_batch) + PHASE 2.5 (batched PRM scoring)
in run_batched_tot with a pipelined version:

    producers:  one async task per parent request -> vLLM /v1/completions
                (continuous batcher co-schedules them; each returns on its
                 own completion, not the round's)
    queue:      completed AsyncGenResults, tagged with arrival timestamps
    consumer:   drains the queue, micro-batches whatever has arrived, and
                calls scorer.score_batch in a worker thread while producers
                are still generating.

Selection stays round-synchronous: run_round() returns only when every
producer has finished AND the queue has drained, so PHASE 3 and all
downstream bookkeeping are untouched. The overlap lives *inside* the round.

Output is shaped to be a drop-in for the existing loop:
    gen_results      : List[AsyncGenResult]      (aligned with request_map;
                       GenResult-compatible fields: .texts, .time_llm_forward_s,
                       .token_logprobs, .tokens)
    prm_score_cache  : {(req_idx, child_j): score}   (pre-filled)
    gen_toks_cache   : {(req_idx, child_j): int}     (pre-filled)
    round_stats      : dict of pipeline diagnostics, incl. per-request
                       arrival timestamps (anytime replay) and queue-depth
                       samples over time (PRM contention measurement).
"""

import asyncio
import time
from statistics import mean
from typing import Any, Callable, Dict, List, Optional, Tuple

from tot_harness.backend_vllm_async import AsyncVLLMBackend, AsyncGenResult

_SENTINEL = None


def _prepare_prm_items(
    res: AsyncGenResult,
    state,
    parent_node,
    token_counter,
    is_bad_child_completion: Callable[[str], bool],
) -> Tuple[Dict, List]:
    """Token-count children and build PRM inputs for one arrived result.

    Mirrors the logic of the old PHASE 2.5 exactly (same skip rules).
    Returns (gen_toks_for_this_req, prm_items) where prm_items is a list of
    (key, question, solution) tuples.
    """
    context = parent_node.prompt + parent_node.completion
    gen_toks: Dict[Tuple[int, int], int] = {}
    prm_items = []
    for j, child_text in enumerate(list(res.texts)):
        try:
            gt = token_counter.count_generated_tokens_delta(context, child_text)
        except Exception:
            gt = 0
        gen_toks[(res.req_idx, j)] = gt
        if gt == 0 or is_bad_child_completion(child_text):
            continue
        full = context + child_text
        sol = full[state.prompt_len:] if len(full) > state.prompt_len else child_text
        prm_items.append(((res.req_idx, j), state.question, sol))
    return gen_toks, prm_items


async def run_round(
    backend: AsyncVLLMBackend,
    scorer,
    token_counter,
    batch_prompts: List[str],
    request_map: List[Tuple[Any, Any]],       # (state, parent_node)
    sampling: Dict[str, Any],
    round_id: int,
    is_bad_child_completion: Callable[[str], bool],
    prm_microbatch_max: int = 16,
    queue_sample_period_s: float = 0.25,
) -> Tuple[List[AsyncGenResult], Dict, Dict, Dict]:
    """Run one pipelined round. See module docstring for the contract."""
    n_req = len(batch_prompts)
    queue: asyncio.Queue = asyncio.Queue()
    round_t0 = time.monotonic()

    # ---------------- producers ---------------- #
    async def produce(req_idx: int):
        state, parent = request_map[req_idx]
        tag = f"{state.id}:{parent.node_id}:r{round_id}:e{parent.times_expanded}"
        res = await backend.generate_one(req_idx, batch_prompts[req_idx], sampling, tag)
        await queue.put(res)

    producer_tasks = [asyncio.create_task(produce(i)) for i in range(n_req)]

    # ---------------- queue-depth sampler (PRM contention signal) -------- #
    queue_depth_samples: List[Tuple[float, int]] = []
    sampler_stop = asyncio.Event()

    async def sample_queue_depth():
        while not sampler_stop.is_set():
            queue_depth_samples.append((time.monotonic() - round_t0, queue.qsize()))
            try:
                await asyncio.wait_for(sampler_stop.wait(), timeout=queue_sample_period_s)
            except asyncio.TimeoutError:
                pass

    sampler_task = asyncio.create_task(sample_queue_depth())

    # ---------------- consumer ---------------- #
    gen_results: List[Optional[AsyncGenResult]] = [None] * n_req
    gen_toks_cache: Dict[Tuple[int, int], int] = {}
    prm_score_cache: Dict[Tuple[int, int], Optional[float]] = {}
    prm_calls: List[Dict] = []
    prm_busy_s = 0.0
    n_arrived = 0

    async def consume():
        nonlocal prm_busy_s, n_arrived
        pending_keys: List[Tuple[int, int]] = []
        pending_q: List[str] = []
        pending_s: List[str] = []

        async def flush():
            nonlocal prm_busy_s
            if not pending_keys:
                return
            keys = pending_keys[:]
            qs, ss = pending_q[:], pending_s[:]
            pending_keys.clear(); pending_q.clear(); pending_s.clear()
            t0 = time.monotonic()
            try:
                # HF torch scorer runs in a worker thread so producers keep
                # flowing; a vLLM-served scorer slots in here identically.
                scores = await asyncio.to_thread(scorer.score_batch, qs, ss)
            except Exception as e:
                print(f"[pipeline] PRM scoring error: {e}")
                scores = [None] * len(keys)
            dt = time.monotonic() - t0
            prm_busy_s += dt
            prm_calls.append({
                "t_start_rel": t0 - round_t0,
                "wall_s": dt,
                "n_items": len(keys),
            })
            for k, v in zip(keys, scores):
                prm_score_cache[k] = v

        done_producers = 0
        while done_producers < n_req:
            # Block for at least one arrival, then greedily drain what's there
            # up to the micro-batch cap -- adaptive batch size for free.
            res: AsyncGenResult = await queue.get()
            arrivals = [res]
            while len(arrivals) < prm_microbatch_max:
                try:
                    arrivals.append(queue.get_nowait())
                except asyncio.QueueEmpty:
                    break

            for r in arrivals:
                done_producers += 1
                n_arrived += 1
                gen_results[r.req_idx] = r
                if r.error is not None:
                    print(f"[pipeline] request {r.req_idx} failed: {r.error}")
                    continue
                state, parent = request_map[r.req_idx]
                toks, items = _prepare_prm_items(
                    r, state, parent, token_counter, is_bad_child_completion
                )
                gen_toks_cache.update(toks)
                for key, q, s in items:
                    pending_keys.append(key)
                    pending_q.append(q)
                    pending_s.append(s)

            await flush()

    consumer_task = asyncio.create_task(consume())

    await asyncio.gather(*producer_tasks)
    await consumer_task
    sampler_stop.set()
    await sampler_task

    round_t1 = time.monotonic()

    # ---------------- diagnostics ---------------- #
    arrivals_rel = sorted(
        (r.t_arrival - round_t0) for r in gen_results if r is not None
    )
    round_wall = round_t1 - round_t0
    round_stats = {
        "round_wall_s": round_wall,
        "num_requests": n_req,
        # anytime replay: when each parent's children became available
        "arrival_ts_rel_sorted": arrivals_rel,
        "first_arrival_rel_s": arrivals_rel[0] if arrivals_rel else None,
        "last_arrival_rel_s": arrivals_rel[-1] if arrivals_rel else None,
        # how much of the old serial PRM tail we recovered:
        # serial cost would be sum(prm wall); pipelined cost is only what
        # spills past the last generation arrival.
        "prm_busy_s": prm_busy_s,
        "prm_calls": prm_calls,
        "prm_tail_s": max(0.0, round_wall - (arrivals_rel[-1] if arrivals_rel else 0.0)),
        "prm_share_serialized_equiv": (prm_busy_s / round_wall) if round_wall > 0 else None,
        # PRM contention: growing depth => scorer is the bottleneck
        "queue_depth_samples": queue_depth_samples,
        "queue_depth_max": max((d for _, d in queue_depth_samples), default=0),
        "queue_depth_mean": mean([d for _, d in queue_depth_samples]) if queue_depth_samples else 0.0,
        "per_request": [
            {
                "req_idx": r.req_idx,
                "t_send_rel": r.t_send - round_t0,
                "t_arrival_rel": r.t_arrival - round_t0,
                "gen_wall_s": r.time_llm_forward_s,
                "seed": r.seed,
                "n_children": len(r.texts),
                "error": r.error,
            }
            for r in gen_results if r is not None
        ],
    }
    return gen_results, gen_toks_cache, prm_score_cache, round_stats


def run_round_sync(*args, **kwargs):
    """Sync wrapper so the existing (synchronous) controller loop can call
    the pipelined round without itself becoming async."""
    return asyncio.run(_round_with_cleanup(*args, **kwargs))


async def _round_with_cleanup(backend, *args, **kwargs):
    try:
        return await run_round(backend, *args, **kwargs)
    finally:
        # asyncio.run tears down the loop each round; the session must not
        # outlive it. Connection reuse across rounds requires hoisting the
        # loop up into run_batched_tot (see integration notes).
        await backend.close()
