#!/usr/bin/env python3
"""Isolated offline PRM benchmark. Does not import or modify the controller."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from contextlib import nullcontext
import statistics
import time
from pathlib import Path


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + '\n')


def prepare(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from src.prm.format_steps import to_step_tagged
    tok = AutoTokenizer.from_pretrained(a.generator)
    questions = [json.loads(x)['question'] for x in Path(a.dataset).read_text().splitlines() if x.strip()][:a.questions]
    llm = LLM(model=a.generator, dtype='bfloat16', max_model_len=4096,
              gpu_memory_utilization=0.85, enable_prefix_caching=False, seed=42)
    prompts = [tok.apply_chat_template([
        {'role': 'user', 'content': q + '\nSolve step by step. Write each reasoning step on a new line.'}
    ], tokenize=False, add_generation_prompt=True) for q in questions]
    # Fixed-length stress-test corpus: suppress EOS deliberately, not an accuracy run.
    outputs = llm.generate(prompts, SamplingParams(n=4, temperature=1.0, top_p=0.9,
                           max_tokens=400, ignore_eos=True, seed=42), use_tqdm=False)
    rows = []
    for qi, out in enumerate(outputs):
        for ci, child in enumerate(out.outputs):
            ids = list(child.token_ids)
            if len(ids) != 400:
                raise RuntimeError('Corpus generation did not produce 400 tokens')
            for depth in (1, 2, 4):
                chunks = [tok.decode(ids[j:j+100], skip_special_tokens=True) for j in range(0, depth*100, 100)]
                # Explicit chunk boundaries plus existing line-tagging helper.
                solution = '\n'.join(to_step_tagged(s, a.tag) for s in chunks)
                rows.append(dict(id=f'{qi}:{ci}:{depth}', depth=depth,
                                 question=questions[qi], solution=solution,
                                 child_generated_tokens=100, cumulative_generated_tokens=depth*100))
    dump(a.corpus, rows)
    dump(str(a.corpus)+'.meta.json', dict(generator=a.generator, seed=42,
         note='Fixed 100-token chunks from 400-token continuations; EOS suppressed. Controlled scoring corpus, not real search traces.',
         questions=len(questions), siblings_per_question=4))


def make_full_head_class(full_head=True, instrument=False):
    """Copy of repository batched scorer with only the output projection changed."""
    import torch
    from src.prm.math_shepherd import MathShepherdPRM

    class FullHeadPRM(MathShepherdPRM):
        @torch.no_grad()
        def step_scores_batch(self, questions, solutions, batch_size: int = 8):
            """Batched step_scores. Returns a list of 1-D tensors in input order."""
            n = len(questions)
            if n == 0:
                return []
    
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            # RIGHT padding is required for exactness: with causal attention,
            # trailing pads cannot affect logits at real positions.
            self.tokenizer.padding_side = "right"
    
            if self.mini_step:
                texts = [f"{q} {s}{self.step_tag}" for q, s in zip(questions, solutions)]
            else:
                texts = [f"{q} {s}" for q, s in zip(questions, solutions)]
    
            # length-sort so each micro-batch wastes little on padding
            order = sorted(range(n), key=lambda i: len(texts[i]))
            out = [None] * n
    
            for start in range(0, n, batch_size):
                idxs = order[start:start + batch_size]
                print(f"[PRM_FORWARD] batch_size_actual={len(idxs)}")
                enc = self.tokenizer(
                    [texts[i] for i in idxs],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=True,
                )
                input_ids = enc["input_ids"].to(self.device)
                attn = enc["attention_mask"].to(self.device)
    
                events = [torch.cuda.Event(enable_timing=True) for _ in range(3)] if instrument else None
                if events: events[0].record()
                hidden = self.model.model(
                        input_ids=input_ids, attention_mask=attn, use_cache=False
                    ).last_hidden_state                                   # [B, T, H]
                if events: events[1].record()
                if full_head:
                    full_logits = self.model.lm_head(hidden)
                    logits = full_logits[:, :, self.candidate_token_ids].float()
                    del full_logits
                else:
                    W = self.model.lm_head.weight[self.candidate_token_ids]
                    logits = (hidden @ W.T).float()
                if events: events[2].record()
                probs_good = logits.softmax(dim=-1)[:, :, 0]          # [B, T]
    
                for row, i in enumerate(idxs):
                    valid = attn[row].bool()
                    if self.mini_step:
                        sc = probs_good[row][valid]
                    else:
                        m = (input_ids[row] == self.step_tag_id) & valid
                        sc = probs_good[row][m]
                    out[i] = sc.detach().float().cpu()
    
                if events:
                    events[2].synchronize()
                    self.stage_times = dict(transformer_gpu_span_ms=events[0].elapsed_time(events[1]),
                                            head_gpu_span_ms=events[1].elapsed_time(events[2]))
                del logits, probs_good
            return out
    
    return FullHeadPRM


def bench(a):
    import torch
    from transformers import AutoTokenizer
    rows = json.loads(Path(a.corpus).read_text())
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=False)
    pair = tok.encode('+ -')[1:]
    if len(pair) != 2:
        raise RuntimeError(f'Expected exactly two scoring IDs, got {pair}')
    tag_id = tok.encode(a.tag)[-1]
    for r in rows:
        r['ids'] = tok.encode(f"{r['question']} {r['solution']}", add_special_tokens=True)
        if len(r['ids']) >= 4096 or tag_id not in r['ids']:
            raise RuntimeError('Invalid/overlength scoring input; no silent truncation allowed')
    if a.backend in ('hf', 'hf_full_head'):
        from src.prm.math_shepherd import MathShepherdPRM
        cls = (MathShepherdPRM if a.backend == 'hf' and a.mode != 'profile'
               else make_full_head_class(full_head=a.backend == 'hf_full_head', instrument=a.mode == 'profile'))
        model = cls(a.model, device='cuda:0', prm_dtype='float16', step_tag=a.tag)
        def score(batch):
            return [s.tolist() for s in model.step_scores_batch(
                [r['question'] for r in batch], [r['solution'] for r in batch], batch_size=len(batch))]
    else:
        profile_kwargs = {}
        if a.mode == 'profile':
            from packaging.version import Version
            worker_dir = str((Path(a.out)/'worker_traces').resolve())
            Path(worker_dir).mkdir(parents=True, exist_ok=True)
            if Version(importlib.metadata.version('vllm')) >= Version('0.13.0'):
                profile_kwargs['profiler_config'] = dict(profiler='torch', torch_profiler_dir=worker_dir)
            else:
                os.environ['VLLM_TORCH_PROFILER_DIR'] = worker_dir
                os.environ['VLLM_TORCH_PROFILER_WITH_STACK'] = '0'
                os.environ['VLLM_TORCH_PROFILER_RECORD_SHAPES'] = '0'
        from vllm import LLM, SamplingParams
        model = LLM(model=a.model, tokenizer_mode='slow', dtype='float16',
                    max_model_len=4096, max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_batched_tokens,
                    gpu_memory_utilization=0.85, enable_prefix_caching=False,
                    max_logprobs=max(20, a.k), seed=42, **profile_kwargs)
        params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=a.k,
                                allowed_token_ids=pair, logprobs=2, detokenize=False,)
        def score(batch):
            # Entire batch submitted in one call; no HTTP or staggered arrivals.
            outputs = model.generate([f"{r['question']} {r['solution']}" for r in batch], params, use_tqdm=False)
            result = []
            for r, out in zip(batch, outputs):
                if list(out.prompt_token_ids) != r['ids']:
                    raise RuntimeError('HF/vLLM input tokenization differs')
                scores = []
                for t, token in enumerate(r['ids']):
                    if token != tag_id:
                        continue
                    entry = (out.prompt_logprobs[t+1] if t+1 < len(r['ids'])
                             else out.outputs[0].logprobs[0])
                    if entry is None or any(i not in entry for i in pair):
                        raise RuntimeError(f'Missing +/- logprobs at {r["id"]}:{t}; rerun BOTH arms with larger K (currently {a.k})')
                    good, bad = [float(entry[i].logprob) for i in pair]
                    m = max(good, bad)
                    scores.append(math.exp(good-m)/(math.exp(good-m)+math.exp(bad-m)))
                result.append(scores)
            return result
    def timed(batch):
        torch.cuda.synchronize()
        start = time.perf_counter()
        values = score(batch)
        torch.cuda.synchronize()
        return time.perf_counter()-start, values
    metadata = dict(backend=a.backend, model=a.model, dtype='float16', prefix_caching=False,
                    corpus_sha256=hashlib.sha256(Path(a.corpus).read_bytes()).hexdigest(),
                    gpu=torch.cuda.get_device_name(0), max_num_seqs=a.max_num_seqs,
                    max_batched_tokens=a.max_batched_tokens, mode=a.mode, k=a.k, warmup=a.warmup, repeats=a.repeats,
                    versions={p: importlib.metadata.version(p) for p in ('torch','transformers','vllm')})
    dump(Path(a.out)/f'{a.backend}_metadata.json', metadata)
    if a.mode == 'profile':
        run_profile(a, rows, model, timed)
        return
    with open(Path(a.out)/f'{a.backend}_batches.jsonl', 'w') as log:
        for depth in a.depths:
            subset = [r for r in rows if r['depth']==depth]
            for size in a.batch_sizes:
                batches = [subset[i:i+size] for i in range(0,len(subset),size)]
                batches = [b for b in batches if len(b)==size]
                if not batches:
                    raise RuntimeError(f'Corpus too small for batch {size}; prepare a larger corpus')
                for _ in range(a.warmup):
                    timed(batches[0])
                for repeat in range(a.repeats):
                    for bi, batch in enumerate(batches):
                        elapsed, scores = timed(batch)
                        if any(len(s)!=r['ids'].count(tag_id) or not all(math.isfinite(v) for v in s)
                               for r,s in zip(batch,scores)):
                            raise RuntimeError('Invalid step scores')
                        record = dict(backend=a.backend, depth=depth, batch_size=size, repeat=repeat,
                                      batch=bi, seconds=elapsed, ids=[r['id'] for r in batch], scores=scores,
                                      input_tokens=[len(r['ids']) for r in batch],
                                      padded_tokens=len(batch)*max(len(r['ids']) for r in batch),
                                      actual_input_tokens=sum(len(r['ids']) for r in batch))
                        log.write(json.dumps(record)+'\n'); log.flush()
                print(f'Finished {a.backend}: depth={depth}, batch={size}', flush=True)


def run_profile(a, rows, model, timed):
    """One condition per process. Profile data never enters throughput reports."""
    import torch
    import cProfile
    import pstats
    if len(a.depths)!=1 or len(a.batch_sizes)!=1:
        raise ValueError('Profile requires one depth and batch size per process')
    depth,size=a.depths[0],a.batch_sizes[0]
    batch=[r for r in rows if r['depth']==depth][:size]
    if len(batch)!=size: raise ValueError('Insufficient corpus')
    for _ in range(a.warmup): timed(batch)
    measurements=[]
    cpu=cProfile.Profile()
    if a.backend=='vllm':
        if not hasattr(model,'start_profile'):
            raise RuntimeError('This vLLM version lacks offline start_profile')
        model.start_profile()
        try:
            cpu.enable()
            for _ in range(a.profile_calls):
                elapsed,_=timed(batch)
                measurements.append(dict(profiled_wall_s=elapsed))
        finally:
            cpu.disable()
            model.stop_profile()
        traces=list((Path(a.out)/'worker_traces').rglob('*.json*'))
        if not traces:
            raise RuntimeError('No worker JSON traces produced; profiling was not verified')
    else:
        # CUDA events without torch.profiler first: still separate from throughput.
        for _ in range(a.profile_calls):
            elapsed,_=timed(batch)
            measurements.append(dict(instrumented_wall_s=elapsed, **model.stage_times))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                             torch.profiler.ProfilerActivity.CUDA]) as prof:
            with torch.profiler.record_function('PRM_SCORING_BATCH'):
                timed(batch)
        prof.export_chrome_trace(str(Path(a.out)/'hf_trace.json'))
        with open(Path(a.out)/'operators.txt','w') as f:
            f.write(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=50))
        cpu.enable(); timed(batch); cpu.disable()
    cpu.dump_stats(str(Path(a.out)/'caller_cpu.prof'))
    with open(Path(a.out)/'caller_cpu.txt','w') as f:
        pstats.Stats(cpu,stream=f).sort_stats('cumulative').print_stats(50)
    dump(Path(a.out)/'profile_measurements.json', dict(backend=a.backend,depth=depth,batch_size=size,
         note='Instrumented diagnostics, not throughput. CPU cumulative times include waits; CUDA event spans may include launch gaps.', measurements=measurements))


def report(a):
    from collections import defaultdict
    backends = ('hf', 'hf_full_head', 'vllm')
    data = {b: [json.loads(x) for x in (Path(a.out)/f'{b}_batches.jsonl').read_text().splitlines()]
            for b in backends}
    metas = [json.loads((Path(a.out)/f'{b}_metadata.json').read_text()) for b in backends]
    for key in ('corpus_sha256','model','dtype','k','gpu','versions','warmup','repeats','max_num_seqs','max_batched_tokens'):
        if any(m[key] != metas[0][key] for m in metas[1:]):
            raise RuntimeError(f'Metadata mismatch: {key}')
    def keyed(rs):
        result = {(r['depth'],r['batch_size'],r['repeat'],r['batch']):r for r in rs}
        if len(result)!=len(rs):
            raise RuntimeError('Duplicate measurement keys')
        return result
    keyed_data = {b: keyed(data[b]) for b in backends}
    base = keyed_data['hf']
    errors = {b: defaultdict(list) for b in backends[1:]}
    ranks = {b: defaultdict(list) for b in backends[1:]}
    for backend in backends[1:]:
        other = keyed_data[backend]
        if base.keys()!=other.keys():
            raise RuntimeError(f'Missing measurements: {backend}')
        for key,x in base.items():
            y=other[key]
            if x['ids']!=y['ids'] or x['input_tokens']!=y['input_tokens']:
                raise RuntimeError('Input mismatch')
            if len(x['scores'])!=len(y['scores']) or len(x['scores'])!=x['batch_size']:
                raise RuntimeError('Score batch size mismatch')
            for hs,vs in zip(x['scores'],y['scores']):
                if len(hs)!=len(vs) or not hs:
                    raise RuntimeError('Step count mismatch')
                if not all(math.isfinite(z) for z in hs+vs):
                    raise RuntimeError('Nonfinite scores')
                errors[backend][key[:2]].extend(abs(i-j) for i,j in zip(hs,vs))
            for start in range(0,len(x['scores']),4):
                hx=[min(z) for z in x['scores'][start:start+4]]
                vx=[min(z) for z in y['scores'][start:start+4]]
                ranks[backend][key[:2]].append(max(range(4),key=hx.__getitem__)==max(range(4),key=vx.__getitem__))
    summaries=[]
    for depth,size in sorted({k[:2] for k in base}):
        item=dict(depth=depth,batch_size=size)
        for backend in backends:
            rs=[r for r in data[backend] if (r['depth'],r['batch_size'])==(depth,size)]
            times=sorted(r['seconds'] for r in rs)
            item[backend+'_median_s']=statistics.median(times)
            item[backend+'_p95_s']=times[math.ceil(.95*len(times))-1]
            item[backend+'_nodes_s']=size*len(times)/sum(times)
            item['mean_input_tokens']=statistics.mean(t for r in rs for t in r['input_tokens'])
        # Ratios use total measured times, not ratios of medians.
        item['hf_padding_factor']=sum(r['padded_tokens'] for r in data['hf'] if (r['depth'],r['batch_size'])==(depth,size))/sum(r['actual_input_tokens'] for r in data['hf'] if (r['depth'],r['batch_size'])==(depth,size))
        item['hf_full_head_slowdown']=item['hf_nodes_s']/item['hf_full_head_nodes_s']
        item['vllm_speedup_vs_hf']=item['vllm_nodes_s']/item['hf_nodes_s']
        item['vllm_speedup_vs_hf_full_head']=item['vllm_nodes_s']/item['hf_full_head_nodes_s']
        for backend in backends[1:]:
            item[backend+'_max_score_delta_vs_hf']=max(errors[backend][depth,size])
            item[backend+'_top1_agreement_vs_hf']=statistics.mean(ranks[backend][depth,size])
        item['parity']='PASS' if all(max(errors[b][depth,size])<=a.tolerance for b in backends[1:]) else 'INVESTIGATE'
        summaries.append(item)
    with open(Path(a.out)/'summary.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    print('Depth Batch HF-pair/s HF-full/s vLLM/s Full-head-slowdown vLLM-vs-full Parity')
    for r in summaries:
        print(f"{r['depth']:5} {r['batch_size']:5} {r['hf_nodes_s']:9.2f} {r['hf_full_head_nodes_s']:9.2f} {r['vllm_nodes_s']:7.2f} {r['hf_full_head_slowdown']:18.2f} {r['vllm_speedup_vs_hf_full_head']:12.2f} {r['parity']}")
    if any(r['parity']!='PASS' for r in summaries):
        raise SystemExit('Score parity failed: investigate before interpreting timings.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','bench','report','profile'])
    p.add_argument('--out',required=True)
    p.add_argument('--corpus',required=True)
    p.add_argument('--backend',choices=['hf','hf_full_head','vllm'])
    p.add_argument('--model',default='peiyi9979/math-shepherd-mistral-7b-prm')
    p.add_argument('--generator',default='meta-llama/Llama-3.2-3B-Instruct')
    p.add_argument('--dataset',default='data/math500_gsm8k_format.jsonl')
    p.add_argument('--tag',default='ки')
    p.add_argument('--questions',type=int,default=64)
    p.add_argument('--batch-sizes',type=int,nargs='+',default=[4,8,16,32,64,128])
    p.add_argument('--depths',type=int,nargs='+',default=[1,2,4])
    p.add_argument('--max-num-seqs',type=int,default=128)
    p.add_argument('--max-batched-tokens',type=int,default=16384)
    p.add_argument('--profile-calls',type=int,default=2)
    p.add_argument('--k',type=int,default=5)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--tolerance',type=float,default=.02)
    a=p.parse_args()
    if any(x<=0 or x%4 for x in a.batch_sizes): p.error('Batch sizes must be positive multiples of four')
    if a.max_num_seqs < max(a.batch_sizes): p.error('max-num-seqs must cover largest batch')
    Path(a.out).mkdir(parents=True,exist_ok=True)
    {'prepare':prepare,'bench':bench,'report':report,'profile':bench}[a.mode](a)

if __name__=='__main__':
    main()

