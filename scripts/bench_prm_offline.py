#!/usr/bin/env python3
"""Isolated offline PRM benchmark. Does not import or modify the controller."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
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
    if a.backend == 'hf':
        from src.prm.math_shepherd import MathShepherdPRM
        model = MathShepherdPRM(a.model, device='cuda:0', prm_dtype='float16', step_tag=a.tag)
        def score(batch):
            return [s.tolist() for s in model.step_scores_batch(
                [r['question'] for r in batch], [r['solution'] for r in batch], batch_size=len(batch))]
    else:
        from vllm import LLM, SamplingParams
        model = LLM(model=a.model, tokenizer_mode='slow', dtype='float16',
                    max_model_len=4096, max_num_seqs=32, max_num_batched_tokens=16384,
                    gpu_memory_utilization=0.85, enable_prefix_caching=False,
                    max_logprobs=max(20, a.k), seed=42)
        params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=a.k,
                                allowed_token_ids=pair, logprobs=2)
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
                    gpu=torch.cuda.get_device_name(0), k=a.k, warmup=a.warmup, repeats=a.repeats,
                    versions={p: importlib.metadata.version(p) for p in ('torch','transformers','vllm')})
    dump(Path(a.out)/f'{a.backend}_metadata.json', metadata)
    with open(Path(a.out)/f'{a.backend}_batches.jsonl', 'w') as log:
        for depth in (1,2,4):
            subset = [r for r in rows if r['depth']==depth]
            for size in (4,8,16,32):
                batches = [subset[i:i+size] for i in range(0,len(subset),size)]
                batches = [b for b in batches if len(b)==size]
                if not batches:
                    raise RuntimeError('Need at least 32 corpus items per depth')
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
                                      input_tokens=[len(r['ids']) for r in batch])
                        log.write(json.dumps(record)+'\n'); log.flush()
                print(f'Finished {a.backend}: depth={depth}, batch={size}', flush=True)


def report(a):
    from collections import defaultdict
    data = {}
    for backend in ('hf','vllm'):
        data[backend] = [json.loads(x) for x in (Path(a.out)/f'{backend}_batches.jsonl').read_text().splitlines()]
    metas = [json.loads((Path(a.out)/f'{b}_metadata.json').read_text()) for b in ('hf','vllm')]
    for key in ('corpus_sha256','model','dtype','k','gpu','versions'):
        if metas[0][key] != metas[1][key]:
            raise RuntimeError(f'Metadata mismatch: {key}')
    def keyed(rs):
        return {(r['depth'],r['batch_size'],r['repeat'],r['batch']):r for r in rs}
    h,v = keyed(data['hf']), keyed(data['vllm'])
    if h.keys()!=v.keys():
        raise RuntimeError('Missing measurements')
    errors=defaultdict(list); ranks=defaultdict(list)
    for key in h:
        x,y=h[key],v[key]
        if x['ids']!=y['ids']:
            raise RuntimeError('Input ordering mismatch')
        for hs,vs in zip(x['scores'],y['scores']):
            if len(hs)!=len(vs) or not hs:
                raise RuntimeError('Step count mismatch')
            errors[key[:2]].extend(abs(i-j) for i,j in zip(hs,vs))
        # Groups of four share a question/continuation family.
        for start in range(0,len(x['scores']),4):
            hx=[min(s) for s in x['scores'][start:start+4]]
            vx=[min(s) for s in y['scores'][start:start+4]]
            ranks[key[:2]].append(max(range(4),key=hx.__getitem__)==max(range(4),key=vx.__getitem__))
    summaries=[]
    for depth,size in sorted(errors):
        item=dict(depth=depth,batch_size=size)
        for backend in ('hf','vllm'):
            rs=[r for r in data[backend] if (r['depth'],r['batch_size'])==(depth,size)]
            times=sorted(r['seconds'] for r in rs)
            item[backend+'_median_s']=statistics.median(times)
            item[backend+'_p95_s']=times[math.ceil(.95*len(times))-1]
            item[backend+'_nodes_s']=size*len(times)/sum(times)
            item['mean_input_tokens']=statistics.mean(t for r in rs for t in r['input_tokens'])
        item['vllm_speedup']=item['vllm_nodes_s']/item['hf_nodes_s']
        item['max_score_delta']=max(errors[depth,size])
        item['top1_agreement']=statistics.mean(ranks[depth,size])
        item['parity']='PASS' if item['max_score_delta']<=a.tolerance else 'INVESTIGATE'
        summaries.append(item)
    with open(Path(a.out)/'summary.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    print('Depth Batch HF nodes/s vLLM nodes/s Speedup Max delta Parity')
    for r in summaries:
        print(f"{r['depth']:5} {r['batch_size']:5} {r['hf_nodes_s']:10.2f} {r['vllm_nodes_s']:12.2f} {r['vllm_speedup']:7.2f} {r['max_score_delta']:9.5f} {r['parity']}")
    if any(r['parity']!='PASS' for r in summaries):
        raise SystemExit('Score parity failed: do not interpret timing as equivalent scoring yet.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','bench','report'])
    p.add_argument('--out',required=True)
    p.add_argument('--corpus',required=True)
    p.add_argument('--backend',choices=['hf','vllm'])
    p.add_argument('--model',default='peiyi9979/math-shepherd-mistral-7b-prm')
    p.add_argument('--generator',default='meta-llama/Llama-3.2-3B-Instruct')
    p.add_argument('--dataset',default='data/math500_gsm8k_format.jsonl')
    p.add_argument('--tag',default='ки')
    p.add_argument('--questions',type=int,default=8)
    p.add_argument('--k',type=int,default=5)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--tolerance',type=float,default=.02)
    a=p.parse_args()
    Path(a.out).mkdir(parents=True,exist_ok=True)
    {'prepare':prepare,'bench':bench,'report':report}[a.mode](a)

if __name__=='__main__':
    main()

