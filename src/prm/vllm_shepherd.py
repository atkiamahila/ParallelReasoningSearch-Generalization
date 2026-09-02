# src/prm/vllm_shepherd.py
"""
Math-Shepherd PRM served by a vLLM instance, scored via prompt_logprobs.

Drop-in for MathShepherdPRM (step mode). Same math, different execution:

  HF path:   forward pass locally, softmax over the {+,-} logits at every
             position where input token == step_tag_id.
  vLLM path: POST the full (question + tagged solution) text with
             max_tokens=1 and prompt_logprobs=K. The server returns, for
             every prompt position, the top-K next-token logprobs. At the
             position *after* each step tag, the PRM's fine-tuning
             concentrates mass on '+'/'-', so both appear in the top-K.
             p_good = exp(lp+) / (exp(lp+) + exp(lp-))  -- identical to the
             HF restricted two-logit softmax (full-vocab denominators cancel).

Positions are located with the same tokenizer the server uses (loaded
locally, tokenizer only -- no weights), mirroring the HF implementation's
id derivation exactly:
    step_tag_id         = tokenizer.encode(step_tag)[-1]
    candidate_token_ids = tokenizer.encode(f"{good} {bad}")[1:]

Step mode only. mini_step (dense per-token) is not supported on this
backend: '+'/'-' are only reliably inside top-K at step-tag positions.

Concurrency: score_batch fires one HTTP request per item from a thread
pool; the vLLM server's continuous batcher does the actual batching.
Validate against the HF backend with scripts/prm_parity_check.py.
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import requests
import torch
from transformers import AutoTokenizer

_MISS_LOGPROB = -20.0  # floor when '+' or '-' misses top-K (rare; counted)


class VLLMShepherdPRM:
    def __init__(
        self,
        model_id: str,
        device: str = "cuda",          # accepted for interface parity; unused
        prm_dtype: str = "float16",    # unused (server-side concern)
        step_tag: str = "ки",
        good_token: str = "+",
        bad_token: str = "-",
        mini_step: bool = False,
        base_url: Optional[str] = None,
        prompt_logprobs_k: int = 5,
        max_workers: int = 32,
        timeout_s: float = 300.0,
    ):
        if mini_step:
            raise ValueError(
                "VLLMShepherdPRM supports step mode only: dense mini_step "
                "scores need '+'/'-' logits at arbitrary positions, which "
                "prompt_logprobs top-K cannot provide. Use the HF backend."
            )
        self.model_id = model_id
        self.base_url = (base_url or os.environ.get("PRM_VLLM_URL", "http://127.0.0.1:18001")).rstrip("/")
        self.k = int(prompt_logprobs_k)
        self.max_workers = int(os.environ.get("PRM_VLLM_MAX_WORKERS", max_workers))
        self.timeout_s = float(timeout_s)
        self.step_tag = step_tag
        self.mini_step = False

        # tokenizer only -- mirrors MathShepherdPRM's id derivation verbatim
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
        self.candidate_token_ids = self.tokenizer.encode(f"{good_token} {bad_token}")[1:]
        self.step_tag_id = self.tokenizer.encode(step_tag)[-1]
        self._good_id, self._bad_id = self.candidate_token_ids[0], self.candidate_token_ids[-1]
        # string forms for the trailing-tag path (completion top_logprobs are
        # keyed by token text, not id, in the OpenAI response format)
        self._good_id = int(self._good_id)
        self._bad_id = int(self._bad_id)
        print(
                f"[PRM INIT] good_id={self._good_id} "
                f"bad_id={self._bad_id} "
                f"step_tag_id={self.step_tag_id}",
                flush=True,
            )
        self._session = requests.Session()
        self.miss_count = 0     # '+'/'-' absent from top-K (diagnostic)
        self.request_count = 0

    # ------------------------------------------------------------------ #
    def _score_one(self, question: str, solution: str) -> torch.Tensor:
        text = f"{question} {solution}"
        payload = {
            "model": self.model_id,
            "prompt": text,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": self.k,   # vLLM extension to the OpenAI schema
            "allowed_token_ids": [self._good_id, self._bad_id],
            "logprobs": 2,
            "return_tokens_as_token_ids": True,
        }
        r = self._session.post(
            f"{self.base_url}/v1/completions", json=payload, timeout=self.timeout_s
        )
        r.raise_for_status()
        self.request_count += 1
        choice = r.json()["choices"][0]
        plp = choice.get("prompt_logprobs")
        if plp is None:
            raise RuntimeError(
                "server did not return prompt_logprobs -- vLLM version too "
                "old or the field is disabled"
            )

        # locate step-tag positions with the same tokenization the server used
        ids = self.tokenizer(text, add_special_tokens=True)["input_ids"]
        n = min(len(ids), len(plp))

        scores = []
        for t in range(n):
            if ids[t] != self.step_tag_id:
                continue
            lp_good = None
            lp_bad = None
            branch = None
            available = None
            if t + 1 < len(plp):
                branch = "prompt_logprobs"
                # tag inside the prompt: next-token dist is id-keyed
                entry = plp[t + 1]
                if entry is None:
                    continue
                available = list(entry.keys())
                lp_good = self._lookup(entry, self._good_id)
                lp_bad = self._lookup(entry, self._bad_id)
            else:
                branch = "completion"
                # tag is the LAST prompt token (to_step_tagged tags the final
                # line too): the distribution after it is the completion's
                # first-token top_logprobs, which are keyed by token text.
                top = (((choice.get("logprobs") or {}).get("top_logprobs")) or [None])[0]
                if not top:
                    self.miss_count += 1
                    raise RuntimeError(
                            "Missing completion top_logprobs after final step tag"
                        )

                good_key = f"token_id:{self._good_id}"
                bad_key = f"token_id:{self._bad_id}"
                lp_good = top.get(good_key)
                lp_bad = top.get(bad_key)
            if lp_good is None or lp_bad is None:
                self.miss_count += 1
                raise RuntimeError(
                        f"Missing +/- PRM logits "
                        f"branch={branch} "
                        f"position={t} "
                        f"good_id={self._good_id} "
                        f"bad_id={self._bad_id} "
                        f"available={available[:20] if available else available}"
                    
                    )

                
            # restricted softmax over the pair == HF two-logit softmax
            m = max(lp_good, lp_bad)
            eg, eb = math.exp(lp_good - m), math.exp(lp_bad - m)
            scores.append(eg / (eg + eb))

        return torch.tensor(scores, dtype=torch.float32)

    @staticmethod
    def _lookup(entry: dict, token_id: int) -> Optional[float]:
        """prompt_logprobs entries are keyed by token id -- int or str
        depending on serializer version."""
        v = entry.get(token_id, entry.get(str(token_id)))
        if v is None:
            return None
        if isinstance(v, dict):
            return float(v.get("logprob"))
        return float(v)

    # ------------------------------------------------------------------ #
    def step_scores(self, question: str, solution: str) -> torch.Tensor:
        return self._score_one(question, solution)

    def step_scores_batch(self, questions: List[str], solutions: List[str], batch_size: int = 8):
        """batch_size is accepted for interface parity but concurrency is
        governed by max_workers; the server's continuous batcher handles
        the rest."""
        n = len(questions)
        if n == 0:
            return []
        workers = min(self.max_workers, n)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self._score_one, questions, solutions))

    def aggregate(self, scores: torch.Tensor, how: str = "min") -> float:
        if scores.numel() == 0:
            return float("nan")
        if how == "min":
            return float(scores.min().item())
        if how == "last":
            return float(scores[-1].item())
        if how == "mean":
            return float(scores.mean().item())
        raise ValueError(f"Unknown aggregation: {how}")
