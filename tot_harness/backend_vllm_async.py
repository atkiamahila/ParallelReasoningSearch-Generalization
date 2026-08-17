# tot_harness/backend_vllm_async.py
"""
Async per-request vLLM backend.

Key differences from backend_vllm.VLLMBackend:
  1. One HTTP request per (parent, n-samples) instead of one request for the
     whole round. vLLM's continuous batcher co-schedules them identically on
     the GPU, but each response returns the moment its sequences finish --
     no round barrier at the HTTP layer.
  2. Per-request seeds (fixes the hardcoded seed=42 bug). Seed is derived
     deterministically from (base_seed, request tag) so runs are reproducible
     but siblings across parents are not duplicated.
  3. Every result carries send/arrival monotonic timestamps for anytime-curve
     replay and pipeline diagnostics.

Requires: aiohttp (pip install aiohttp) -- falls back to httpx if present.
"""

import asyncio
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    import aiohttp
    _HTTP_LIB = "aiohttp"
except ImportError:  # pragma: no cover
    aiohttp = None
    import httpx
    _HTTP_LIB = "httpx"


@dataclass
class AsyncGenResult:
    """Per-parent generation result, GenResult-compatible plus timing."""
    texts: List[str]
    time_llm_forward_s: float               # this request's own wall time
    token_logprobs: Optional[List[Optional[List[float]]]] = None
    tokens: Optional[List[Optional[List[str]]]] = None
    # --- pipeline extras ---
    req_idx: int = -1                       # position in the round's request_map
    t_send: float = 0.0                     # time.monotonic() at POST
    t_arrival: float = 0.0                  # time.monotonic() at response parsed
    seed: Optional[int] = None
    error: Optional[str] = None
    usage_completion_tokens: Optional[int] = None


def derive_seed(base_seed: int, tag: str) -> int:
    """Deterministic per-request seed from a stable tag (e.g. problem_id:parent_id:round)."""
    return (int(base_seed) + zlib.crc32(tag.encode("utf-8"))) % (2**31 - 1)


class AsyncVLLMBackend:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "token-abc123",
        max_concurrency: int = 128,
        timeout_s: float = 600.0,
        base_seed: int = 42,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.base_seed = int(base_seed)
        self._sem = asyncio.Semaphore(max_concurrency)
        self._session = None  # created lazily inside the running loop

    # ------------------------------------------------------------------ #
    async def _ensure_session(self):
        if _HTTP_LIB == "aiohttp":
            if self._session is None or self._session.closed:
                self._session = aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=self.timeout_s),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                )
        else:
            if self._session is None:
                self._session = httpx.AsyncClient(
                    timeout=self.timeout_s,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                )
        return self._session

    async def close(self):
        if self._session is not None:
            if _HTTP_LIB == "aiohttp":
                if not self._session.closed:
                    await self._session.close()
            else:
                await self._session.aclose()
            self._session = None

    # ------------------------------------------------------------------ #
    def _payload(self, prompt: str, sampling: Dict[str, Any], seed: int) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "prompt": prompt,                      # single prompt per request
            "max_tokens": int(sampling.get("max_new_tokens", sampling.get("max_tokens", 100))),
            "temperature": float(sampling.get("temperature", 1.0)),
            "top_p": float(sampling.get("top_p", 1.0)),
            "n": int(sampling.get("n", 1)),
            "seed": int(seed),
        }
        if sampling.get("return_logprobs", False):
            payload["logprobs"] = int(sampling.get("logprobs_k", 1))
        if sampling.get("stop"):
            payload["stop"] = list(sampling["stop"])
        if sampling.get("include_stop_str_in_output"):
            payload["include_stop_str_in_output"] = True
        return payload

    @staticmethod
    def _parse_choices(data: dict) -> AsyncGenResult:
        choices = data.get("choices", [])
        texts, chunk_lp, chunk_toks = [], [], []
        for c in choices:
            texts.append(c.get("text", ""))
            lp = c.get("logprobs")
            if lp is None:
                chunk_lp.append(None)
                chunk_toks.append(None)
            else:
                tlp = lp.get("token_logprobs")
                toks = lp.get("tokens")
                chunk_lp.append(tlp if isinstance(tlp, list) else None)
                chunk_toks.append(toks if isinstance(toks, list) else None)
        usage = data.get("usage") or {}
        return AsyncGenResult(
            texts=texts,
            time_llm_forward_s=0.0,  # filled by caller
            token_logprobs=chunk_lp,
            tokens=chunk_toks,
            usage_completion_tokens=usage.get("completion_tokens"),
        )

    # ------------------------------------------------------------------ #
    async def generate_one(
        self,
        req_idx: int,
        prompt: str,
        sampling: Dict[str, Any],
        seed_tag: str,
    ) -> AsyncGenResult:
        """One parent's expansion: n samples in one request, returns on completion."""
        session = await self._ensure_session()
        seed = derive_seed(self.base_seed, seed_tag)
        payload = self._payload(prompt, sampling, seed)
        url = f"{self.base_url}/v1/completions"

        async with self._sem:
            t_send = time.monotonic()
            try:
                if _HTTP_LIB == "aiohttp":
                    async with session.post(url, json=payload) as r:
                        r.raise_for_status()
                        data = await r.json(content_type=None)
                else:
                    r = await session.post(url, json=payload)
                    r.raise_for_status()
                    data = r.json()
            except Exception as e:
                t_arr = time.monotonic()
                return AsyncGenResult(
                    texts=[], time_llm_forward_s=t_arr - t_send,
                    req_idx=req_idx, t_send=t_send, t_arrival=t_arr,
                    seed=seed, error=f"{type(e).__name__}: {e}",
                )
            t_arr = time.monotonic()

        res = self._parse_choices(data)
        res.req_idx = req_idx
        res.t_send = t_send
        res.t_arrival = t_arr
        res.time_llm_forward_s = t_arr - t_send
        res.seed = seed
        return res
