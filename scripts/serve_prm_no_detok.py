#!/usr/bin/env python3
"""Dedicated full-PRM server adapter for vLLM 0.15.1."""

import functools
import os
import runpy


def install_patch(request_class):
    original = request_class.to_sampling_params
    count = 0

    @functools.wraps(original)
    def to_sampling_params(self, *args, **kwargs):
        nonlocal count
        params = original(self, *args, **kwargs)

        # Match our full-PRM requests, not ordinary text generation.
        eligible = (
            self.return_tokens_as_token_ids is True
            and params.max_tokens == 1
            and params.prompt_logprobs is not None
            and params.logprobs is not None
            and len(params.allowed_token_ids or []) == 2
            and not self.stream
            and not self.echo
        )

        if eligible:
            if params.stop:
                raise ValueError(
                    "Numeric-only PRM requests cannot use text stop strings"
                )

            params.detokenize = False
            count += 1

            if count == 1 or count % 1000 == 0:
                print(
                    "[PRM_NO_DETOK] applied detokenize=False; "
                    f"requests={count}",
                    flush=True,
                )

        return params

    request_class.to_sampling_params = to_sampling_params


def main():
    from importlib.metadata import version

    enabled = os.environ.get("PRM_NO_DETOKENIZE", "1")
    if enabled not in ("0", "1"):
        raise SystemExit("PRM_NO_DETOKENIZE must be 0 or 1")

    current = version("vllm")

    if enabled == "1":
        if current.split("+")[0] != "0.15.1":
            raise SystemExit(
                f"Adapter inspected for vLLM 0.15.1; found {current}. "
                "Verify the API before enabling."
            )

        from vllm.entrypoints.openai.completion.protocol import CompletionRequest

        install_patch(CompletionRequest)

    print(
        f"[PRM_NO_DETOK] enabled={enabled}; vllm={current}",
        flush=True,
    )

    runpy.run_module(
        "vllm.entrypoints.openai.api_server",
        run_name="__main__",
    )


if __name__ == "__main__":
    main()
