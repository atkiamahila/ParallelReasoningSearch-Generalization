#!/usr/bin/env python3
"""Opt-in token-budget entry point; existing runner/controller files stay unchanged.

Budget is existing re-tokenized generated-text accounting, checked between rounds.
All returned children in the last round are charged/processed, including dead children.
This is a common budget THRESHOLD, not an exact generated-token ceiling.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--token_experiment_limit', type=int, default=500)
    own, remaining = p.parse_known_args()
    if own.token_experiment_limit <= 0:
        raise SystemExit('token_experiment_limit must be positive')
    def arg_value(flag):
        return remaining[remaining.index(flag)+1] if flag in remaining else None
    budget = arg_value('--budget_new_tokens')
    if budget is None or int(budget) <= 0:
        raise SystemExit('Explicit positive --budget_new_tokens required')
    if arg_value('--budget_seconds') != 'inf':
        raise SystemExit('Use --budget_seconds inf so wall time does not determine the result')

    from tot_harness.batched_controller import ProblemState
    old_check = ProblemState.check_budgets
    old_finalize = ProblemState.finalize

    def check(self):
        if not self.finished and self.total_generated_tokens >= self.max_tokens_global:
            self.stop_reason = 'budget_tokens'
            return True
        return old_check(self)

    def finalize(self):
        old_finalize(self)
        record = dict(problem_id=str(self.id), target_tokens=self.max_tokens_global,
                      actual_tokens=self.total_generated_tokens,
                      overshoot_tokens=max(0,self.total_generated_tokens-self.max_tokens_global),
                      stop_reason=self.stop_reason)
        out = Path(os.environ['TOT_OUT_DIR']) / 'token_budget_audit.jsonl'
        with out.open('a') as f:
            f.write(json.dumps(record)+'\n')
        print('[TOKEN_BUDGET_AUDIT] '+json.dumps(record), flush=True)

    ProblemState.check_budgets = check
    ProblemState.finalize = finalize
    runner = ROOT / 'scripts/run_tierA_batched.py'
    source = runner.read_text()
    needle = '    problems = problems[:50]'
    if source.count(needle) != 1:
        raise SystemExit('Runner dataset-limit code changed; inspect before running (no files changed)')
    # Change only the code executed by THIS process, never the repository file.
    source = source.replace(needle, f'    problems = problems[:{own.token_experiment_limit}]')
    sys.argv = [str(runner)] + remaining
    print(f'[TOKEN EXPERIMENT] target={budget}; problems={own.token_experiment_limit}; round-boundary stopping', flush=True)
    exec(compile(source, str(runner), 'exec'), {'__name__':'__main__', '__file__':str(runner)})


if __name__ == '__main__':
    main()

