# Locked final test (holdout)

A configuration picked on some rows looks better on those rows than it really is.
A holdout is a set of rows that the search never sees and that you score once, at
the end, to check the winner.

1. `traigent.reserve_holdout(...)` splits your dataset into `.search` and
   `.holdout`.
2. `optimize()` refuses held-out rows before it calls your agent.
3. `traigent.score_holdout(...)` scores the selected winner, and optionally one
   baseline, on the holdout. A second score is refused.

## Example

Runs offline and makes no model calls.

```python
import json
import os

os.environ["TRAIGENT_OFFLINE_MODE"] = "true"
os.environ["TRAIGENT_COST_APPROVED"] = "true"

import traigent
from traigent.tvl.models import PromotionPolicy

rows = [
    {"input": {"text": f"order {i}"}, "expected_output": f"ORDER {i}"}
    for i in range(40)
]
split = traigent.reserve_holdout(rows, fraction=0.25, seed=7)


@traigent.optimize(
    eval_dataset=split.search,
    objectives=["accuracy"],
    configuration_space={"style": ["plain", "upper"]},
    injection_mode="parameter",
)
def answer(text: str, config=None) -> str:
    # "plain" gets every fifth order right, "upper" all of them.
    lucky = int(text.split()[1]) % 5 == 0
    return text.upper() if config["style"] == "upper" or lucky else "no idea"


result = answer.optimize_sync(algorithm="grid", max_trials=2)

score = traigent.score_holdout(
    answer,
    result,
    split.holdout,
    baseline={"style": "plain"},
    gate_policy=PromotionPolicy(min_effect={"accuracy": 0.05}),
)
print(json.dumps(score.to_dict(), indent=2))

try:
    traigent.score_holdout(answer, result, split.holdout)
except traigent.HoldoutAlreadyOpenedError:
    print("second look refused")
```

## Reserving

Pass exactly one of `count=`, `fraction=` (both with `seed=`) or
`holdout_rows=[...]` (row positions from 0). The same data and seed give the same
split. The call fails when a side would be empty, or when the same input is on
both sides; the message names row positions, never row text.

Rows are matched by their input, so a relabelled copy of a holdout row is still a
holdout row.

## What `optimize()` refuses

- `split.holdout`, or any dataset that holds held-out rows (including the test
  split that skill training cut from an in-memory `Dataset` you still hold).
- Any dataset with a row whose input equals a row reserved **in this Python
  process**. A new process does not know about an earlier reservation until you
  call `reserve_holdout` (or `score_holdout`) again.

`train_skill()` still scores its own test split, but refuses a reserved holdout.

`compare()` also refuses a row reserved in this process, whether you pass it or it
is in the declared dataset. Other datasets, including ones declared as a test
split, are compared as before, and `compare()` never records an opening.

## What `score_holdout()` refuses

It refuses a holdout that repeats an input the search used, before anything runs
or is recorded, even if you never called `reserve_holdout`. It checks the rows of
every `optimize()` run of that function in this process, whether they came from
the decorator, `eval_dataset=`, a dataset override or guided generation.

For a result the function did not produce in this process (loaded from disk, or
resumed from an earlier run) it also checks the declared `eval_dataset`. It cannot
know the per-call, override or generated rows of that earlier run. In every case
inputs are matched exactly, and rows seen only by `compare()` or by another
function are not checked.

## Scoring

`score_holdout` uses the same evaluator and cost controls as `compare()`, with the
evaluator declared on the decorator. The result holds aggregates only: per-config
metrics and failed rows, the row count, paired wins, losses and ties on the first
objective, the promotion gate's decision when you pass `gate_policy`, and the
holdout's content digest. `score.to_dict()` is JSON-ready.

The gate needs a value for each objective on every row of both configurations;
otherwise it does not promote. It is a paired t-test, so it also does not promote
when the two configurations differ by exactly the same amount on every row (for
example right everywhere against wrong everywhere); read `paired` in that case.
Policies with chance constraints are refused.

While scoring, the SDK replaces the text of its own log messages, because they
can name rows.

## The record of openings

Each opening is written to
`$TRAIGENT_RESULTS_FOLDER/holdout_openings/` (default `~/.traigent/`) before the
first agent call, so:

- it survives restarts, and of two processes scoring at once one is refused;
- a failed or interrupted evaluation still counts;
- if the record cannot be read or written, nothing is scored.

To score again on purpose, pass `reopen_reason="..."`. The result then says
`reopened: true` and which opening it is. The reason (first 200 characters) stays
in the local file.

The record is a local file keyed by the exact set of holdout inputs. It is a
guard against accidents, not against someone who deletes it, points
`TRAIGENT_RESULTS_FOLDER` elsewhere, or scores a changed set of rows.

To record the decision in the portal, see [Report the final-test decision](report-decision.md).
