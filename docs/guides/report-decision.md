# Report the final-test decision

After a [locked final test](holdout.md) you can record its decision in the
Traigent portal, so a person can see it before accepting a release.

`traigent.report_decision(func, published, score)` sends one record for one
published best-config version and returns what the portal stored.

It only reports. It does not accept a release and does not move the live version.

## Example

Needs a Traigent API key, a project (`TRAIGENT_PROJECT_ID`) and
`pip install 'traigent[runtime-tvl]'`. A holdout can be reported only from its
first scoring, so this example has rows of its own.

```python
import traigent
from traigent.tvl.models import PromotionPolicy

rows = [
    {"input": {"text": f"invoice {i}"}, "expected_output": f"INVOICE {i}"}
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
    lucky = int(text.split()[1]) % 5 == 0
    return text.upper() if config["style"] == "upper" or lucky else "no idea"


result = answer.optimize_sync(algorithm="grid", max_trials=2)
answer.apply_best_config(result)
published = answer.publish_best_config()
score = traigent.score_holdout(
    answer,
    result,
    split.holdout,
    baseline={"style": "plain"},
    gate_policy=PromotionPolicy(min_effect={"accuracy": 0.05}),
)
record = traigent.report_decision(answer, published, score, agent_ref="agentref_...")
print(record.gate_verdict, record.state, record.candidate_ref)
```

## What is sent

Eight closed fields, and nothing else: no scores, rows, configuration values or
free text.

| Field | Taken from |
| --- | --- |
| `environment`, `best_config_id`, `best_config_version` | the publish answer |
| `candidate_fingerprint` | a digest of the published configuration |
| `gate_verdict` | `score.gate.decision`; `no_decision` without a gate run |
| `gate_result_digest` | a digest of `score.to_dict()`; `no_gate_run` without a gate run |
| `configuration_space_digest` | the space searched by the run that was published |
| `agent_code_version` | `TRAIGENT_AGENT_CODE_VERSION`, else a digest of the agent's module source |

The verdict comes only from the gate. A better score with no `gate_policy` is
reported as `no_decision`.

## When you have to say more

If a field cannot be determined, the call raises `ReleaseCandidateError` naming
it, and sends nothing.

- `agent_ref=`: the `agentref_...` value shown for the agent in the portal. It is
  found without this argument for a content-less run, for
  `@traigent.optimize(agent_ref=...)` and with `TRAIGENT_AGENT_REF`.
- `configuration_space=`: the space the run searched, when that run did not
  happen in this process (for example a result loaded from disk). It is your
  statement: the SDK cannot check it against a run it does not know.

The score must be of the published run. `score_holdout()` keeps the run's id on
the score, and the call refuses a score of another run, even one that chose the
same configuration, or a published version that names no run. So publish the run
you score before you start another one.

A score of a reopened holdout (`score.reopened`) is refused with
`code="holdout_reopened"`: reserve new holdout rows to report a decision.
This check looks at whether this score was the first scoring, as recorded in
this machine's results folder; scoring the same rows elsewhere, or scoring again
later, is not seen.

The source digest is read when you report. If you edited the agent's module after
optimizing, set `TRAIGENT_AGENT_CODE_VERSION` to the version you tested. A
readable value such as `v1.2.3` is hashed before it is sent; a git commit id or
a sha256 digest is sent as it is.

The server must be reached over `https`; plain `http` is accepted only for
`localhost`, `127.0.0.0/8` and `::1`.

## Sending it again

You get the same record only if the score, the configuration space and the code
version are all the same as the first time. If one of them changed, the call
raises `ReleaseCandidateConflictError`; publish a new version to report it. A
`HoldoutScore` is not saved by the SDK, so keep the object if you may need to
send it again: scoring the holdout a second time gives a score that is refused.

## When nothing is sent

Offline mode (`TRAIGENT_OFFLINE_MODE`, `TRAIGENT_OFFLINE`, `offline=True`) and
disabled egress raise `CloudEgressBlockedError`. An `optimization_only` workspace
raises `OptimizationOnlyRefusal`. A missing API key or project is an error too.
