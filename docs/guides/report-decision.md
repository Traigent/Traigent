# Report the final-test decision

After a [locked final test](holdout.md) you can record its decision in the
Traigent portal, so a person can see it before accepting a release.

`traigent.report_decision(func, published, score)` sends one record for one
published best-config version and returns what the portal stored.

It only reports. It does not accept a release and does not move the live version.

## Example

Needs a Traigent API key, a project (`TRAIGENT_PROJECT_ID`) and
`pip install 'traigent[runtime-tvl]'`. `answer`, `result` and `split` are those
of the [holdout example](holdout.md), run connected.

```python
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
  happen in this process (for example a result loaded from disk).

The score must be of the published configuration.

The source digest is read when you report. If you edited the agent's module after
optimizing, set `TRAIGENT_AGENT_CODE_VERSION` to the version you tested.

## Sending it again

The same decision for the same version returns the same record. A different one
raises `ReleaseCandidateConflictError`; publish a new version to report it. A
`HoldoutScore` is not saved by the SDK, so keep the object if you may need to
send it again: scoring the holdout a second time gives a different digest.

## When nothing is sent

Offline mode (`TRAIGENT_OFFLINE_MODE`, `TRAIGENT_OFFLINE`, `offline=True`) and
disabled egress raise `CloudEgressBlockedError`. An `optimization_only` workspace
raises `OptimizationOnlyRefusal`. A missing API key or project is an error too.
