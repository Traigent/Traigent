# Changelog

All notable changes to Traigent SDK are documented in this file.

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Breaking

- Scoring and metric functions (including functions added with `register_metric` and the surrogate scorer) now receive the value you passed to `traigent.with_usage()`, not the `{"text": ..., "__traigent_meta__": ...}` wrapper. A scorer that reads `output["text"]` or `output["__traigent_meta__"]` has to use `output` and `llm_metrics` instead (#2870).
- `CostTracker` no longer has `start_sync`, `stop_sync` or `manual_sync`, and `CostTrackingConfig` no longer has `enable_server_sync` or `sync_interval`: nothing was ever sent to a server. Positional arguments to `CostTrackingConfig` after `enable_client_tracking` now bind to different fields, so pass them by name. `CostTracker.get_statistics()` no longer returns `successful_syncs`, `failed_syncs`, `pending_sync_items` or `last_sync_time`.
- A snapshot store is now three members: `max_object_bytes`, `create_if_absent(key, data, *, deadline)` and `read(key, *, max_bytes, deadline)`. `read` returns `None` only when the object is surely absent. A store of your own has to be updated; the built-in stores already follow it, and `locator()` is optional.
- `publish_snapshot` takes a `deadline` (a `time.monotonic()` value).
- `RunSnapshot` and `RunSnapshots` are now `RunEntry` and `RunEntries`, without `integrity`. `lookup_run` reports what was recorded and reads no parts; `verify_snapshot` and a restore check integrity.
- `SnapshotArtifactStore` and `CappedReadStore` are removed: every store takes `max_bytes`.
- The `repr` of a store is no longer its address; `locator()` and `result.snapshot_ref.locator` give it. The first-snapshot log line no longer names the folder.
- Reading an absent object needs a list permission: `storage.objects.list` on Google Cloud Storage and `s3:ListBucket` on S3.

### Removed

- The `traigent.cloud.integration_manager` module.

### Added

- `traigent.report_decision(func, published, score)` records a locked final test's promotion-gate decision for a published best-config version in the portal (eight closed fields, no scores or text) and returns the stored record with its state. It only reports; it accepts and releases nothing. See `docs/guides/report-decision.md`.
- Locked final test (holdout): `traigent.reserve_holdout` splits a dataset into search and held-out rows, `optimize()` refuses held-out rows before any agent call (also a dataset declared as a test split, which it used to run on), and `traigent.score_holdout` scores only the selected winner and one optional baseline, once. It refuses rows the search used, and `compare()` refuses rows reserved in the same process. A second score needs `reopen_reason`. See `docs/guides/holdout.md`.
- `@traigent.optimize(upload_examples=True)` or `TRAIGENT_UPLOAD_EXAMPLES=true` sends each row's position, input and expected output when a connected run starts, so the portal can show them. Off by default; any place that says off wins. It needs an explicit `dataset_id`, is refused for held-out test rows, `content_less`, privacy mode, `optimization_only` and more than 1,000 rows, and the run starts only when the server confirms it stored every row (about 1 MiB per request at most). A test set you never declared cannot be recognised. See `docs/api-reference/telemetry.md`.
- A connected run that declares content identity now asks the server to complete the run's identity record after it ends normally. `result.metadata["identity_record_state"]` says `complete`, `draft` or `unknown`. The step never fails a run and takes at most 45 seconds. A trial's content identity now names the trial ID it is submitted under.
- Bring your own storage: a store object is accepted wherever a built-in address was, and `traigent.snapshot.conformance` ships the tests a store has to pass.
- Each capture phase has a limit of 300 seconds (`traigent.snapshot.CAPTURE_PHASE_SECONDS`); when it passes, the run goes on and the result shows the snapshot as `unavailable` or `partial`.
- A run started in a restored folder records in its own snapshots which snapshot it was started from, also offline. `traigent snapshot-log <run or snapshot ID>` shows a run and the ones before it.
- `traigent snapshot-log` without an ID lists the recent runs of a local snapshot folder, with their sizes.
- `traigent snapshot-copy` copies whole runs into another folder or storage and never deletes anything. The guide shows how to use it to free up space.

### Changed

- **Behaviour change: numeric options fail closed (#2893, #2894, #2900, #2917, #3132, #3135, #3247).** Values that used to be accepted, coerced or silently ignored now raise an error naming the field; `bool`, NaN and (unless stated) infinity are rejected. Numpy scalars are accepted: `numpy.int64` and `numpy.float32` stay valid for timeouts and `validate_number`, and `numpy.int64` now also works for `max_trials`, where it used to be refused.
  - `max_trials` must be a positive integer: a float such as `5.0`, `True`, NaN and non-numbers are rejected on the decorator, `OptimizedFunction`, the orchestrator and per-call `optimize()` overrides. A number raises `ValueError`, as `5.0` did before; `True` (which ran one trial) and a non-number raise `TypeError`. `timeout` must be a finite number `>= 0`: NaN, `float("inf")` and `True` are rejected (`0` still cancels before the first trial). If you passed `float("inf")` for no time limit, use `timeout=None` (#2894, #2917).
  - `validate_number` and objective bounds reject NaN and infinity, and `validate_number` rejects `bool` (#2893, #3135).
  - `HybridAPIOptions` and the flat `hybrid_api_*` keyword arguments (including `hybrid_api_timeout` on a directly constructed `OptimizedFunction`) reject a zero, negative or NaN timeout and `bool`/string numerics (#2900).
  - Invoker, batch and chunk timeouts reject NaN and `bool` (`True` was a one-second timeout); hook cost constraints (`max_cost_per_query`, `max_monthly_budget`, `warn_threshold_pct`) must be finite; `coverage_ratio` rejects NaN (#3132).
  - Observability `close()` / `flush()` reject a negative or NaN timeout; `float("inf")` means wait without a bound (#3247).
- **Behaviour change: scoring, identifiers, search and retry edge cases (#2890, #2918, #2949, #2965, #3006, #3017, #3025, #3033, #3046, #3082, #3108, #3147, #3221).**
  - Typed accuracy no longer matches a zero-padded (`"007"`), underscored (`"1_000"`) or non-ASCII-digit string against a numeric gold value (#3221).
  - Metric and objective names may contain only ASCII letters, digits and underscores, and may not start with a digit. `optimize()`, `compare()`, hybrid and resumed runs check the declared names before the first trial and raise `ConfigurationError`, so no agent call is spent (#2965). Offline runs accepted names such as `précision` before; they now follow the same rule, because a connected run cannot submit such a name and `traigent sync` leaves it out. Rename the metric to upgrade; saved results that use such names can still be read. A name such as `exact-match` already failed, but only after the first trial was paid for. An objective with such a name that nothing scored used to run without a value and is refused too. Names that a scorer returns in a mapping are only known when it returns them; the run then stops without a result, also when earlier trials finished (#3471).
  - Measure keys and the names of knobs, agents, composite prefixes and wrapper-service tuned variables must fully match an ASCII identifier: a trailing newline or a Unicode letter is refused where the name is declared (#3006). Parameter names in a decorator's `configuration_space` are not affected.
  - A NaN or infinite objective value is treated as missing on the Pareto front and in hypervolume convergence (#2949).
  - An `IntRange` step that does not divide the span emits a `UserWarning` (a `-W error` run fails on it), and the small-argument presets are legal (#2890, #2891).
  - `optimize(algorithm=...)` at call time normalises case and spacing like the decorator (`""` means `"auto"`) (#2918).
  - A plateau stop tolerance of 0 is treated as 1e-6 (#3025).
  - `CircuitBreaker.call` and the async retry path reject a call with the new `CircuitBreakerOpenError` (a `ServiceUnavailableError`) when the breaker is OPEN, and the call is not retried (the sync `RetryHandler.execute` still returns `None` for every failed call); a failed half-open probe re-opens the breaker at once (#3033, #3082).
  - `generate_optimization_report(save_plots=False)` writes no files; plot methods take an `output_dir` (#3108).
  - `SLAMonitor.stop_monitoring()` returns promptly and a restart never runs two monitor loops (#3147).
  - Scoped `setup_logging` no longer changes the host's httpx/urllib3 log levels (#3017).
  - Sessions with an unparseable `created_at` are skipped and counted by `list_sessions()` and cleanup instead of raising (#3046).
- **Behaviour change: random search samples differ for log and small ranges (#3214, #3216).** `LogRange`, `Range(log=True)` and `IntRange(log=True)` are sampled log-uniformly, as the JS SDK does (integers rounded and clamped); non-positive log bounds raise `OptimizationError`. Log-scale samples, and samples of a range narrower than 0.01, are no longer rounded to 6 decimals: they keep 12 significant digits, or more when the range is narrow next to its bounds (such as 1,000,000 to 1,000,000.005), and are clamped into `[low, high]`. A seeded run over these ranges therefore draws different configurations than before.
- **Behaviour change: search and metric statistics (#2954, #2955, #3220).** Grid search enumerates a repeated list value once (`[1, 1, 2]` runs two trials; `True`, `1` and `1.0` stay distinct, and so do `numpy.int64(1)` and `"1"`, which random search used to try only once). In aggregated mode the best config's metrics average over the replicates that reported each metric, instead of dividing by every replicate. Cost statistics (`mean`, `median`, `std`, ...) are no longer rounded to 6 decimals.
- **Behaviour change: the persisted model-discovery cache trusts its file less (#3165).** A persisted entry's ttl is capped at the larger of the cache's default ttl and 7 days; entries dated more than 5 minutes in the future, or with a NaN or non-numeric timestamp or ttl, are treated as expired.
- **Behaviour change: callbacks are checked at registration (#3115, #3116).** `CallbackManager` raises `TypeError` for an entry with none of the callback hooks (for example `None` or a bare function) when it is registered. `CallbackManager` still accepts a callback that has only some of the hooks. `optimize(callbacks=...)` refuses one, as in 0.37.2: subclass `OptimizationCallback`, which defines every hook, or define all four hooks. `LoggingCallback` validates `log_level` (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`, plus the aliases `WARN` and `FATAL`) and rejects other names.
- **`traigent doctor` and `diagnose()` honour `TRAIGENT_OFFLINE_MODE` (#3185).** With the variable set they skip the network check and treat model checks as offline, as `--offline` does.
- **Framework mapping tables (#2924, #2926, #2939).** LangChain `invoke` and `ainvoke` no longer map a `streaming` parameter and the OpenAI legacy `completions.create` no longer maps `tools` (neither call accepts them, so tuning them failed every trial). Cohere accepts the canonical `top_p` / `top_k` names as well as its own `p` / `k`, which keep working; `top_p` and `top_k` were ignored before. Tuning both names of one argument (`p` with `top_p`, or `k` with `top_k`) raises `ConfigurationError` before the first trial; before, `p` and `k` were applied and the other name was ignored without a word. A bare target name such as `"OpenAI"` raises `ConfigurationError` at construction on every route (`framework_targets=`, `InjectionOptions`, an `injection` dict, `OptimizedFunction`). `framework_targets=["pydantic_ai.Agent"]` injects nothing on this path and now emits a `TraigentWarning` that says so and names the remedy (read `traigent.get_trial_config()` and pass `model_settings` to `agent.run()`).
- **`auto_override_frameworks=True` without `framework_targets` now warns (#2927).** The override runs only when both are set, so this setting alone never applied a tuned value. The decorator now emits a `TraigentWarning` that says so (a `-W error` run fails on it). Pass `framework_targets=["openai.OpenAI"]`, or the class you call.
- **`OptimizationResult` repr redacts tuned configs (#2973).** It prints counts and redacted config markers, matching `TrialResult`, instead of the full best and runner-up configs.

### Fixed

- A successful OIDC or SAML login no longer writes the username to the log.
- A SAML login that is refused logs a fixed text. An error during a SAML login is logged and raised with the name of the exception class, not the SAML library's error text.
- A connected run with a local search algorithm such as `grid` or `random` now sends its session rollup when it finishes, so the portal has the winner check, the metrics rollup and the success rate. Offline and untracked runs still send nothing.
- A connected `grid` or `random` run now chooses its best configuration the same way the default algorithm does, by the mean over repeats of a configuration, and its rollup carries the per-configuration counts. Offline and untracked runs select as before.
- `traigent.with_usage(..., response_time_ms=...)` is now the recorded response time and latency; the SDK's own wall time no longer overwrites it. `execution_time_ms` is still the SDK's timing. A value that is not a finite, non-negative number is ignored.
- The `latency` average now covers every measured row, using the reported time where there is one and the SDK's wall time otherwise, also when no per-example rows are kept.
- A failed Nous model discovery or feedback scrub logs the error type only, not the error text.
- An error for a wrong or misspelled option in `EvaluationOptions`, `InjectionOptions`, `ExecutionOptions`, `HybridAPIOptions`, `ExternalServiceEvaluator` or `TVLOptions` names the field and the expected type, and no longer quotes the value.
- An invalid ID token or an unexpected error in `authenticate_oidc`, and a failed credential-store load, log the error type only, not the error text, which can quote token fields or stored metadata. `verify_access_token` and the chained cause of the credential load error still carry the original error.
- A retry of a partial `traigent sync` skips only the trials uploaded to the cloud session it resumes. A run left partial by 0.37.2 or earlier did not record that session, so its next sync uploads its trials again and the cloud run can show them twice.
- `traigent sync` states the `completed` outcome when it finalizes a run, and stores it as `synced` only when the reply confirms it: a `completed` status, or a typed-session reply for the same session. Any other reply leaves the run `partial`, to be tried again by the next sync and kept by `--clean`. It says so when the cloud run is recorded with another outcome.
- `traigent sync` no longer says the budget was reached whenever no further trial is offered; it gives the reason the server sent.
- A restored connected run that used grid or random search no longer needs `accept_gaps=True` only because it was connected.
- Each agent or evaluator digest accepts at most 256 MiB of file content per file and 512 MiB in all for hashing; for a zip file, its unpacked members count. File headers, the archive directory and source read through `inspect` are not counted. A larger file counts as unreadable, and its digest is never taken from a part of it. A lockfile that cannot be read leaves the agent's coverage partial.
- The requests that link a snapshot and complete a run's identity record have a time limit, also when the server answers very slowly. The run stops waiting at the time limit; a background worker may still finish later.
- The end snapshot is kept, and found by run ID, when the capture at the start failed.
- A part over the store's size limit is recorded as `TOO_LARGE` instead of losing the whole snapshot, and an oversized value is refused before an encoded copy of it is built.
- `verify_snapshot` counts a stored Git diff as present.
- A manifest too large to be restored is no longer stored.
- Code imported from a zip file, or from a stray file in the standard-library folder, is reported as not stored (`AGENT_SOURCE_UNAVAILABLE`).
- Functions and classes defined in a notebook or interactive session, beside the agent and its scorers, are reported as not stored.
- A stalled folder, a slow server or a store that ignores its deadline no longer holds a capture or a read past its time limit.
- A project file whose name cannot be written on every platform (for example `CON.py`) is left out and reported, instead of making the whole snapshot impossible to restore.
- **Backend recommendations cache (#3157).** A failed backend recommendation fetch is no longer remembered for the rest of the process, and the cache is partitioned by the backend URL plus a keyed fingerprint of both the API key and the JWT, so changing either no longer reuses another credential's hints.
- **Streaming Claude and AI21 Jamba replies through `BedrockChatClient` return their text and token usage (#2941, #3043).** `invoke_stream` and `ainvoke_stream` did not read the Claude stream events, so the text was empty, and they reported no usage. The usage of a streamed call now counts toward the trial's tokens and cost. A Claude stream that ends before its final usage event, or that used cached prompt tokens, reports no usage, so its cost is unknown, not almost zero. `model=` works as another name for `model_id=` on every method, not only on `invoke`.
- **W&B artifacts upload under their own names (#3042).** The tracker writes artifact JSON into `wandb.run.dir` and saves it with `base_path` set to the run dir; it no longer writes to the current directory or to a temp dir that was deleted before upload. With `WANDB_MODE=disabled` no artifact file is written.
- **`traigent results list` lists every readable result (#3131).** A result whose metadata is incomplete (for example `{}` or a null `success_rate`) shows `N/A` cells instead of stopping the list, and a missing success rate shows `N/A`, not `0.0%`. Results that cannot be read are counted and named (#3026).
- **Mock mode names the request arguments it ignores (#2798).** A LiteLLM call that passes `tools`, `tool_choice` or `response_format` without `mock_response=` still gets the canned text, and mock mode now logs one warning per argument.
- **`traigent report-example-map` reads dataset rows like an optimization run does (#3056).** It accepts the same field names (`input_data`, `expected`, `answer`, `target`, `label`), does not require an expected output, and takes the first expected-output field when a row has several.
- **Batch search collects every trial it submitted before it stops early (#3057).** `ParallelBatchOptimizer` used to drop results that were still running when patience ran out, so a better configuration could be lost. `convergence_info["early_stopped"]` is now true only when trials were left to run.
- `traigent onboard` and its guide name the command they check for, `traigent mcp register`, when they skip MCP registration (#3139).

## [0.37.2] - 2026-12-28

This is the published build of 0.37.1. Version 0.37.1 was tagged but never published to PyPI, because two of its tests did not support the newest `mcp` and `pyotp` releases. The library code is the same; read the 0.37.1 notes below before upgrading.

### Fixed

- Two tests now run with `mcp` 2.4 and `pyotp` 2.12 as well as with the older supported versions.

## [0.37.1] - 2026-12-28

### Read before upgrading

This is a security release. It contains stricter behaviour that can stop code which ran on 0.37.0: see "Breaking" below. The parts most likely to be noticed are mock mode (more calls are blocked), JWT and OIDC checks (tokens without `exp`, `nbf` or `jti`, or living longer than 24 hours, are refused by default) and the hybrid server (request size, depth and time limits).

What can stop an ordinary `@traigent.optimize` user:

- Mock mode now blocks embedding, rerank, image, audio, `responses` and moderation calls, and requests to more provider hosts.
- `get_global_config()` no longer returns provider keys; read one with `traigent.api.functions.get_api_key`.
- TVL files and constraint expressions have size, depth and arithmetic limits.
- A write to a hard-linked, FIFO or symlinked target is refused.
- Charts must stay inside the working directory, and missing folders are not created for them.
- New result, log and session files are created `0600`.
- Snapshots say `partial` more often, including when a configuration or setting holds a string under a name ending in a credential, such as `openai_api_key` or `password`; a credential under another name and without a known shape is still stored.
- Privacy mode turns the default snapshots off.
- A best config that had to be masked when it was saved is not loaded automatically.

### Fixed: execution snapshots

- A snapshot reports a source file that was edited after it was imported, committed files it does not store, and modules of an installed agent or evaluator that it does not store, instead of saying it is complete. It also does not say complete when the run could not be indexed.
- Stored code is matched by file, not by equal content, and installed folder names are judged below the project root.
- The rerun commands take the dataset along. File names that differ only in spelling are refused only where the target file system would merge them.
- Size limits are applied while a snapshot is read and written. One very large example is refused only after it has been built in memory.
- Privacy mode turns the default snapshots off, and wrapping a function again keeps the inner snapshot settings.
- Describing the platform no longer starts `uname`.
- Known limit: helper code loaded from a zip file or from the standard-library folder is neither stored nor reported.

### Breaking

- **Mock mode now blocks every LiteLLM call other than `completion`/`acompletion`, and covers more provider hosts.** Every LiteLLM `@client` function (`embedding`, `rerank`, image, audio, `responses`, ...) plus `moderation`, `ocr`/`aocr`, `ahealth_check`, `anthropic_messages`, the `*_with_retries` helpers, the Assistants API functions (assistants, threads, messages, runs), `cancel_batch`/`acancel_batch`, `list_fine_tuning_jobs`/`alist_fine_tuning_jobs`, `file_content_streaming`, `acount_tokens`, `anthropic_messages_handler` and `aresponses_api_with_mcp` (each in the forms LiteLLM provides; `adapter_completion` is blocked, not mocked) and LiteLLM's Rust bridge dispatch (`litellm.rust_bridge.runtime.run`/`arun`) raise `MockModeBypassError` while mock mode is on (they previously could reach the provider); the error names the blocked call type. One gap remains: a LiteLLM function reference kept inside an object (a dict, class attribute, closure or default argument) before mock mode was switched on still reaches a custom `api_base` that is not on the host list. Mock mode also blocks requests to the default hosts of more supported providers (including Replicate, Voyage, Azure sovereign-cloud and regional OpenAI/Vertex endpoints, watsonx, SageMaker). The default hosts of general-purpose services used by some providers are blocked in mock mode too, including IBM Cloud IAM (`iam.cloud.ibm.com`) and `chatgpt.com`. Code that called these APIs or hosts under mock mode must stop doing so or disable mock mode. `batch_completion`, `batch_completion_models` and `Router` completion are mocked (each item gets the mock response), not blocked. With `TRAIGENT_MOCK_LLM=true` in the environment or in a `.env` read by `import traigent`, these LiteLLM guards are installed when `import traigent` runs, or at the first `import litellm` when LiteLLM is not imported yet, instead of at the first evaluation; a failed install is sticky and fails closed: every later `import litellm` raises `ImportError` whichever import hook runs first, LiteLLM reads as not installed to `importlib.util.find_spec` only after a refused `import litellm` statement (or immediately when the failure happened with LiteLLM already loaded; until then `find_spec` raises `ImportError`, and a foreign import hook ahead of ours can still return a spec, though importing it is refused and LiteLLM's package code does not run when it is reached by a path the guard can resolve: every file under a directory where a top-level `litellm` package was findable on `sys.path` (or was loaded, or resolved by the import guard) when the install failed is refused (for a single-file `litellm.py`, only that file, not its directory), including a package `__init__` or module reached through any module name, symlink or relative path (a package `__init__` that is only a link to a file in another directory is refused, and so is the directory the link sits in, but not the other files beside its target), and any other `litellm/__init__.py` is refused unless it is provably a subpackage of a loaded package (its module name, spec and loaded parent package agree with its location, or its directory is on a loaded package's `__path__`), so `mlflow.litellm` and similar still import; not covered: LiteLLM code reached under a path the guard could not resolve when the install failed, such as copies, hard links, recompiled or relinked files), and `install_litellm_mock_guards()` raises while an unguarded LiteLLM module is loaded. A flag set in `os.environ` after `import traigent` takes effect at the first evaluation (or call `enable_mock_mode_for_quickstart()`).
- **JWT validation tightened (production and staging).** Identity providers that omit `exp`, `nbf` or `jti` (or issue a non-string or empty `jti`) are now refused; configure the provider to emit them. Opt out with `require_nbf=False` / `require_jti=False` only when constructing `SecureJWTValidator` directly (`get_secure_jwt_validator` hardcodes both). A future-dated `nbf` (beyond the clock-skew leeway) is rejected even when `require_nbf=False`. `OIDCAuthProvider.verify_access_token` now rejects tokens from an issuer other than the configured one and tokens lacking `exp`, `iss` or `sub`.
- **OIDC and TOTP hardening changes behaviour.** `OIDCAuthProvider` gains a `max_token_lifetime` setting (default 24 hours, must be a positive finite number): ID and access tokens whose remaining lifetime (`exp - now`) or total lifetime (`exp - iat`) exceeds it plus 60 seconds of clock-skew slack are rejected, and access tokens without an `iat` claim are rejected. It is a hard limit: providers that issue longer-lived tokens (for example Auth0 allows access tokens up to 30 days; its default access-token lifetime is 24 hours) must raise it. `revoke_token` can now raise `AuthenticationError` when the live-revocation bound is reached (the token is normally kept in a small overflow set so it stays rejected, and other tokens are unaffected; if that set is also full the token is not recorded); treat that as 'revocation not guaranteed'. OIDC claim fingerprints (in `User.metadata["oidc_claims"]` and any log that includes it) are now keyed per process, so they are not stable across restarts or between replicas. TOTP verification for a user with a full live history is refused.
- **PII pseudonyms and redacted audit identifiers are now keyed.** `PIIDetector.pseudonymize_text` tags and the digest in `[REDACTED:user_id:...]` / `[REDACTED:tenant_id:...]` audit identifiers use HMAC-SHA256 (domain-separated, keyed) instead of an unsalted truncated SHA-256; pseudonym tags are now 24 hex characters (was 8). `AuditLogger` reads and validates `TRAIGENT_PSEUDONYM_KEY` once at construction, so later environment changes do not affect that logger's identifier filters. The CI-approval log identifiers (`approver_id=...`) are keyed the same way. The key is `PIIDetector(pseudonym_key=...)` or `TRAIGENT_PSEUDONYM_KEY`. The key check rejects short or very-low-diversity keys (at least 32 bytes and 8 distinct byte values); it cannot measure entropy, so use a random secret, e.g. `python -c "import secrets;print(secrets.token_hex(32))"`. An empty `TRAIGENT_PSEUDONYM_KEY` counts as unset; an explicit `''` / `b''` key raises. An invalid key raises `ValueError` (`PIIDetector`: an explicit key at construction, the environment variable re-read on each pseudonymization that finds PII; `AuditLogger`/`AuditStorage`: at construction), and the CI-approval gate raises `ConfigurationError` when it logs an approval. Without a key a random per-process key is used, so pseudonyms and redacted digests are not stable or joinable across processes or restarts and differ from earlier releases; set `TRAIGENT_PSEUDONYM_KEY` to keep them stable.
- **The hybrid ASGI server (`traigent.wrapper.server.create_app`) now bounds requests.** Bodies over `max_body_bytes` (default 10 MiB) get `413 PAYLOAD_TOO_LARGE`, and JSON nested deeper than `max_json_depth` (default 64) gets `400 INVALID_JSON`; both are `create_app` keyword options and `TraigentService.run` keyword options. Request bytes held by an app's in-flight requests are budgeted per app (`max_buffered_bytes`, default 8 times `max_body_bytes`; a request over budget gets `503 TOO_MANY_BUFFERED_BYTES`; bodies of 64 KiB or less are not charged, and a charged request keeps its bytes until its response has been sent), a body not fully received within `body_read_timeout_s` (default 30 seconds, a total deadline) gets `408 REQUEST_TIMEOUT` and returns its bytes, and a client that disconnects mid-body is dropped without parsing. Request bodies must now be UTF-8 (a BOM is accepted). A `500` body is now the constant `Internal server error`, and a `ValueError` raised while handling a request outside the per-example handlers (other than the server's own validation messages, such as the `timeout_ms` checks) now answers `400 INVALID_REQUEST` with the constant `Invalid request`; details stay in the server log. Errors raised inside a per-example handler are unchanged: they are still reported per example, in `outputs[].error` for execute and `results[].error` for evaluate. A handler that needs the client to see its message should raise `BadRequestError` (exported from `traigent.wrapper`). Service-side misconfiguration (a missing execute or evaluate handler, an invalid tunables handler result or tunable name, or an invalid or failing declaration: a tunables, constraints, objectives, exploration, promotion-policy, defaults, measures or evaluation-kwargs handler that raises `ValueError` or is `async`, or a declared section or `evaluation_kwargs` value of the wrong type) is a server fault and now answers `500 INTERNAL_ERROR` with the constant `Internal server error` (new `ServerMisconfigurationError`, still a `ValueError`, exported from `traigent.wrapper`) instead of `400`; details stay in the server log (`ServerMisconfigurationError.detail`, never in the response). A `ValueError` raised from request processing is still `400`. `InvalidRequestError` (a `BadRequestError` and `ValueError`) is now exported from `traigent.wrapper` for handlers that want the client to see their message with `400 INVALID_REQUEST`. `GET /traigent/v1/capabilities` now reports the enforced `max_body_bytes` as `max_payload_bytes` instead of `null`. The `tunable_id mismatch` message now shows the service's own `tunable_id` with `repr` (`('x')` quoting is escaped), so a quote or control character in it cannot alter the message. The 10 MiB default cap is a ceiling: one maximal request can cost several seconds of CPU and a few hundred MB of memory, so exposed deployments should lower `max_body_bytes` and add a concurrency limit or reverse proxy (see the hybrid-mode client guide).

### Security

- Responses from configured evaluation, prompt, benchmark, project, admin, core-metrics, observability, Langfuse, Nous token, hybrid HTTP and connector HTTP endpoints are now read with a size cap (default 64 MiB, applied to decoded content; override with `TRAIGENT_MAX_RESPONSE_BYTES`) and parsed depth-safely. MCP resource content is size-checked (UTF-8 bytes) and depth-guarded before parsing. HTTP clients that read through httpx now send `Accept-Encoding: gzip, deflate`, decode those encodings with a bounded decoder, and refuse any other `Content-Encoding` (zstd, br, stacked) with a typed error before reading the body. Oversized or pathologically nested responses raise a typed error (`ResponseTooLargeError` / `ResponseDepthError`, or `TransportError` for hybrid transports) instead of exhausting memory or recursing.
- The same cap and depth guard now cover the remaining parse and read sites: backend error bodies (session creation, prompts `problem+json`), Langfuse input/output decoding, the Nous token payload, the Azure OpenAI deployment listing, the runtime requirements client and the OpenRouter key and credits checks (those two are size-capped only: `requests` parses them, so the 100-level and UTF-8 rules below do not apply, and an unreadable body counts as unknown). A deeply nested error body is treated as unparsed instead of raising `RecursionError`. Langfuse: a response over the cap or too deeply nested on the first page of an observation fetch raises `ResponseTooLargeError` / `ResponseDepthError` from the internal page fetch; the public `get_observations_for_trace` (sync and async) catches it and returns an empty list with `partial=True`, as it does for any failed first page; on a later page the rows fetched so far are returned and marked partial; `get_trace` (v2 and legacy, sync and async) returns `None`; the sync legacy path logs a warning that names the cap, while the v2 and async paths log an error with a traceback.
- The cap and depth guard now also cover every other SDK-owned network read: the backend, auth, session, trial, API, sync, token, optimizer, dataset, resilient, analytics, economics, certification, label and observability clients, in `requests`, `httpx` and `aiohttp` form, for both JSON bodies and error text. `requests` calls on these paths stream so the body is read through the cap; `httpx` clients decode through the bounded decoder; error text is truncated (not raised) once over the diagnostic limit, since the HTTP status still reports the failure. Each call site keeps its existing error handling; oversize or over-nested bodies surface as `ResponseTooLargeError` / `ResponseDepthError` (or the site's existing "unreadable body" outcome). Further capped sites: the JWKS fetch (an oversize, over-nested or malformed key set raises `PyJWKClientError`; a caller-supplied `ssl_context` is honoured, redirects are refused), the Bedrock `invoke_model` body (`ResponseTooLargeError`), the snapshot stores (S3, GCS, Azure Blob; `too_large`) and the GitHub snapshot store's JSON depth guard. Snapshot reads are capped by each store's own size policy rather than the generic response limit: the S3, GCS and Azure stores read each part up to its manifest-declared size (5 GiB ceiling; the local store reads each part up to the same size, never over 5 GiB, the GitHub store keeps its own 100 MiB limit, and a length mismatch is still `part_corrupt`) and a snapshot's declared parts may total at most 5 GiB (`too_large`, checked on publish and before any blob is read by `verify_snapshot` and `load_snapshot`); a manifest or idempotency record is read up to a fixed 16 MiB, and a manifest over 16 MiB is refused on publish (`too_large`). A part a store accepted on write stays readable, and re-storing identical content succeeds, for every built-in store (the GCS and Azure stores now refuse on publish what their 5 GiB read ceiling could not return). A stored part longer than its declared size reports `part_corrupt` from `verify_snapshot` (the remaining parts are still checked) and `CORRUPT` from `load_snapshot`. `verify_snapshot` reads each distinct (digest, declared size) once. The `SnapshotStore` protocol keeps `read(key)`; `max_bytes` is an optional extension (`CappedReadStore`), and a store whose `read` declares a named `max_bytes` parameter is passed it; a store whose `read` does not (including `**kwargs` or decorated wrappers) is called as `read(key)` and keeps its own limit. Error bodies read over `urllib` and `aiohttp` are truncated at the diagnostic limit instead of raised. Residual: calls made through provider SDKs (OpenAI, Anthropic and similar clients), the Langfuse SDK client, other boto3 response streams (Bedrock streaming events), and the `response` object attached to a provider SDK exception (read by the SDK before Traigent sees it; only its JSON parse is depth-guarded) are not capped by the SDK. A `requests`/`httpx` response that a caller (or test double) hands over already loaded is size-checked and parsed depth-safely, but its bytes were allocated by the library.

### Fixed

- **JWT replay cache is bounded and fails closed.** Replay records are kept until `min(exp, iat + 3600) + max_clock_skew` and then evicted, using an elapsed-time-clamped clock (anchored when the validator is created) so a wall-clock step after the validator starts cannot make the replay cache evict early or refuse fresh tokens from an issuer with a correct clock; a backward step can refuse tokens minted on the stepped-back clock whose lifetime is shorter than the step (fail-safe) (PyJWT's `exp`/`nbf`/`iat` checks still follow the wall clock); a forward step larger than `max_clock_skew`, or a suspend on platforms without `CLOCK_BOOTTIME`, is logged once as a warning. This assumes the wall clock is correct when the validator is created: a clock already wrong at that point can lengthen retention, or refuse short-lived tokens for up to the size of the error after it is corrected. On platforms without a suspend-aware clock, suspend extends retention (bounded by memory, the safe direction). A replay whose record may already have been evicted is refused. `OIDCAuthProvider.verify_access_token` also enforces the configured issuer, requires `exp`, `iss` and `sub`, refuses revoked tokens, and revocation survives ECDSA signature re-encoding.
- **Revocation and one-time-code replay state no longer forgets live entries.** `OIDCAuthProvider` keeps each recorded revocation until the revoked token's own expiry plus 60 seconds, capped at twice `max_token_lifetime` plus 60 seconds (`max_token_lifetime` plus 120 seconds if the expiry is unreadable); tokens from an identity provider whose clock is ahead by more than `max_token_lifetime` are not covered. `TOTPAuthProvider` keeps used codes until their replay window ends; neither is trimmed by size any more. TOTP check-and-record is now atomic across threads, and TOTP replay history is kept for the widest acceptance window (150 seconds) regardless of the `window` argument.
- **Chart rendering, `.env` writes and the demo token cache no longer follow symlinks or leave the project.** `render_chart` (and the `analytics_render_chart` MCP tool) now writes only inside the current directory (or the new `output_root=` argument, which is resolved, so a symlinked root such as macOS `/var` is accepted), refuses a working directory or root of `/` (a home directory is not special-cased, so set `TRAIGENT_CHART_DIR` for servers launched from `$HOME`), renders in memory, does not create missing directories below the root and refuses a symlink at any level below it. The MCP tool writes into `TRAIGENT_CHART_DIR` when set; that directory is created `0700` and must not be a symlink or a non-directory, and an existing one that is not yours or is group/world-writable is refused. A root pinned by its device and inode (`output_root_id=` / `write_bytes_nofollow(expected_root_id=)`) must also be owned by you and not group/world-writable. Relative and in-directory absolute paths keep working. `PlotGenerator` saves its fixed-name plots the same way. Saving credentials to `.env` refuses a `.env` that is a symlink to another file, and writes with `0600` without following links. `safe_write_text` / `safe_write_bytes` no longer follow a link swapped in after validation, and now also refuse hard-linked or non-regular targets. The walkthrough demo caches its bearer token in a per-user `0600` file (default `~/.cache/traigent/walkthrough/`, created `0700`) instead of a shared `/tmp` path, and ignores a cache that is not private and owned by you; an unusable cache location only warns and the login continues, and a `LANGFUSE_CORE_E2E_TOKEN_CACHE` that names the old shared `/tmp` file is refused.
- **Creating missing parent directories can no longer be redirected outside the target.** `safe_write_text` / `safe_write_bytes`, the `.env` write of `traigent auth` and the `scaffold_eval` MCP tool used to `mkdir` the parents before the no-follow write, so a directory swapped for a symlink in between made them create empty directories outside the intended base (the file itself was still refused). Missing parents are now created inside the same no-follow directory walk (`write_bytes_nofollow` / `write_text_nofollow` gain `ensure_parents=`); on platforms without `dir_fd` support the older check-then-create fallback applies.
- The walkthrough demo now removes the old shared `/tmp/langfuse_core_e2e_token.json` on first run when it is a regular file you own (it could still hold a valid bearer token), and prints a notice; a symlink or a file owned by someone else is left alone with a warning.
- **The MCP server no longer runs project-local modules while naming provider exception classes.** Importing the provider libraries at server import (`openai`, `anthropic`, `httpx`, `litellm`, `requests`, `botocore`) resolves their top-level imports only from the standard library and site-packages for the importing thread. A provider-named file such as `anthropic.py`, or a `jiter.py`, `h11.py` or similar file that only this step imports (for example jiter, h11 or httpcore, dependencies of anthropic and httpx, and botocore's jmespath), is not executed. Modules the SDK imports earlier still resolve from `sys.path` as before: `openai`, `httpx` and `litellm` always, and `requests` and its dependencies (`urllib3`, `charset_normalizer`, `idna`, `certifi`) when the server is started through the `traigent` CLI (`python -m traigent` or the console script), and, with `TRAIGENT_MOCK_LLM` on, every module mock mode's transport guard imports at `import traigent` (including `requests`, `botocore`, `aiohttp`, `httpx` and `grpc` and their dependencies). `sys.path` is not changed and other threads import as usual. Modules imported in this window are cached process-wide, so a later import of such a library elsewhere gets the site-packages copy if the server imported it first.
- **Saved results, run logs and local sessions are now owner-only, and `PersistenceManager.delete_result` stays inside its store.** New result, run-log and session files are created `0600` and the new leaf data directories `0700` regardless of the umask (best effort on Windows); parent directories created along the way follow the umask, and existing directories keep their mode, and existing SDK-owned log and result files that are rewritten or appended to are tightened to `0600`. A FIFO, device or hard-linked file at a write target is refused. On Windows the mode and no-follow handling are best effort. `delete_result` now raises `PathTraversalError` for a name that is not a single plain name on this platform (path separators, `.`, `..`, absolute paths) and for an entry that is a symbolic link or junction; the other methods refuse only a link that leads outside the store.
- **Credentials no longer show up in `repr`, logs or diagnostic dicts.** The client config dataclasses, `APIKey`, `AuthResult`, the hybrid-API option models and the generated request records hide their credential fields from `repr`; the INFO trial-config log and the persisted optimization-log sanitizer now mask nested, camelCase, kebab-case and header-style credential keys, walk dataclasses, exceptions and bytes; the INFO trial-config log also walks pydantic-style models, scrubs the `repr` of any other object and of non-string dict keys, logs sets as lists, maps namedtuples by field name, honours `repr=False` fields (dataclass and pydantic) and masks `Enum` and `bytes` credential keys; it does not raise on an unwalkable value, which is masked as `***REDACTED***` while the rest of the mapping is still logged, and the free-text redactor masks `name=value`, `name => value`, `Authorization:`, CLI-flag, `curl -u user:password`, `auth=(user, password)`, `("Authorization", value)` pair, JSON-escaped and URL userinfo forms, including `Authorization` / `Proxy-Authorization` / `HTTP_AUTHORIZATION` values with any scheme word, string-prefixed (`b'…'`, `rb"…"`, `f'…'`), backtick, triple-quoted and escaped-triple-quoted values, and userinfo whose password contains a `/` (an `@`, `/`, `?`, `#`, `;` or `,` in a password is masked and, in the common shapes listed here, the real host stays readable; the ambiguous shapes are listed under the known gaps: the password ends at the first `@` that is followed by the host, so `https://u:pw@host?next=me@example.com` and `postgres://u:pw@db?x=a@b` keep `host` and `db`, and a password holding `?`, `#`, `;` or `,` (`u:p#ss@host`) is read only when no earlier `@` ends it; the password ends at whitespace, a quote or `<`/`>`; the user part holds an `@` only when it is an e-mail address, so `https://bob@host:abc@y` and `git+ssh://git@github.com:org/repo.git@v1.2` are left alone; `host:8080/path/@x` and `host:8080?e=a@b` are a port and path, not a password), an `Authorization:` value on a later line that is indented deeper than the key's own line (a tab counts as one indent column) or opens with a scheme word (blank lines, `|`/`>` block-scalar headers such as `|2-`, `!!str` and `&anchor` may come between; `\r`, `\r\n` and `\n` all end a line; the schemes are the IANA list - DPoP, OAuth, GNAP, PrivateToken, Concealed, SCRAM-SHA-1, SCRAM-SHA-256, HOBA, Mutual, Negotiate, NTLM, Digest, Basic, Bearer, VAPID - plus AWS4-HMAC-SHA256, ApiKey, SSWS, SharedKey, Key, Bot, Token and Kerberos), a token used as the URL username (`https://TOKEN@host`, 16 or more characters) and `scheme://user: SECRET@host` (a bare `user: SECRET@host` with no scheme is not masked); a composite (tuple or frozenset) key too large or deep to inspect within a fixed budget is treated as credential-named. The CLI masks credential-named values when it prints a best config (the optimize result, session summaries, session JSON output and trial tables). The end-of-run results table and the W&B and MLflow trackers mask credential-named config values too; the local session store keeps tuned values verbatim so dedup, cache lookups and `traigent export` see the real config. The free-text redactor fails closed: after a credential-named key it masks any value except a diagnostic word, a placeholder or an argument-less call, so an innocuous word after such a key may be over-redacted. Known gaps in the free-text redactor: a URL scheme inside quotes (`https://"u":"S"@h`), a credential split across a backslash line continuation, a percent-encoded credential, a URL username shorter than 16 characters, a password made of 1 to 5 digits followed by `/` (or followed by `?`, `#`, `,` or `;` when a `/`, `=`, `&`, `:`, `?`, `#`, `,` or `;` comes before the next `@`, as in `u:12#a=b@host`), a URL password holding a quote, `<`, `>` or whitespace (the text after it is not read), a URL whose password holds both an `@` and a `#` before the host (`u:p@ss#word@host` is cut at the first `@`), a second userinfo that has no scheme of its own (`postgres://u:p@h1:5432,u2:S2@h2` masks only the first), a password holding a raw `@` before a `/` that reads as a valid authority on its own (`user:a@b/c@host` is cut at the first `@`), an e-mail username whose password holds a `/` (`me@corp.com:a/b@host`), a URL with an empty host and an `@` in its path (`https://u:pw@/p@x` is read as a password `pw@/p`, so the text after the last `@` shows as the host), an `Authorization:` value on a later line that is not indented deeper than the key and does not start with a scheme word (`  Authorization:\n  Content-Type: json` is a sibling key, not a value), an `Authorization:` value after more than 64 blank lines (the bound on blank lines between the key, its separator, a scheme word and the value), a scheme word folded onto its own line for a scheme not on the list above, and a secret of no recognisable shape used as a mapping key beneath a credential-named key are not masked. A URL with a port followed by `?`, `#`, `,` or `;` and then an e-mail address (`http://host:8080?me@example.com`, `http://localhost:3000?email@x.io`, `http://host:8080#me@x`) is over-masked: it reads as a digit password and the shown host is wrong (kept this way so `u:12#Secret@db.example.com` stays masked). An `Authorization:` sentence has the rest of its line masked, and the free-text redactor fails closed after a bare `Authorization:` line: an indented line after it (`Authorization:\n    File "x.py", line 3`) and a line that opens with a scheme word (`Authorization:\nToken refresh failed`) are masked as its value. In the log walk, re-walking an aliased pydantic-style model or a zero-field dataclass costs at least one unit of the re-walk budget; the model is admitted before `model_dump()` is called and its dump is computed once per walk and reused, so an exhausted budget stops further dumps and the work on an aliased model is bounded by the budget. A credential-named key followed by a scheme word (`proxyAuthorization: Bearer S`, `X-Api-Key: Bearer S`) or a YAML block or tag header (`api_key: |`, `token: !!str`, `&anchor`) is masked to the end of the value (fail-closed, so a trailing word after the scheme word is masked too): a `|` or `>` block scalar (with chomping or indent indicators and an optional trailing `# comment`) is masked together with every following line indented deeper than the key, blank lines inside included, up to the first line indented no deeper than the key (a sibling key; for a list item such as `- token: |` the key starts after the `- `, so its column is the bound); a `!tag` or `&anchor` followed by a value on the same line masks that value, together with any deeper-indented lines after it, and a `!tag` or `&anchor` with nothing after it (`password: &S1`) is masked as the value; a plain value after a `:` key that continues on deeper-indented lines (`password: S1` + `  S2`) is masked on those lines too; a scheme-word value (and an `Authorization:` header value, including folded Digest parameters) that continues on deeper-indented lines is masked on those lines too; a `!tag`, `&anchor` or scheme-word value is masked to the end of its opaque run (`api_key: Bearer ab}S`), which stops before the next credential-named key so that key is masked on its own (`api_key: Bearer S1}token: Bearer S2`); a block scalar inside a JSON string (`"api_key: |\n  S\n  S2"`, escaped line breaks) is masked the same way. A URL password that holds `,`, `;`, `&`, `|`, `=` or `\` followed by another `scheme://` (`https://u:S,b://c@host`, `https://u:S#x=redis://y@host`) is masked whole; only a 1 to 5 digit password directly before a separator and a `scheme://` reads as a port (before `|`, `&`, `=` or `\` only when that second URL has its own `user:`), so the host list `redis://a:1,redis://b:2@h` keeps both hosts while `https://u:1|x://S@host` is masked whole. Known gaps: an e-mail username whose password holds such a separator and a `scheme://` (`me@corp.com:S,b://c@host`) and a block scalar whose first content line is not indented past the key (`api_key: |` followed by `S` at the key's own indent), a block scalar inside a JSON string whose lines mix tabs and spaces in their indent, a block scalar under a list-item key inside a JSON string (`- api_key: |`, where a sibling line of the list item may be over-masked), a block header written as a literal `|\n` (a backslash and an `n`) outside JSON, a JSON string encoded twice, a block that mixes escaped and real line breaks, an escaped backslash before the `n` of a line break (`\\\\n`) and a plain value that continues on escaped line breaks, a plain continuation line after a first word that is exempt as a diagnostic word or placeholder, and an opaque run broken by a quote (`api_key: Bearer ab"S` leaves `S`); a `&` / `!` property after `=` (`api_key=&S&x=1`) is masked to the end of the property run, so a following `&x=1` parameter is masked too (fail closed). A diagnostic word, placeholder, argument-less call or existing mask after a credential-named key is left readable only when it ends the value: closers and sentence punctuation may follow it (`password: none)`), but `password: none)TAIL` and `api_key: <your key>)TAIL` are masked whole; a value that opens with `)`, `]` or `}` (`password: )S`, `password: &}S`) and a `!tag` / `&anchor` followed by more text on its line (`password: &S1 , S`) are masked to the end of the run or line. By design `,`, `;`, `&`, quotes and Unicode whitespace end a value, masked or exempt (`password: abc,S` masks `abc` and keeps `,S`; `password: none,S` and `password: &,S` keep `S`), and a double-JSON-encoded YAML block scalar is not parsed (only one JSON layer is read). The console progress callbacks, the public global config (`get_global_config()`, `get_version_info()`: credential-named top-level keys such as `openai_api_key`) and the MCP `get_results` / run-summary tools now mask credential-named config values too. <!-- pragma: allowlist secret -->
- Knob names such as `stop_token`, `eos_token`, `special_tokens` and `token_healing` are no longer masked in the INFO trial-config log; `auth_*` and `cookie_*` knob names are still masked there by design.
- **TVL YAML loading is bounded.** A TVL/YAML document is limited to 1 MiB of text, 100 levels of nesting (a deeper one is a `TVLValidationError`, not a `RecursionError` after tens of seconds), and merge keys (`<<`) are budgeted per document rather than per mapping. Constraint-error parameter lists no longer fail on non-string names. Parsing is pure Python, so an adversarial document inside these limits can still take tens of seconds to parse.
- **TVL constraint expressions bound memory and CPU use.** In `compile_constraint_expression`, building a string, bytes, list or tuple by `*`, `+` or `sum(...)` is limited to 1024 elements, integer results of `*`, `+`, `sum`, `math.prod` and `math.lcm` are limited to 4096 bits, and `%` with a string on the left (printf-style formatting) is rejected. Repeating a sequence that contains containers (`[[0]]*2`, `[(a, b)]*2`, `[{}]*2`) now raises `TVLValidationError`. Integer literals are limited to 4096 bits (hex, octal and binary literals included), and list, tuple, set and dict literals to 1024 elements; larger ones raise `TVLValidationError` at compile time. Error messages truncate the echoed expression. Integer operands of `%` and `math.gcd` are limited to 4096 bits even when they come from a tvar value, `sum(...)` stops at the first operand that breaches a cap and rejects a string or bytes argument, and a constraint expression longer than 64 KiB raises `TVLValidationError`. `load_tvl_spec` and `python -m traigent.tvl` reject any YAML integer scalar wider than 4096 bits while parsing (hex, octal, binary, sexagesimal and decimal alike), and a YAML mapping built with merge keys (`<<`) whose merge sources add up to more than 65536 entries, counting every reference (checked before the sources are copied). Schema validation messages truncate the values they echo, tvar names and types included. A tvar domain, default or configuration value is measured over its unfolded tree, counting every reference to an aliased node: it may hold at most 1 MiB of string characters in total (500 aliases of a 1 MiB string are rejected), 65536 nested list, tuple or mapping visits, and 1048576 elements (a flat domain of thousands of values still loads); a whole YAML document is measured the same way right after it is parsed (main spec, `extends` bases, environment overlays and `python -m traigent.tvl` alike, and registry and runtime fragment files), so it holds at most 1 MiB of string characters in total (which also bounds constraint expression text, counted per reference), 65536 nested list, tuple or mapping visits and 1048576 elements (the error names the document, and the top-level section when it can be identified within the shared budget); all the tvar definitions of one spec, or one configuration passed to a constraint, share a 2097152-element budget. Constraint evaluation applies the same limits to the configuration it is given. In constraint arithmetic both operands and results are limited to 4096 bits: an integer operand wider than that is rejected by `+`, `*`, `%`, `math.gcd`, `sum` and `math.prod`, and so is a `*`, `+`, `sum`, `math.prod` or `math.lcm` result. The 4096-bit limit is now inclusive everywhere (a 4096-bit operand is accepted by `+` and `*1`), and `sum(...)` over floats gives the same result as the builtin. Numeric arithmetic below those limits is unchanged. Expressions too deeply nested to parse or compile now raise `TVLValidationError` instead of `RecursionError`; operator chains of several thousand terms still compile. Range bounds must be finite (NaN and infinity are rejected, for the legacy `configuration_space` and for tvars), a legacy parameter `type` must be a string (`0` and `false` included), a spec or `extends` base that is not valid UTF-8 raises `TVLValidationError` instead of `UnicodeDecodeError` (callers that caught `ValueError` no longer catch it), and control characters in echoed values are escaped.
- **The wrapper now validates `session_id` and bounds its session table.** A `session_id` on `/keep-alive`, `/execute` or `/evaluate` must be a string of 1-256 characters (anything else is a `400 INVALID_REQUEST`, where a list or object used to be a `500`; on `/execute` and `/evaluate` a `null` value counts as not sent); the in-memory session table keeps the 10,000 most recently used sessions and evicts the oldest (an evicted id is auto-created again on its next keep-alive); the 404 for an unknown session no longer echoes the id; and `/keep-alive` no longer echoes an invalid `request_id` in its response headers.
- **`TraigentService` idempotency caches now store a fixed-size SHA-256 digest of each request instead of its full JSON text**, so up to 1000 cached entries per cache no longer retain every request body; replay and `request_id` conflict behaviour are unchanged.
- **Remote read caps are tighter.** Remote JSON responses nested deeper than 100 levels are refused with `ResponseDepthError` (they used to parse and then fail in `deepcopy`/DTO conversion); a strict text read (`read_response_text`) of a body that is not valid UTF-8 raises `ResponseEncodingError` instead of `UnicodeDecodeError`, while error text and the response-object text helpers decode invalid bytes with replacement characters; the Nous token refresh no longer follows redirects; `TransportError.response_body` keeps at most 64 Ki characters; and Azure snapshot reads request the stored bytes without inflating a `Content-Encoding`. Analytics path segments of `.` or `..` are rejected.

- Mock-mode `run_optimization` output from the MCP server is returned with credentials masked: known credential shapes and the values of credential-named environment variables of 4 characters or more.
- A refused or failed `export_evidence`, or `scaffold_eval` with `overwrite=true`, leaves the existing files as they were.

### Changed

- Error messages for a TVL file name the parameter, constraint or field and the rule it breaks, and no longer repeat the value or the expression from the file. The errors for a failed key-set or Nous token request show the status, not the address or the server's text.
- **`traigent.api.functions.get_global_config()` and `get_version_info()` no longer return provider API keys.** The `api_keys` entry now lists the providers set through `configure(api_keys=...)` with the value `"***"` instead of the key. Migration: read a key with `from traigent.api.functions import get_api_key`.
- The persisted optimization-log sanitizer now masks a credential value completely (`***REDACTED***`) instead of keeping its first and last four characters.

## [0.37.0] - 2026-12-27

### Summary of changes since 0.36.0

0.36.0 was tagged but not published to PyPI, so this list covers everything since v0.36.0.

- feat: clients call the project addresses of the backend API (breaking, see below); execution snapshots are on by default, are complete enough to rerun a run, and can be restored and compared; a trial reports which dataset rows it was given.
- fix: a numeric range is declared to a connected run as a range; suggested dataset rows are applied the same way in both run modes; a missing or foreign project is refused before sending, with a clear code; observability no longer loses or miscounts traces, including after a fork; TVL follows tvl-spec 2.0.0; security bumps (starlette, litellm, grpcio, urllib3, docutils).
- other: security test hardening, Sonar refactors, live contract and CI updates.

### Behaviour change: execution snapshots are on by default

- Every run through `optimize()` now stores its execution snapshots, **with dataset rows, prompts and source in clear text**, in `<local storage path>/execution-snapshots` (by default `~/.traigent/execution-snapshots`). Before, a run was snapshotted only with `ExecutionOptions.snapshot_store`. Nothing is cleaned up automatically.
- A run connected to Traigent sends which snapshot IDs belong to it, by default and with a store you pass: the snapshot ID, `complete`/`partial` and reason codes, plus the parent run reference for a rerun (read from `traigent-checkout.json` in the working directory). The snapshot's content stays in your storage and offline runs send nothing. The end snapshot is now captured before the session is closed. The end status and reasons now include what was missing at the start. A link never fails a run and is waited for at most 10 seconds, and a failure that is the same for both links of a run is logged once; `result.snapshot_start_link_status` and `snapshot_end_link_status` say what happened. With `snapshot_certificate=True` only the start link is sent.
- Turn it off with `ExecutionOptions(snapshot_store=False)` for one function, or `TRAIGENT_SNAPSHOTS=off` (also `0`, `false`, `no`) everywhere. A store you pass is always used. `snapshot_store=True` is a validation error.
- Turning `TRAIGENT_LOG_EXAMPLE_CONTENT` off also turns the default snapshots off (`TRAIGENT_SNAPSHOTS=on` does not override it).
- A default folder that is itself a symbolic link is refused: the run goes on and `snapshot_status` is `unavailable`.
- `traigent checkout` and `traigent snapshot-diff` no longer require `--store`; without it they search the default folder.
- `LocalDirStore` creates every folder inside its root private to the user.

### Changed: execution snapshots describe the run or say what is missing

- Configuration spaces, configurations, dataset rows and stored options keep their types and order; `rebuild_config_space` and `rebuild_settings` read them back.
- Scorer state (closures, partial arguments, defaults, attributes) is stored, or reported as `EVALUATOR_NOT_CAPTURED`.
- Trials name the dataset rows they evaluated and the winner; settings record the algorithm that ran and environment limits; project install metadata is stored.
- A change of settings, packages, lockfile, install metadata or git commit during a run is `INPUT_CHANGED_DURING_RUN`; a callback of your own is `SETTINGS_NOT_CAPTURED`.
- `verify_snapshot` uses the same completeness rule as the result and returns its `reasons`.
- Project Python files a run loaded are stored as they are, committed or not; `ExecutionOptions.snapshot_uncommitted_files=False` leaves uncommitted and untracked ones out. `UNCOMMITTED_CODE_NOT_CAPTURED` and `UNTRACKED_FILES_NOT_CAPTURED` now count only files that are not stored.
- A run indexes its snapshots in your store; `traigent.snapshot.lookup_run(store, run_id)` finds them by run ID, offline and after the process has exited.

### Added

- A trial's results carry `example_manifest` when the SDK can tell which dataset rows the trial was given and the report fits the size limit: the dataset rows the trial was given (after `max_examples` and subset selection) and whether each was `measured`, `failed` or `not_run`. It holds row numbers, fixed status words and the SDK's own example ids only. Rows are rows of the full dataset. It names the split (`train`, `selection` or `undeclared`); a run stopped before any result reports every row `not_run`. A dataset the SDK knows to be the held-out test split now sends only the status, configuration and aggregate metrics of a trial: no `measures`, row report, workflow or observability traces, per-example features or identity, or error text, live or on later sync. With Traigent observability on, spans from threads the agent starts itself are not covered. The caller's result stays complete. Metrics and `measures` are unchanged.
- `traigent checkout <run | snapshot id> --store <locator> --to <folder>` (and `traigent.snapshot.checkout.checkout_snapshot`) restores an execution snapshot from your own storage into an empty folder, verified against its ID, with a README on how to rerun. A run ID is found offline in your storage's run index and cross-checked with Traigent when it is configured. `traigent.snapshot.inputs.load_inputs` loads a restored folder back into decorator and `optimize()` arguments, and `traigent snapshot-diff` says which inputs of two snapshots or runs differ. Same inputs, not identical outputs. Nothing restored is run. Exit codes: 0 complete, 3 partial, 1 failed. See `docs/user-guide/execution-snapshot.md`.
- `get_experiment_run_ref(project_id, run_id)` on the analytics clients, and the `analytics_get_experiment_run_ref` MCP tool, return the `experiment_run_ref` that the run report and decision brief take; a run without one raises `AnalyticsClientError`.
- Execution snapshots hold what is needed to rerun: declared prompts and tool definitions, the agent build digest, evaluator helper files, Python/platform/SDK versions, installed packages, the lockfile, run settings and (after the run) the trials. `result.snapshot_start_ref`, `snapshot_status` and `snapshot_reasons` say what was captured. Parts holding a well-known credential format are not stored. Same inputs, not identical outputs. See `docs/user-guide/execution-snapshot.md`.

### Changed

- A next-trial reply says "whole dataset" as `selection_strategy: "full_dataset"` with an empty `indices`; any other strategy, or none, must list the rows, and a reply that does neither is refused. `full_dataset` means every row also when the reply lists rows beside it, so this version works with a service that still lists them.

### Breaking

- Process records use the project addresses
  `/api/v1/projects/{project_id}/process-records/{process_record_ref}` and take a
  build session reference (`bsn:...`) instead of a row id. `certify finalize`
  refuses anything else before sending; the finalize body's `build_session_ref`
  must be the same reference; bundle files written with a row id are refused. A
  project (configured, or that of the API key) is required.
- A best-config fetch the backend refuses with HTTP 403 now raises `CloudBestConfigAccessDeniedError` (a `CloudPublishUnavailable` subclass, reason `key_lacks_access`) in every source mode. `repo_then_cloud` and `cloud_then_repo` no longer continue with another source or the default configuration when the API key has no access.
- `ExecutionOptions.snapshot_store` alone now takes a plain, local execution snapshot: it declares no certificate intent, writes no client-evidence file and never blocks or fails a run. The previous strict behaviour (refusals, readiness probe, evidence file) needs `snapshot_certificate=True`, and `snapshot_g1_deadline_days` now requires it. `tes1` manifests require a random `nonce` and the new environment, run-settings and trials parts, so snapshots written by earlier versions no longer load.
- Reads of one experiment group now use the project address `/api/v1/projects/{project_id}/experiment-groups/{group_id}`. `get_experiment_group` returns the group and its `column_manifest`, without source experiments; read them with the new `list_experiment_group_experiments` (`client.experiment_groups.experiments`). `list_experiment_group_configuration_runs` (`client.experiment_groups.configuration_runs`) takes `cursor` and `limit` (1..100, default 20) instead of `page` and `page_size`, and returns `items`, `column_manifest`, `limit`, `next_cursor` and `has_more`, with no totals. `browse_experiment_group_configuration_runs` is removed, `experiment_groups.table` accepts `page_size` up to 100, and `source_experiments` is gone from the group DTOs. The MCP configuration-runs tool gains optional `cursor` and `limit`. The group list address and paging are unchanged.
- `list_experiment_groups` (`client.experiment_groups.list` and the `analytics_list_experiment_groups` MCP tool) now calls `/api/v1/projects/{project_id}/experiment-groups` with the project in the address. Query parameters and the answer are unchanged.
- `scripts/verify_example_results.py` reads the experiments of one project, set with `TRAIGENT_PROJECT_ID`, and stops with a message when there is none.
- The production-reactive client reserves an attempt at `.../attempts/{attempt_ref}/reserve` and reports its result at `.../attempts/{attempt_ref}/report-result`. Request and response bodies are unchanged.
- `ProjectManagementClient` no longer has `create_project`, `update_project`, `get_rate_limit_policy`, `update_rate_limit_policy`, `get_retention_policy`, `update_retention_policy`, `get_export_policy` or `update_export_policy`: these calls require administrator access, which the API key this client sends does not provide. The `Project*Policy*DTO` classes in `traigent.projects` are removed with them. Listing, iterating and reading projects are unchanged.
- `EvaluationClient` evaluator, evaluator-run, score and typed-measure calls now require a project: set `project_id` on the configuration or `TRAIGENT_PROJECT_ID`. Without one they raise `ProjectRequiredError` before anything is sent instead of calling the unscoped `/api/v1beta` address.
- `EvaluationClient` typed-measure create/update, evaluator create/get/update/execute/backfill and score creation now call `/api/v1/projects/{project_id}/...` instead of the `/api/v1beta` addresses. Evaluator list, evaluator runs, score list and annotation queues stay under `/api/v1beta/projects/{project_id}/...`. `EvaluationConfig.api_path` and `EvaluationConfig.measures_api_path` are removed.
- `BackendAnalyticsClient` run report, Pareto, correlations, leaderboard and parameter-insights reads now use these addresses: the run report `/api/v1/projects/{project_id}/experiment-runs/{experiment_run_ref}/report` (the run's public `experiment_run_ref`; anything else raises `ValueError` before anything is sent), and `/api/v1/projects/{project_id}/analytics/runs/{run_id}/pareto`, `/correlations`, `/leaderboard`, `/parameter-insights` and `/example-insights`. `get_project_overview` calls `/api/v1/projects/{project_id}/analytics/optimization-overview`.
- An experiment-run create body no longer carries `id` or `run_id`, at the top level or inside `experiment_data`: the server mints the run id and returns it in the create response. The optimization-only egress filter refuses a run-create body that still carries either key. The egress allow-list no longer has an entry for the address `/experiments/<id>/runs`, which the server does not serve; a request to it is refused.
- The walkthrough seed script reads the run list and run results under `/api/v1/projects/{project_id}/experiment-runs`. The unused experiment-run status update is removed.
- Hybrid sessions are removed: `create_hybrid_session`, `get_hybrid_session_status`, `finalize_hybrid_session` (on `BackendIntegratedClient`) and `OptimizerDirectClient` no longer exist, and `TraigentClient.optimize` in hybrid mode raises `PlatformCapabilityError` before sending anything. The create body (problem_statement, search_space, optimization_config objectives, metadata, title) and the optimizer batch body (submissions, metrics, metadata) are no longer sent.
- `BackendAnalyticsClient.get_run_decision_brief` now takes the run's public `experiment_run_ref` and calls `/api/v1/projects/{project_id}/experiment-runs/{experiment_run_ref}/decision-payload`. The `X-Project-Id` header, query and credentials are unchanged.
- `CoreMetricsClient` run-volume trend, measure distribution, fine-tuning export and export-job calls now use `/api/v1/projects/{project_id}/analytics/...`; a finished export is read from `/export-jobs/{job_id}/artifact`. A project is required.
- Observability trace/session/ingest calls (which can also take the project of the API key, see below), the legacy analytics calls of `CoreMetricsClient` and `EvaluationClient.preview_evaluation_dataset_example_from_trace` now require a project: set `project_id` on the client configuration or `TRAIGENT_PROJECT_ID`. Without one they raise `ProjectRequiredError` before anything is sent (including the observability ingest body) instead of falling back to the unscoped address.
- `ObservabilityClient` without a configured project now uses the project of the API key, asked once per credential. A key that is not tied to one project, or a refused key, raises when the client is created directly and the answer is known then (`ProjectRequiredError` or `AuthenticationError`); otherwise, and for the client behind `@observe`, one ERROR is logged, the traces are counted as dropped and your program continues. The client behind `@observe` never waits for that answer; a client you create waits up to three seconds. In mock mode with no project, traces are suppressed.
- `ObservabilityClient` sends only to the destination it was created with: changing the project, `api_path` or origin of its configuration afterwards raises before any request, and a buffered batch counts as failed. `ObservabilityConfig.api_path` is no longer rewritten with the project; `ObservabilityConfig.project_api_path` gives the scoped root.
- `EvaluationClient` typed measures without a configured project use the project of the API key, and raise `ProjectRequiredError` when there is none. A project id that is not 1 to 128 letters, digits, `_` or `-`, starting with a letter or digit, is refused with `ValueError` for every `EvaluationClient` call.
- `CoreMetricsConfig.api_path` is removed.
- Cohort comparison now posts to `.../observability/analysis/compare`.
- `EvaluationClient.update_annotation_queue_item` and `complete_annotation_queue_item` now take the queue id as their first argument.
- `EvaluationClient.create_evaluation_dataset_example_from_trace` now posts to the dataset's `examples` address.
- `BackendGuidanceProvider` (and `from_async_post`) now needs a project: pass `project_id` or set `TRAIGENT_PROJECT_ID`, else construction raises `ProjectRequiredError`. A project or session id containing `/`, or equal to `.` or `..`, is refused. Guidance plan and result requests go to `/api/v1/projects/{project_id}/sessions/{session_id}/guidance-plan` and `.../guidance-results`.
- `ExampleInsightsClient` now needs a project (`project_id`, `TRAIGENT_PROJECT_ID`, or the project of the API key) and raises `ProjectRequiredError` before any scoring request when there is none. It calls `/api/v1/projects/{project_id}/example-scoring/...`. `backend_url` must be the backend origin, without a path.
- The optional dataset feature upload during a run goes to `/api/v1/projects/{project_id}/example-scoring/{experiment_run_id}/features`. Uploads go to the project the backend reports for the run's session; without one the upload is skipped with a warning and the run continues.

- TVL loading now rejects the two SDK-only constructs canonical tvl-spec 2.0.0 (`tvl-validate`) rejects. A root `environments` map and an objective-level `weight` raise `TVLValidationError` naming the key. The overlay feature is removed: `load_tvl_spec(environment=)`, `TVLSpecArtifact.environment`, `TVLOptions.environment` and `TVLOptions.merged_with`, the `tvl_environment` argument of `@traigent.optimize` and `OptimizedFunction.optimize`, and the `--tvl-environment` CLI option. The singular canonical `environment` snapshot section still loads. Objective weights remain available through `ObjectiveDefinition`/`ObjectiveSchema` in Python; the TVL files in `examples/` lost their `weight:` keys, the `environment_overlays` example is deleted, and the config generator no longer writes `weight` into generated TVL.

- `CoreMetricsClient` analytics summary, pricing catalog and the four dashboard calls now use `/api/v1/projects/{project_id}/analytics/...`; the dashboards are `/optimization-overview`, `/evaluator-quality`, `/project-usage` and `/observability-summary`. They need a project id (`CoreMetricsConfig.project_id` or the project environment variable) and raise `ClientError` without one.

### Fixed

- A suggested list of dataset rows is now applied the same way when trials run one at a time as when they run together: exactly those rows are evaluated, no list or every row means the whole dataset, and a list naming a row the dataset does not have stops the run with an error instead of being dropped or ignored.
- A numeric range such as `"depth": (1, 8)` was declared to a connected run as two choices, so a sampled value like 3 was refused and the run fell back to local. The declared domain now matches what the SDK samples for every form of a space entry, also after an offline run is synced. The legacy session contract now refuses continuous ranges instead of treating their bounds as two grid points. Random search now draws from categorical and fixed dict entries instead of returning the dict as the value.
- Backend refusals about the project of an API key (`api_key_project_mismatch`,
  `project_forbidden`, `project_access_denied`, `project_not_found`,
  `api_key_project_required`) are shown with their code instead of `unknown`, and
  a key of another project gives a message that says what to do.
- When the published best config cannot be read (server error, unreadable
  answer, timeout) and the run goes on without it, one warning now says so, with
  the status and closed error code.
- Requests are no longer dropped when many parallel calls go through the egress
  relay at once.
- A process forked while an API key was being checked now checks the key itself;
  before, the child never checked it again and sent no traces. Remembered key
  decisions are limited to 256; a forgotten key is checked again before anything
  is sent with it.
- A process forked while observability is sending no longer hangs on `flush()`
  or `close()`. The child sends only its own traces: what the parent had queued,
  in flight or open stays with the parent. If the child adds to a trace the
  parent started, that is counted as dropped (`trace_of_parent_process`) and one
  error is logged.

- `ObservabilityClient` no longer counts a trace as sent when it was not sent. If the API key cannot be checked, traces stay in the bounded queue and are tried again. A credential that is never cleared (a user-login token, a refused key) has its traces counted as dropped, with one ERROR message; nothing is raised into your code. Suppressed traces are counted as suppressed.
- `ExampleInsightsClient.get_job_status` called an address the backend does not serve. It now reads the scoring job from `/api/v1/projects/{project_id}/example-scoring/jobs/{job_id}`. The other `ExampleInsightsClient` calls, used with a plain origin as documented, were also missing the `/api/v1` prefix and now include it.
- `ExampleInsightsClient.get_job_status` and `get_dataset_quality` now return the response's `data` object, as documented, instead of the surrounding `{success, data}` wrapper. `get_example_scores` and `get_dataset_quality` keep waiting while scoring is still in progress or not yet computed and raise any other 404 at once, a response without the expected data raises `ValueError`, and filtering by several `example_ids` now returns all of them.
- `ExampleInsightsClient.get_example_scores` now returns all scores, reading them page by page.
- `BenchmarkClient` with a project set calls `/api/v1/datasets/generate` with the project in `X-Project-Id`. The project address it used before is not served.

## [0.36.0] - 2026-12-13

### Summary of changes since 0.35.0

32 commits since v0.35.0 (including merges): 1 public API change, fixes, dependency security updates, docs and CI.

### Changed

- `CoreMetricsClient` analytics summary, pricing catalog and the four dashboard calls now use `/api/v1/projects/{project_id}/analytics/...` (previously `/api/v1beta/analytics/...` or `/api/v1beta/projects/{project_id}/analytics/...`). They need a project id (`CoreMetricsConfig.project_id` or the project environment variable) and raise `ClientError` without one.

### Fixed

- `estimate_cost` (MCP) now prices every model the pre-run cost resolver can price, including current model names.
- `traigent auth login` (password flow): the login payload shape is validated before success is reported, the stored-key precheck guards against an undecodable response body, and the remaining named limits of password-login output hygiene (#3395) are closed.
- The `auth.api_key.validate_failed` log record carries a closed `reason_category` instead of free text (CodeQL alert 173).

### Security

- Dependencies: the vulnerable `orjson` is no longer pulled in through `langgraph-sdk` (now 0.4.16) and `langsmith` (now 0.16.12). The `integrations` extra floors `langsmith>=0.16.12` for pip installs.

### Documentation

- New tutorial for tuning an agent from Claude Code or Codex over MCP, using current Claude model names, with notes on which model names fail the pre-run cost check.
- The analytics path documentation names the v1 project address for the six analytics reads.

### Other

- Added the MCP registry `server.json` (version-matched to the release).
- CI: the SonarCloud coverage step has a 25-minute timeout.

## [0.35.0] - 2026-12-08

### Summary of changes since 0.34.3

186 non-merge commits since v0.34.3: 5 feat, 87 fix, 94 other (test, docs, ci, revert, refactor, chore, style).

- feat: crew and role declaration from code (`optimize(crew=, role=)`); best-config and deploy calls always send the explicit project; local execution of RandomAudit committed sampling; end-of-run usage-analytics send removed; TVL loads requirements, monitors, responses, composites, realizations and extended evaluation_set.
- fix: credentials scrubbed from cloud-client errors and logs; telemetry opt-out and offline mode honoured at send time; stricter TVL validation and p-value checks; plan and dataset input validation; sampling-rate bounds; security bumps (litellm 1.112.2, grpcio, sqlalchemy 2.0.59, filelock 4.3.3, fastapi, mlflow).
- other: new no-new-echo CI check; docs for telemetry, offline mode, cost and budget behaviour; egress audit and canary test hardening; PyPI keywords and README Integrations list.

### Added

- CI check "no new echo" (`scripts/ci/check_no_echo.py`, run in `required-pr-gate` and `scripts/local_gate.sh`): a line a PR adds under `traigent/` must not put a non-literal message in a `raise X(...)` or a logger call (and a logger call may not pass further positional arguments), unless it carries `# no-echo-ok: <reason>`. Existing lines are not checked.
- `@traigent.optimize(crew=..., role=...)` declares which crew and role an agent plays. Both are required together, are validated locally (crew: 1-128 characters of `A-Z a-z 0-9 _ -`; role: 1-128 characters) and cannot be combined with `agents=`. They are sent only as session metadata `crew_declaration` on session create, never in spans, logs, telemetry or local result files. `func.crew_binding` exposes the backend's closed answer (`status` plus ids); an older backend or an offline run reads `unknown`. A conflict with portal membership logs one fixed warning.

### Changed

- Usage analytics are no longer sent at run end. The end-of-run submission, the upgrade-hint submission, the `traigent local list` submission, `LocalAnalytics.submit_usage_stats`, `collect_and_submit_analytics` and the `TraigentConfig.analytics_endpoint` field are removed, so a run no longer waits on an analytics call. The unused local analytics code is removed as well: `LocalAnalytics` (`traigent.utils.local_analytics`), `get_enhanced_cloud_incentives`, the anonymous `.analytics_id` file, and the `TraigentConfig.enable_usage_analytics` and `TraigentConfig.anonymous_user_id` fields (`traigent.initialize` no longer reads an `enable_usage_analytics` keyword: it is not a named parameter, and `initialize` stores any unrecognised keyword argument as an unused global override, so passing it is accepted but has no effect). The local upgrade hint still runs and writes two files in the results folder after a local run, `incentive_state.json` (hint counters) and `cache/session_summary_index.json` (session summary index); nothing in them is sent. `TRAIGENT_DISABLE_HINTS` set to `1`, `true`, `yes` or `on` (case-insensitive) stops both files; any other value, including `0` and `false`, or no value, keeps them. `traigent local list` and `traigent local show` write no new files. A separate, reviewed design may reintroduce analytics later.
- On POSIX systems, newly created regression set files request mode `0o600`, as filtered by the process umask.
- Since 0.34.0, running the keyless quickstart inside CI requires the same approval as any other run: set `TRAIGENT_RUN_APPROVED=1` (optionally `TRAIGENT_APPROVED_BY`). 0.34.0 shipped this change without a note.

### Fixed

- `traigent auth login` (password flow): a timeout prints only `Connection timed out (TimeoutError)` instead of the exception text, an error body in a non-text charset (e.g. `charset=base64`) no longer raises, a 200 answer whose JSON is not an object (or whose `data` is present and not an object, whatever `success` says) prints `Authentication failed: unexpected response` once, the stored-key precheck treats an undecodable body (e.g. `charset=base64`) as an unreadable reply instead of raising, and its debug log records only the exception type name (#3395 named limits 1-4).
- `traigent auth login` (password flow) prints no server-supplied value: a non-200 answer shows only the integer HTTP status and fixed lines (the `X-Request-Id`, `X-Trace-Id` and `Content-Type` header values are no longer printed), and a 200 answer with `success: false` shows a fixed line instead of the backend's `error` text, a connection error prints only the exception type name (never the transport's message), and an error body that is not valid in its declared charset no longer raises. Tests now also pin that a stored-key check refused with a redirect stops login without clearing or changing the stored credentials, and that the sync-manager redirect cases send the real API key on the request that gets the 3xx (#3277).
- `traigent egress relay` now shell-quotes every `export` line it prints, so a value such as `no_proxy=corp.example, internal.example` is no longer cut at the first space.
- Errors from the sync manager for an invalid HTTP header no longer include the header value. They name `TRAIGENT_PROJECT_ID` and the API key as the possible source instead. Limit: a malformed header in a server response also gets this generic message.
- `BenchmarkClient` reports a header value rejected by the HTTP stack with a fixed message that names only the header, and the `requests` key-validation fallback no longer logs the raw transport error text.
- Credentials no longer leave the cloud clients in errors or logs (#3328). Every `BenchmarkClient` transport or parse failure is raised detached from the original exception; a malformed JSON response raises a `JSONDecodeError` whose `doc` is blanked; and proxy URL userinfo (`user:password@host`, with or without a scheme), `uk_`/`tg_`/`tk_` keys and the configured key are removed from benchmark, sync-manager and API-key validation error text. Tenant ids, project ids and hostnames are identifiers and are unchanged.
- Closed the named limits of #3328: foreign error text that still contains an `@` after scrubbing is replaced by a fixed message (`<Class>: details hidden (possible credentials)`); API-key shapes glued after a letter or digit are removed; a failure while summarising an HTTP error no longer leaves the `HTTPError` attached; and the optimization-only gate's `OptimizationOnlyRefusal` passes through the benchmark client detached instead of becoming a generic `ClientError`.
- TVL loading is stricter. A duplicate TVAR name or a repeated enum value is rejected instead of silently dropping a domain or repeating a trial. An int range with `resolution` above 1 is a discrete grid, given to the optimizers as a lazy `{"type": "int", "low", "high", "step"}` entry rather than a list; a fractional resolution is rejected and an integral float such as `2.0` is accepted. `promotion_policy.alpha` and a banded objective `alpha` must be a real number (a quoted number or a boolean is rejected).
- The multiple-testing adjusters in `traigent.tvl.statistics` reject NaN, infinite, negative and non-numeric p-values with `ValueError`. P-values above 1 are still accepted and capped at 1.0.
- The playbook validator checks that `provenance.created_at` is a parseable ISO date-time.
- Small inputs fail closed: `traigent plan` validates `--dataset-size`, `--max-trials` and `--cost-limit` locally with fixed error text that does not echo the value (#2929); `validate_and_suggest` keeps the wrapped function's name, signature and coroutine-ness (#3085); a dataset path containing a NUL byte returns a validation error instead of raising (#3112).

### Known issues

- With litellm 1.111.0, importing `litellm` before `traigent` on a host without network access can make the process exit non-zero. It can exit with status 134 (observed intermittently; in one run of 10 fresh processes, 10 of 10 did). To reproduce, with the two LiteLLM variables unset, start a fresh Python process for each of 10 iterations of `import litellm` in a `python:3.12` container started with `--network none`, with litellm 1.111.0 installed from a local wheel directory (`pip install --no-index --find-links /wh litellm==1.111.0`), and check each exit status. In the same setup, importing `traigent` first with default settings, and setting `LITELLM_LOCAL_MODEL_COST_MAP=True` and `LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS=True` before the first `litellm` import, each gave 0 aborts in 10 runs. litellm accepts only `true` (any case) for these two variables, so `1` or `yes` do not count, and importing `traigent` first does not replace such a value.

## [0.34.3] - 2026-11-28

### Changed

- Package metadata only: PyPI keywords, project Homepage URL and a README Integrations section. No code changes.

## [0.34.2] - 2026-11-24

### Breaking

- **Production-reactive routes are project-scoped and addressed by agent id.** `ReactiveClient` now calls `/api/v1/projects/{project_id}/agents/{agent_id}/production-reactive/<tail>` (previously `/api/v1/production-reactive/agents/{agent_ref}/...`), with the project and agent id each URL-encoded as one path segment. `agent_id` is the id the agents API returns (1-128 characters, no `/`, not `.` or `..`, not an `agentref_` digest); it is passed as `agent_id=` or read from `TRAIGENT_REACTIVE_AGENT_ID`, never from `TRAIGENT_AGENT_ID` (the observability variable). `agent_ref` stays the `agentref_<32 hex>` digest and is still used by the release-family head and publish routes. The project is `project_id` or `TRAIGENT_PROJECT_ID`, and it must match the contract's `project_<hex>` shape. A reactive call without a valid agent id or project id fails before any request. `respond()` and `controller_for()` take the agent id and forward the explicit project. Reactive writes require an API key or a user token; service tokens are refused (403).

### Added

- **Typed not-found for reactive routes.** A closed `404 reference_not_found` from a production-reactive route raises `ReactiveNotFoundError`, a subclass of `ReactiveError` (so existing handlers still catch it).

### Fixed

- Eval audit: the consensus detector now runs on the normal scoring path, including wrong-by-score cells, Bedrock model-family ids and consensus ranking, and the holdout refuses synthetic rows.
- The outcome-matrix artifact honors the `TRAIGENT_LOG_EXAMPLE_CONTENT` opt-out.
- Session network error handlers log the exception with its traceback.
- The regression CLI lets non-`SystemExit` `BaseException`s propagate, while ordinary exceptions at module import stay a closed exit-2 result.

### Security

- Store, label-state and egress-log files are contained to their base directory: they are opened without following symlinks, must be plain files, and path errors are closed (they do not echo the path).
- The egress relay verifies TLS certificates by default and no longer returns from a `finally` block.
- `opentelemetry` is raised to 1.45.2 (GHSA-mf5v-w3w3-f6cg), and the install floors for the opentelemetry packages are now `>=1.45.2`.

## [0.34.1] - 2026-11-23

0.34.0 was tagged but never published to PyPI: its publish job failed unit tests under the newest pyotp, litellm and openai. 0.34.1 is the first 0.34 release on PyPI and contains everything listed under 0.34.0.

### Fixed

- The mock-mode transport guard error now also subclasses httpx `RequestError`, so httpx-based retry and except paths catch it.
- Examples, docs and presets move off OpenAI models with announced shutdown dates to `gpt-5.4-mini` (small tier) and `gpt-5.2` (large tier); the `model` range preset is now `["gpt-5.4-mini", "gpt-5.2"]`.
- Test fixtures updated for pyotp 2.12 (longer TOTP secret) and the litellm 1.110 price table.

## [0.34.0] - 2026-11-21

### Breaking

- **Agent decision calls moved to the project-level agent paths.** `BackendAnalyticsClient.agent_decision_ensure`, `agent_decision_latest` and `agent_decision_answer` (and the analytics MCP tools of the same names) now call `/api/v1/projects/{project_id}/agents/{agent_ref}/decisions/ensure`, `.../latest` and `.../{decision_id}/answer` (previously `/api/v1beta/agent-decisions/{agent_id}/...` and `/api/v1beta/agent-decisions/{decision_id}/answer`). The project is `project_id` or `TRAIGENT_PROJECT_ID` and is required (it is in the path, never an `X-Project-Id` header); without one the call fails closed before any request. `agent_decision_answer` and the `agent_decision_answer` MCP tool now take the agent id as their first argument because the route carries it. The SDK has no caller of the agent-lifecycle routes or of the removed public `agents/admin/stats` route; the lifecycle field rename (`agent_ref` to `lifecycle_agent_ref`) needs no SDK change.
- **Agent head read moved to the project-level path.** `fetch_agent_head_generation_sync` and `fetch_agent_head_generation_by_ref_sync` (signatures unchanged) now call `GET /api/v1/projects/{project_id}/agents/{agent_ref}/best-config-head` (previously `/api/v1/best-configs/agent-heads/{id}` and `/by-ref/{agent_ref}`; the by-ref route was never served). The project is the client's `project_id` (or `TRAIGENT_PROJECT_ID`); without one the read fails closed. The by-ref method validates the echoed `agent_id` instead of the retired `agent_ref` and `exists` members.
- **Runtime agent satellites moved to the project-level agent paths.** `RuntimeClient.list_breaches` now calls `GET /api/v1/projects/{project_id}/agents/{agent_ref}/production-breaches` and `get_next_step` calls `GET /api/v1/projects/{project_id}/agents/{agent_ref}/next-step` (previously `/api/v1beta/.../agents/{id}/production-breaches` and `/api/v1beta/.../agent-readiness/{id}/next-step`). `production-requirements` calls stay on `/api/v1beta`. The optimization-only egress allowlist admits the new reads and still refuses the retired `agent-readiness` routes.
- **Prompts client addresses prompts by server-issued ref.** `get_prompt`, `delete_prompt`, `get_prompt_version`, `resolve_prompt`, `get_prompt_analytics`, `run_playground`, `create_prompt_version` and `update_prompt_labels` now take the prompt `id` (`prompt_ref`) instead of the name; name paths are closed by the backend. `list_prompts` and `iter_prompts` no longer accept `search` or `label`; use the new `search_prompts` / `iter_search_prompts` (`POST .../prompts/search`, substring match on name and description). New `find_prompt(name)` and `get_prompt_ref(name)` look a prompt up by exact name. `resolve_prompt` now sends `POST .../{prompt_ref}/resolve` with a JSON body. `get_prompt_analytics(recent_limit=, recent_page=)` is now `get_prompt_analytics(limit=, cursor=)` and `recent_links_pagination` is a `CursorPagination` (`limit`, `next_cursor`, `has_more`; the total is `totals.link_count`).
- **Prompts client moved to project-scoped URLs, cursor pagination and typed errors.** `PromptManagementClient` now calls `/api/v1/projects/{project_id}/prompts` only; the project id is part of the path (from `PromptManagementConfig(project_id=...)` or `TRAIGENT_PROJECT_ID`) and there is no default project, so a missing id raises `ConfigurationError`. `PromptManagementConfig.api_path` is now a read-only property and is no longer a constructor argument. `list_prompts(page=, per_page=)` is now `list_prompts(limit=, cursor=)` (limit 1 to 100; no total count) and `response.pagination` is a `CursorPagination` (`limit`, `next_cursor`, `has_more`); `iter_prompts(per_page=)` is now `iter_prompts(limit=)` and follows the cursor. Failures that come back as `application/problem+json` raise `PromptApiError` subclasses (`PromptNotFoundError`, `PromptInvalidRequestError`, `PromptConflictError`, `PromptNotPermittedError`, `PromptPaymentRequiredError`, `PromptUpstreamError`), all still `ClientError`; HTTP 429 raises `RateLimitError` and 503 raises `ServiceUnavailableError`. Generic prompt-client errors no longer include the raw response body in `details["body"]`; code that read it must stop (it now gets a `KeyError`). Added `delete_prompt` and `get_prompt_version`.

### Changed

- **Best-config and deploy calls now always send the configured project as `X-Project-Id`.** `BackendIntegratedClient.fetch_best_config_sync` and `publish_best_config_sync` (flat `/api/v1/best-configs`, including the protected agent-head publish) and the `ReactiveClient` deploy routes `get_pinned_config` (`GET /api/v1/best-configs/agent-heads/{agent_ref}/config`), `publish_deploy` and `finalize_publish` (`.../publish-results/{key}` and `.../finalize`) send the project from the client's `project_id`, else `TRAIGENT_PROJECT_ID`, trimmed of surrounding whitespace and otherwise as configured; URLs are unchanged. An explicitly passed blank project, or an explicit one containing a control character (checked on the raw value before trimming, so a trailing CR, LF or TAB is refused), now raises before any request; the deploy controller checks it before reserve or start, so a rerun is not blocked. `TRAIGENT_PROJECT_ID` is used as the config layer resolves it (already trimmed). A custom `ReactiveClient` transport receives the project header (as `headers=`) only if it sets `accepts_headers = True`; any other custom transport is still called with four arguments, sends no header and never falls back to the environment. With no project configured no header is sent and the backend decides, so a project-bound API key still works; a 422 whose top-level `error_code` is the string `PROJECT_CONTEXT_REQUIRED` or `PROJECT_CONTEXT_REQUIRED_FOR_WRITE` on these calls (flat publish, protected publish and fetch, and the three deploy routes; not the path-scoped agent-head read) is mapped, without retry, to an error saying "this call needs a project: set TRAIGENT_PROJECT_ID or use a project-bound key".

### Added

- **Continuous Tuning (Python SDK).** New `traigent.tuning` package (`Tuning`, `FailureRate`, `RandomAudit`, `ModelReleased`, `OnBreach`, `Every`, `ProposeFix`) that compiles to a TVL 1.7 module (`to_tvl`) and validates it with the TVL reference linter (`validate`, diagnostics unchanged); `traigent.observe(agent=..., tune=Tuning(...))` attaches the compiled policy as `fn.tuning`; new `traigent tune compile|check|simulate` commands, and a local controller that runs the spend step only (a person approves a run; releasing a candidate is planned, not built: a platform-signed release does not exist yet, `follow="head"` serves the function's in-code default configuration until a platform-signed release exists (a `head.json` configuration is never applied; traces carry `head_state`, not a generation), and the local release entry points refuse with `E_UNSUPPORTED_IN_RELEASE`). The pilot trigger is a schedule: monitor-breach, episode and external triggers are refused at construction. Tuning runs are pinned to local (offline) execution so no configuration values reach the backend (a connected configuration is refused with `E_CONNECTED_TUNING_REFUSED`), and `fcntl` is imported only when the store lock is used, so the CLI starts on Windows. Without a `tvl` release that supports 1.7, decoration still succeeds but the policy is unvalidated and executing paths refuse with `E_TVL_VALIDATOR_UNAVAILABLE` (no schema-only fallback). Guide: `docs/guides/continuous-tuning.md`.

- **`traigent egress relay` and `TRAIGENT_EGRESS_RELAY` (#3313, #3315, #3322).** A local relay logs what the SDK sends to the backend. A production-configured SDK can use it through `TRAIGENT_EGRESS_RELAY`; the opt-in refuses under an env proxy, the log keeps allowlisted route words, and the plan URL no longer doubles `/api/v1`.
- **Regression sets (#3309, #3311).** A committed regression set with `traigent regression add`, plus `traigent regression confirm` and `check`.
- **Per-example repeat outcomes with a 95% interval (#3308).**
- **`X-Project-Id` is sent on backend writes when a project is configured (#3298).**

### Fixed

- **Continuous Tuning: a failed optimization is diagnosable.** An approved run whose optimizer raises is recorded with a closed reason (`cost_preflight_refused`, `unpriced_model`, `connected_tuning_refused`, `optimizer_raised`; fact `optimize_failed` in the controller journal, never the exception text), the full exception goes to the local log only, `StepReport.errors` and the `tune step` JSON list it, and `tune step` exits non-zero. The guide documents the `runtime_liveness_missing` check warning (the builder does not emit a liveness requirement in the pilot) and the schedule anchor versus the store origin day.
- The deprecated `TRAIGENT_OBSERVABILITY_PRIVACY_MODE` variable (the JS SDK's name) is now honoured by the Python SDK (`true` restricts to `metadata`, `false` has no opinion); if it disagrees with `TRAIGENT_OBSERVABILITY_CAPTURE_CONTENT`, content capture is off and a deprecation warning names the variables (#3269).
- **Trace egress to Traigent now needs an explicit `optimization_only: false` from key validation, and the async workflow client no longer follows redirects.** A `/keys/validate` answer with the flag absent or non-boolean is refused (retried after 60 s) instead of cached as unrestricted. The OTel init reads the offline state once, and the exporter re-checks the key gate before every POST. `WorkflowTracesClient.ingest_traces_async` sends with `allow_redirects=False` and treats a 3xx as a failed send.
- **The bundled `traigent-tracing` add-on is gated at send time (0.1.2); the SDK now requires it.** The add-on built its own OTLP exporter, so a credential latched `optimization_only` after a tracer was handed out could still be sent. It now builds the SDK's gated exporter (frozen headers, per-request check) and fails closed if that is unavailable; add-ons older than 0.1.2 are ignored in favour of the built-in tracing. Public `traigent.observability.otel.init` also never sends a key that was absent when the egress gate ran.
- **Sync writes send the explicit project (#3321).** `SyncManager` now puts the project on session writes, which fixes the HTTP 422 against backend #6114.
- The dataset converter and the MCP plan tool now follow the configured backend URL (#3318, #3316).
- **Continuous Tuning: the agent code version reaches the backend only as a digest.** A git commit id, a sha256, `src:<sha256>` or `tag:<sha256>` is sent as is; any other valid version (1-128 characters of `[A-Za-z0-9_.:+-]`, for example `v1.2.3`) is sent as `tag:` plus the sha256 of the value, and the readable value stays local (`code_version_label()`, the `tune` CLI). Invalid values are refused with `E_INVALID_CODE_VERSION` without echoing the value (#3325).

### Known issues

- `traigent egress relay` without a command prints `export NO_PROXY=...` and `export no_proxy=...` lines with the value unquoted. Pasting them into a shell where the value contains shell metacharacters can fail to set the variable; the relay then is not bypassed and requests fail closed rather than leaking. Fix planned for 0.34.1.
- When the optimization-only next-trial request fails before it is sent (for example an invalid `TRAIGENT_PROJECT_ID`), the sync client's error result can include the configured project id text. Fix planned for 0.34.1.

## [0.33.0] - 2026-11-06

### Added

- **`traigent certify bind --store <locator>` reads a cloud snapshot store.** `certify bind` can now read the execution snapshot from any supported store, not only a local directory. Locators carry no credentials and are secure by default: plain `http://` is refused, GitHub locators use the unambiguous `github+v2://` form (branch percent-encoded, then an optional `/prefix`; an unversioned `github://` locator with a prefix is refused), a GitHub Enterprise locator carries its API URL and is honoured only when it equals `TRAIGENT_GITHUB_API_URL` (so a hostile locator cannot redirect `GITHUB_TOKEN`), and local paths may contain `?` and `#`. The `snapshot-azure` extra now includes `azure-identity`. See `docs/user-guide/execution-snapshot.md`.
- **`traigent certify bind --declared-mode private_online`.** SDK sessions send `privacy_mode: true`, which the server records as `private_online`; binding with the default `current_online` was refused at prepare. Pass `--declared-mode private_online` for such runs. The default stays `current_online` (never a stronger claim), and a defaulted refusal now tells you to pass the flag.
- **Optional server-side encryption for `S3Store`.** `server_side_encryption` and `sse_kms_key_id` (or `TRAIGENT_SNAPSHOT_S3_SSE` and `TRAIGENT_SNAPSHOT_S3_KMS_KEY_ID`, so locator-based CLI use works) are sent on every put, including the endpoint probe, for buckets whose policy requires SSE-KMS. Values are validated against a closed list, errors and `repr` never echo the key id, and the default is unchanged. An explicit `aws:kms` without a key id uses the AWS-managed `aws/s3` key, not the bucket's default key.
- **Certification pins accept ECDSA P-256.** `traigent certify pin` now accepts both signature algorithms of the Schema vocabulary (`ed25519` and `ecdsa_p256_sha256`), requires the pinned key type to match the algorithm (P-256 curve for ECDSA), and refuses everything else. Previously it refused the backend's P-256 certificates with `PIN_INVALID`.
- **Sessions declare the SDK identity.** Session-create metadata now carries `sdk_identity` (`sdk_ref`, `sdk_version`), built from the build's recorded commit and omitted when none is recorded. Exactly that shape is allowed through the optimization-only egress projection. Without it the backend refused certification with `SDK_IDENTITY_UNAVAILABLE`.
- **Dependency: `traigent-schema` 7.1.0** (adds the `private_online` declared mode).
- Documentation: a guide, "Block destructive tool calls with local guards" (`docs/guides/local-guards.md`), and a runnable example (`examples/advanced/local-guards/`) for `LocalGuardSet`, `guarded` and `LocalGuardError` from `traigent.runtime`.
- **`traigent certify bind --store` (#2883)** takes a snapshot-store locator; use exactly one of `--store` or `--store-dir`.
- **`traigent certify bind --declared-mode` (#2896)** records a declared mode (`offline`, `current_online` or `private_online`). The session-create metadata carries an `sdk_identity` field, and S3 snapshot stores read server-side encryption from `TRAIGENT_SNAPSHOT_S3_SSE` (`AES256`, `aws:kms` or `aws:kms:dsse`).

### Fixed

- A ref-less runtime guard revocation now revokes nothing, and the guard reference vectors gain 8 reference-derived cases.
- The hooks lock file is created with mode 0600 and an existing lock file is tightened to 0600.
- A blank or whitespace-only `TRAIGENT_RUN_COST_LIMIT` now means "unset": the default limit applies silently instead of logging a misleading "Invalid TRAIGENT_RUN_COST_LIMIT=''" warning. Non-blank unparseable values still warn.
- **A scorer exception is a failed trial with its spend, not an "unpriced call" (#2852).** When an objective metric raises, the rows already ran: the failed trial now keeps the spend they measured instead of reporting none, so the run no longer aborts with `Cost extraction failed ... unpriced call` and the budget counts that spend.
- **OpenRouter responses are priced at the requested id (#2854).** OpenRouter reports `response.model` without the `openrouter/` prefix, and some of those bare ids (`anthropic/claude-haiku-4.5`, `meta-llama/llama-3.3-70b-instruct`, `mistralai/mistral-small-3.2-24b-instruct`) have no price. A call requested through OpenRouter now falls back to the prefixed id, then the requested id, before the "Unknown model ... returning zero cost" warning fires, so a correctly priced run no longer sends users to custom pricing.
- Model validation now rejects the Claude models Anthropic has retired: 3.5 Haiku, dashed 3.5 Sonnet, Sonnet 4, Opus 4 and Opus 4.1, including `-latest`, undated (`claude-opus-4-1`, `claude-opus-4-0`, `claude-sonnet-4-0`) and OpenRouter dotted spellings. They are also dropped from the shipped known-model lists (#2876).
- OpenRouter funds preflight now also reads the account balance (`/api/v1/credits`) and reports the lower of it and the per-key limit; `unknown` is kept when either call fails. OpenRouter's "would exceed your available credits given your current in-flight requests" error is now classified as insufficient funds, not a retryable error (#2877).
- `local_storage_path` now also relocates `incentive_state.json` and `.analytics_id` (they were written to `~/.traigent` on every local run), and `TRAIGENT_DISABLE_HINTS=1` (which now also skips the hint-path usage-stats update and its background analytics submission) no longer creates the hint state at all (#2874).
- **SDK core defect group (#2790, #2807, #2809, #2815, #2819, #2820, #2821, #2822, #2823, #2846, #2847).** Behaviour changes to know about:
  - `@traigent.optimize` no longer warns about `minimal_logging` unless you set it (#2790).
  - The pre-run cost estimate prices every config-space key named `model`, `model_name`, `model_id`, `engine` or ending in `_model` (so a cascade's `expert_model` raises the estimate), reads the output cap from `max_tokens`, `max_output_tokens`, `max_new_tokens`, `max_completion_tokens`, `max_length` and `max_tokens_to_sample`, and prints sub-cent amounts such as `$0.0051` instead of `$0.01` (#2807, #2815, #2821). The results table shows cost metrics as USD and `*_ms`/`latency` as milliseconds instead of percentages; a missing latency reads `n/a`.
  - `get_optimization_insights`, `ConfigurationComparison.get_best_configuration` and the W&B sweep goal follow each objective's direction. An undeclared custom primary objective now raises the standard "declare an orientation" error instead of being treated as higher-is-better; declare it through the objective schema or `results.metadata["objective_orientations"]` (or pass `orientation=` to `get_best_configuration`) (#2819, #2846). Trials missing the primary metric are excluded from insights instead of scored 0.0. `multi_objective_analysis` entries gain an `orientation` key, `best`/`improvement` can be `None` for a secondary objective with unknown direction, and `performance_summary.improvement` is now best versus worst in the objective's direction.
  - Session `improvement` is `(best - baseline) / abs(baseline)`, negated for minimized objectives; a measured 0.0 is shown and a zero baseline reads `n/a (baseline 0)` (#2820). Regression/trend detectors no longer skip a zero baseline or flip sign for a negative one (#2847).
  - `Range`, `LogRange` and `Choices` reject NaN/inf, and `IntRange` rejects a non-integer `step`, with a `ValueError` naming the field; tiny float steps keep every grid point (#2822).
  - `traigent optimize` exits 1 and prints no success banner when every trial of a function failed (#2823).
  - Configured mock latency (`TRAIGENT_MOCK_DELAY_MS`) no longer blocks the event loop in async LiteLLM, LangChain and Bedrock mock paths (#2809).
- **Auth and error classification decided by status and exception class, not message wording (#2806, #2818, #2832, #2833, #2834, #2835, #2842, #2843, #2844, #2845; #2805 partial).** A rate limit, outage or network error no longer deletes stored credentials: `traigent auth login`/`status` check the key in three states and only the backend's `{"valid": false}` clears it (the MCP `auth_status` reports `valid: null` when the backend did not answer). `auth logout` and `auth status` report a present-but-locked secure store, and logout removes the encrypted entry. `/keys/validate` and provider failures are categorised by HTTP status first (429/5xx/408 are never an invalid key; `waf` matches as a word); `is_provider_api_key_failure` trusts a status only from provider SDK exceptions, so a user tool's `KeyError("api_key")` or SQL error naming an `authentication` table is a per-example failure instead of aborting the run. A 4xx session-create answer is logged as a backend refusal, not as an unreachable backend; the legacy-contract retry applies only to typed-shape statuses, and 425/429 trial submits are retried up to 3 times honouring `Retry-After`. The CI approval message shows a real token path and expiry, and `traigent info`/`doctor`/`algorithms` match the live state. The legacy `has_next` next-trial shape is accepted (#2805, rest pending an owner decision).
- **`traigent check`, `generate-config`, `results rerank` and `local` CLI fixes (#2797, #2799, #2800, #2802, #2803, #2804, #2824, #2825, #2826, #2827, #2828, #2829, #2830, #2831).** `check` loads modules inside packages (by path or dotted name) and string-annotated dataclasses through one shared loader, scores its baseline with the decorator's `default_config` and the same cost and latency measurement as an optimized trial, treats a zero baseline as an improvement from zero, deduplicates aliases and imports, rejects unknown `--functions`, makes `--dry-run` exit non-zero on blocking issues, and ends with a verdict that separates validation errors from no improvement (the `git push --no-verify` hint is gone). `generate-config` never emits an empty or reversed range and no longer ends `-o python`/`--apply` in a traceback. `results rerank` exits non-zero on invalid input and weights. `local cleanup` requires `--days >= 1`, asks for confirmation (`--yes` skips it) and deletes only completed, failed and cancelled sessions (a session left in pending or running by a crashed run is never cleaned up; a created_at without a time zone is read as UTC); `local sync` exits 1 on failure. The MCP tools share the loader: a decorated function is found only if it is an `OptimizedFunction` or a plain function carrying `optimize`, aliases count once, and a relative import outside a package gets a message naming the missing `__init__.py`. A package directory that other users can write to (or another user owns) is not climbed, so its `__init__.py` is never run.
- **Docs, examples and plugins no longer teach options the SDK rejects or ignores (#2836-#2841).** Shipped snippets use real `@traigent.optimize` keywords (a guard test scans every tracked snippet); `traigent.initialize(offline=...)` now raises `TypeError` instead of being silently ignored (pass `offline=True` to the decorator or `TraigentConfig`); the Claude Sonnet 3.5 dated and `-latest` ids are on the retired-model denylist and removed from the model catalog; a TVL spec with `max_parallel_trials` no longer fails at decoration; and under seamless injection an exception raised by your own function now propagates unchanged and the function runs once, instead of being re-executed. An unknown model reported by a provider SDK as a typed 404 (OpenAI, Anthropic, LiteLLM, Cohere, Gemini, Bedrock) still becomes a `ConfigurationError`; other errors are no longer reclassified by message text.
- **The cloud bridge's last-resort model and the pricing report no longer name shut-down models (#2650).** The bridge now uses `DEFAULT_MODEL` instead of the invalid `gpt-3.5`, and the SDK pricing report no longer lists `gpt-3.5-turbo` / `gpt-4-turbo`, which are shut down as of 2026-10-23.
- **Exit codes of `traigent quickstart`, `validate`, `check` and `optimize` are documented and pinned by a test** (`docs/features/onboarding.md`).
- **Mock mode: honest refusals, request-shaped LiteLLM replies, wider transport guard (#2795, #2796, #2798, #2801, #2810, #2811, #2812, #2813, #2814, #2816, #2817).** A mock run refused by the pre-run cost preflight is now told the dry-run route (`TRAIGENT_COST_PREFLIGHT_MOCK_EXEMPT` with a non-production environment, or a smaller slice) instead of spend approval, in the estimator, unpriced-model, non-interactive and MCP paths. The end-of-run banner, error hints and `traigent diagnose` no longer point at the deprecated `TRAIGENT_MOCK_LLM`, and diagnose sees the in-code flag. Under mock mode LiteLLM `mock_response=`, `n=` and `stream=True` (sync and async) get a reply of that shape; LangChain `with_structured_output` (and any call bound with `response_format`) raises `MockModeStructuredOutputError` instead of crashing or returning `None`; Bedrock `ainvoke_stream` no longer depends on `aioboto3`. The transport guard now also covers `boto3`/botocore and gRPC channels and the hosts of every SDK provider, logs one warning per blocked host, and an all-failed run records `MOCK_TRANSPORT_BLOCKED`. The activation banner and docs name exactly which classes are mocked (embeddings and other chat classes are not).

### Changed

- Offline licence files now fail closed when the token has no expiry. A signed (or legacy unsigned) offline licence whose `exp` claim is missing or not a finite number is refused and the SDK runs at the free tier, the same as an expired licence. Reissue such licences with an `exp` claim. The grace period default (86400 s) is unchanged.

- `custom_evaluator` now surfaces non-objective `ExampleResult.metrics` keys in `trial.metrics`, matching the tuple and `metric_functions` lanes; objectives and SDK-computed names are never overwritten (#2873).

- A session-create quota refusal (HTTP 429/402 `quota_exceeded`) now reports the allowlisted resource name, limit, usage, requested units and reset time from the backend payload (all re-validated and re-rendered by the SDK; backend free text is still dropped), and suggests waiting until the reset time as well as upgrading (#2855).
- A connected run that fails (or is cancelled) is no longer finalized as COMPLETED on the backend: the finalize request now carries a top-level `optimization_outcome` (`completed` / `failed` / `cancelled`). Deploy the Backend change first; an older Backend ignores the key. Local storage records `cancelled` as such (#2853).
- **Behaviour change: `Choices.embedding_model(provider=...)` no longer falls back to OpenAI embedding models (#2650).** Any provider other than `openai` used to return OpenAI models (for example `"mistral"`, `"cohere"`, `"ollama"` or a typo); it now raises `ValueError` naming the supported providers. `"openai"` is matched case-insensitively. The `"google"` alias applies to `Choices.model` only; embedding models exist for OpenAI only. `Choices.model` already raised for an unknown provider, and now also raises `ValueError` for `provider=""` (unless a `TRAIGENT_MODELS_*` override for that tier is set), a non-string `provider`, a non-string `tier` (all three were silently accepted or raised `AttributeError`), and gives an unknown `tier` its own error naming the valid tiers. `provider=None` still selects the cross-provider defaults for both.
- **Plan, quota and upgrade messages now link one pricing page, `https://traigent.ai/pricing` (`traigent.config.backend_config.PRICING_URL`).** Licence, session-quota, quota-remedy and billing limit/upgrade errors include it; a test pins those sites.
- **Authorization revocation needs a `ref` (#2886).** A revocation applies only when both the grant and the `authorization_revoked` event carry a `ref`. A revocation without one revokes nothing, and a grant without one is never revoked (`traigent/runtime/guards.py`).
- **`traigent-schema` is pinned to `7.1.0` (#2889).**

## [0.32.0] - 2026-10-31

### Breaking changes

- The SDK requires Python 3.12 or newer; Python 3.11 is no longer supported (see Changed).
- `traigent/skills` is no longer bundled in the package; install the skills with `npx skills add Traigent/traigent-skills` (see Removed).
- `strategy=` is removed from `@optimize`, `.optimize()`, `.optimize_sync()` and `OptimizedFunction(...)`; use `algorithm=` (see Removed).
- `OptimizationResult.total_cost` and `metrics["total_cost"]` are unknown (`None` / absent) when any trial's cost could not be measured, instead of a partial sum (see Changed).
- OpenAI models retired on 2026-10-23 are now rejected by model validation (see Changed).
- In strict self-hosted endpoint mode, an unset backend endpoint raises `EndpointNotConfiguredError` instead of falling back to the vendor portal. This applies only when you opt in (see Added).
- When the backend refuses session creation with a closed refusal code, the SDK raises `SessionBackendRefusedError` instead of continuing with a local session (see Changed).

### Added

- **Strict self-hosted endpoint mode (#2770).** Set `TRAIGENT_REQUIRE_EXPLICIT_ENDPOINT=1` (or `TRAIGENT_DEPLOYMENT_PROFILE=self_hosted`) and the SDK never falls back to the vendor portal. If no endpoint is configured (`TRAIGENT_BACKEND_URL`, `TRAIGENT_API_URL` or stored `traigent auth login` credentials), it raises `EndpointNotConfiguredError` before any network call. The vendor portal link, signup hint, local-usage analytics endpoint, dataset-converter default and CSP backend origin are disabled in this mode; set `TRAIGENT_WEB_URL` for portal links. The endpoint is resolved only when a backend call is needed, so offline and local-only flows keep working without one. Default behaviour is unchanged. See `docs/features/authentication.md`.
- **Opt-in `optimization_only` egress mode.** Enabled with `TRAIGENT_OPTIMIZATION_ONLY` or an explicit `optimization_only` argument, and also switched on when the backend reports it for your key. In this mode the SDK sends only a closed, fixed set of fields about the optimization loop, refuses free text in the search space and default configuration, refuses operations the server does not accept in this mode (traces, datasets, hosted model calls), and denies requests to routes outside a fixed allowlist by default. When the mode is off, nothing changes.
- **Runtime requirements and reactive policies (`traigent.runtime`, `@traigent.requirement`).** Declare a runtime requirement on a function, register it idempotently, watch for breaches and start a human-approved fix, with local guards (`guarded`, `LocalGuardSet`) that act in process. The CLI is `traigent requirements validate|apply|status|watch|respond|explain`. Importing the package starts nothing and contacts nothing.
- **Customer-side certification commands (`traigent.certification`, `traigent certify keygen|pin|enroll|bind|abandon`).** Opt-in. The evidence file and the signing key stay on your machine (owner-only permissions); only closed identifiers, references and digests are sent to the backend. Pins come from a file you provision yourself, never from the backend call being verified. A run captures its evidence when you pass a snapshot store in `ExecutionOptions.snapshot_store`.
- **More snapshot storage backends.** `traigent.snapshot.backends` adds `GCSStore`, `AzureBlobStore` and `GitHubStore` next to `LocalDirStore` and `S3Store`, with optional extras for each cloud SDK, and a bounded read of the uncommitted-diff file. Plain `http://` endpoints are refused by default. See `docs/user-guide/execution-snapshot.md`.
- **Explicit budget allowances for unpriced calls.** `ExecutionBudget(max_budget_debit_usd=...)` and `reserve_debit(...)` refuse a call before it is placed when its allowance is not funded. They bound allocation debits, not the provider's actual charge; unknown actual cost stays unknown. See `docs/guides/execution-budget.md`.
- **Onboarding failure checks.** A `metric_functions` key that is a near miss for an objective name now warns that the scorer is being ignored. A scorer with a required parameter outside the recognised names raises a `ValidationError` for objective metrics (a warning otherwise) before any model call. When every trial fails with connection errors, the warning points to `TRAIGENT_MOCK_LLM=true` and the offline quickstart.
- **Agent decision tools on the analytics MCP server.** `agent_decision_ensure`, `agent_decision_latest` and `agent_decision_answer` let a coding agent ask whether Traigent has a question about an agent, show the fixed question and options to the human in the host's own question UI, and post exactly the human's choice. Inputs are ids and closed enums only; backend errors map to the contract's closed reasons. A YES means prepare the baseline evaluation; it never authorises spend.

### Security

- **Credentials are sent per request, not as session defaults (#2716).** Backend pool sessions no longer carry credential defaults.
- **Cached ID tokens are bounded by the token's own expiry and fail closed on stale entries;** one-time codes are normalised before replay tracking and verification.
- **Raised minimum versions of dependencies with published advisories:** `filelock>=4.2.1`, plus `nltk>=3.10.4`, `langgraph>=1.2.14` and `opentelemetry-api>=1.45.1` in the optional extras, and `setuptools>=84.1.0` for builds.
- **Draft evaluation files written by the MCP server are created owner-only (mode 0600).**
- **Explicit opt-in for a private self-hosted backend (`TRAIGENT_ALLOW_PRIVATE_BACKEND=1`).** Private and loopback backend URLs are still refused by default. With the opt-in set, they are allowed only when the URL's scheme, host and port match `TRAIGENT_BACKEND_URL`. HTTPS, metadata and link-local blocking, redirect refusal and DNS-failure refusal are unchanged. The opt-in is documented in `docs/features/safety-gates.md`.

### Fixed

- **Interrupts are no longer swallowed.** `Ctrl+C` and `SystemExit` raised in a progress callback, your agent function or an evaluator now reach the caller of `optimize()`; permits held by parallel trials are released first.
- **Portal experiment links now open in the right workspace.** `build_experiment_url` adds the `projectId` query parameter the portal reads (alongside `project_id`), and `build_agent_url` builds project-qualified agent links.
- **Built-in exact-match accuracy is computed and uploaded only when `accuracy` is a configured metric (#2767).** Before, every example with an expected output got an exact-match `accuracy`, so a run whose objectives were something else uploaded a fake `0.0` accuracy. Now the SDK skips it and logs one info line per evaluator. An `accuracy` you supply yourself (a metric function or a returned metrics mapping) is kept, a measured `0.0` stays `0.0`, and accuracy that nothing measured (no rows, no expected outputs, a resumed row with no stored accuracy) is `None` instead of `0.0` or a success-derived `1.0`. Each row has at most one accuracy value, and the trial accuracy, its `score` alias, the uploaded payload and the per-example summary all use those same values and the same mean. A row's value is: an accuracy you supply (a metric function or a returned mapping), even without an expected output or on a failed attempt, which overrides exact match; otherwise, when `accuracy` is a configured metric and the row has an expected output, exact match 1 or 0 on a new row (a failed attempt or a missing output counts as 0), or the stored accuracy of a reused row, which is never re-scored; otherwise no value. The trial accuracy is the mean over rows that have a value and is absent when none do.
- **The end-of-run cost warning tells partial from missing cost measurement (#2766).** `COST_UNMEASURED_TRIALS_RAN` and the default-stop message now say "cost could not be measured on M of N examples" (with the `traigent.with_usage(value, total_cost=0)` hint for examples that make no model call) when only some examples lack a measured cost, and "cost could not be measured on any of those examples" when none has one. They describe cost measurement only and make no claim about whether usage was captured. When the example counts are not available they say only that the cost could not be measured. The counts cover every example attempt in the unmeasured trials, not the shortened id list. Warning codes, budget enforcement and known-spend floors are unchanged.
- **Cloud-brain runs now execute the runtime `custom_evaluator` override.** `optimize(custom_evaluator=...)` was ignored on the cloud path (it ran the decorator's evaluator while the evaluator fingerprint named the override). The effective custom evaluator is now resolved once per `optimize()` entry and used for both execution and identity on every path. The session-create body also gains an optional `evaluator_code_digest` (an `ecd1` digest of the user-code scorer that actually runs) in the typed identity-v2 shape; it is never sent next to an evaluator id, in privacy mode or in content-less mode. Legacy fp1 output is unchanged.
- **Evaluator `target_filters` is a closed, typed contract.** `EvaluationClient.create_evaluator` and `update_evaluator` now validate `target_filters` client-side against the schema (`environment`, `release`, `name`, `tags`: each a list of 1-20 unique strings; unknown keys and the old string form are rejected without echoing values) and send the schema's wire format. A typed `traigent.evaluation.TargetFilters` is exported; plain dicts of the same shape still work. On update, omitting `target_filters` or passing `None` leaves the filters unchanged, and `{}` clears them. Only meaningful for `observability_trace` evaluators.
- **`traigent hooks uninstall` now removes Traigent's pre-commit hook and restores the customer's `pre-commit` (#2707).** Uninstall recognised only the pre-push marker, so the pre-commit hook was never removed and its `.backup` was never restored.
- **Repeated `traigent hooks install --force` no longer overwrites the customer's hook backup (#2707).** A Traigent hook is replaced without a backup; a foreign hook is backed up only when no `.backup` exists, and the install fails closed (files untouched) when one does. `uninstall` no longer restores a backup that holds a Traigent hook; it removes that backup instead. Install and uninstall share one hooks lock, and both refuse a hook that is a symbolic link before touching anything.
- **Trial error text and three metadata maps now cross to the backend as closed codes and allowlisted keys (#2241).** `error_message` on trial submission and config-run status is reduced to one fixed code (for example `trial_failed` or `no_examples_succeeded`); the full text stays on the local result. `metadata.agent_configuration`, `metadata.surrogate_evaluator` and `summary_stats.metadata` are rebuilt from a key allowlist, so unlisted keys and judge prompts no longer leave the SDK.
- **TVL derived constraints are documented as per-trial only; the loader warns when a spec relies on `environment.context` (#1618).** `load_tvl_spec` emits one value-free warning naming the derived constraint ids; `docs/tvl/CONSTRAINT_EXPRESSIONS.md` states the rule.
- **Keyless quickstart is labelled a plumbing check, with no fake winner (#1690).** `traigent quickstart` now ends with a message saying the run used a mock LLM and simulated scores, is not a model comparison, and found no best configuration; the `best config ... scored 0.850` line is gone. Achievements stay blocked in mock runs.
- **Run-group table across runs (#1711, slice 1).** `client.experiment_groups.table(group_id, project_id)`
  returns one `RunGroupTable` of every configuration-run in a run group: run id, run name,
  config, metrics, cost, status and `created_at`. An unmeasured cost is `None` (with
  `cost_unmeasured`), never `0`. `to_dataframe()` needs the
  optional pandas extra. Also fixes the group list/configuration-runs reads to send
  `per_page` and read nested `pagination` (they were ignored before). See `docs/user-guide/run_group_table.md`.
- **Anthropic key probe uses a current Claude id (#2651).** `validate_providers` probes with `claude-haiku-5-5` (was `claude-haiku-4-5-20251001`); the known-models list carries the Claude 5.5 ids and no retired `claude-3*` ids.
- **Dev tooling now agrees with CI (#2469).** `release-review.yml` formats with
  `ruff format --check` (as the required PR gate does) instead of black; the `dev`
  extra exact-pins `isort==9.0.1` and `mypy==2.3.1` (the versions in
  `.pre-commit-config.yaml` and `uv.lock`); `scripts/local_gate.sh` tests generated
  schema types against the commit in `scripts/ci/schema-pin.txt` (exporting it from
  the sibling checkout when that is at another commit, failing closed when the pin
  is unreadable or absent).
- **BREAKING (packaging): the SDK no longer bundles `traigent/skills` (#1609).**
  The folder and its package-data entry are removed; the skills live only in
  `Traigent/traigent-skills` (`npx skills add Traigent/traigent-skills`, which
  `traigent onboard` already runs). The runtime message that pointed at the bundled
  folder now points to installing `traigent-skills`. The bundle-only content guards
  (lifecycle-vocabulary lint, decorator-skill snippet test, MLflow skill example
  check) go with it; the tracker no-local-default check stays.
- **Nous provider auth flow is marked UNVERIFIED (#2067).** The six "confirm
  before merge" OWNER markers are now explicit UNVERIFIED notes (token endpoint,
  `auth.json` schema, refresh request shape, base URL, model-id form), the
  provider logs one value-free warning at first use, and
  `docs/guides/nous-provider.md` states the flow was not checked against the live
  service.
- **`generate-config -o tvl` structural constraints now load (#2647).** The
  generator's known constraint shapes (`require(...)`, `implies(...)`,
  `lambda config: ...`) are translated to the `expr` / `when`-`then` forms the
  SDK's own `load_tvl_spec` accepts. A shape outside that grammar is skipped
  with a value-free warning naming only the constraint id, instead of being
  written as an unloadable `code` entry.

### Changed

- **A closed backend refusal of session creation stops the run.** When the backend refuses session creation with a closed refusal code, the SDK raises `SessionBackendRefusedError` (carrying only the HTTP status and the closed code) and does not continue with a local session. It is not reported as a connectivity problem.
- **Retired OpenAI models are rejected.** The models OpenAI retired on 2026-10-23 (the `gpt-3.5-turbo` family, `gpt-4`, `gpt-4-turbo`, `gpt-4o-2024-05-13`, `o1`, `o1-pro`, `o3-mini`, `o4-mini` and `gpt-4.1-nano`) are now refused by model validation and removed from the bundled model lists and examples. `gpt-4o`, `gpt-4o-mini`, `gpt-4.1` and `gpt-4.1-mini` stay valid.
- **Cost reporting for partly measured calls.** The LangChain and PydanticAI integrations report a cost lower bound with `cost_unmeasured` instead of a `$0` total when only part of a call is priced. Bundled first-party prices now cover Claude 5.5 and Fable 5.1 models.
- **Latency is recorded without mutating provider responses.** The LiteLLM integration no longer attaches timing to pydantic response objects; it keeps it in a side record.
- **Breaking: Python 3.11 is no longer supported; the SDK requires Python >=3.12 (numpy>=2.5.3 security fix).** `numpy>=2.5.3` now applies on every supported Python.
- **Honest run cost totals; unmeasured-cost floor in its own field (#2688).** When
  any trial's cost is unmeasured, `OptimizationResult.total_cost` and
  `metrics["total_cost"]` are now unknown (`None` / absent) instead of a partial
  sum; `metrics["cost_floor_usd"]` (known costs plus the floors of unmeasured
  trials) and `metrics["cost_unmeasured_trials"]` report the exact lower bound
  and count. Unmeasured trials are submitted with `cost_unmeasured = 1.0` and
  their floor as top-level `cost_floor_usd` in the results body; budget-armed
  sessions additionally keep `metrics.cost = floor` as a temporary bridge until
  the backend reads `cost_floor_usd`; other sessions send no `metrics.cost`.
  `SimpleScoringEvaluator`
  no longer hands placeholder `$0` costs (unmeasured or unpriced usage) to the
  scoring function, progress callback or trial metrics.

### Added

- **Execution snapshots you store yourself (`traigent.snapshot`).** `build_execution_snapshot` captures the dataset rows, configuration, agent and evaluator source (and, only with `capture_dirty_diff=True`, your uncommitted git diff) into one `tes1` bundle; `publish_snapshot`, `verify_snapshot` and `load_snapshot` write it to and check it in storage you own (`LocalDirStore`; `S3Store` via `pip install "traigent[snapshot-s3]"`; `GCSStore` via `traigent[snapshot-gcs]`; `AzureBlobStore` via `traigent[snapshot-azure]`; or `GitHubStore`, which uses a private repository and an existing branch, never overwrites, caps parts at 50 MiB, honours GitHub rate limits and sends the token only to the API host). Reading an opt-in dirty diff is streamed and stopped at the 10 MiB cap. S3-compatible endpoints are supported only if they pass the one-time conditional-write probe. Stores use atomic create-if-absent, remote endpoints must be HTTPS, errors carry no provider text or content, and nothing contacts Traigent. A v1 snapshot is an unbound client declaration, not proof of what ran. See `docs/user-guide/execution-snapshot.md`.
- **Per-call vendor retry, fault-injection hook, strict retry settings.**
  With `TRAIGENT_VENDOR_MAX_RETRIES` > 0 the LiteLLM interceptor retries the
  same provider call on 429/503 (retry_after, else exponential backoff), instead
  of only moving on to the next configuration. Each trial reports
  `vendor_call_attempts`, `vendor_call_retries` and per-attempt records
  (failed attempts have unknown usage, not zero) in `TrialResult.metadata`,
  totalled on `OptimizationResult.metadata`. New test-only
  `traigent.testing.inject_vendor_failures(count, kind, per_call)` makes calls
  fail on purpose (refused in production). Both retry env vars are now parsed
  strictly: a malformed value raises `ConfigurationError` at run start instead
  of silently disabling retries.
- **`compare()` evaluates fixed configs as one experiment (#1952).** `OptimizedFunction.compare(configs, eval_dataset=None, repeats=1)` (and `compare_async`) calls the evaluator `optimize()` builds directly (no orchestrator, backend session, trial submission or `save_to` persistence) for each fully specified config on the same examples, and returns one `ComparisonResult` with per-config mean/spread, per-config cost (unmeasured cost is `None` plus a `cost_lower_bound`, never `0.0`), and a holdout check against the tuning dataset. Configs outside the declared space raise a value-free `ValueError`; cost estimate/approval, cumulative cost limit, strict cost tracking, CI approval, timeout, `max_total_examples` and a shared `ExecutionBudget` apply as in `optimize()` (a reached limit returns a partial result with `stop_reason`); the winner follows the objective's declared orientation; the wrapper's applied config and history are unchanged. See `docs/user-guide/compare_configs.md`.
- **`optimize(resume_from=...)` resumes a local run (#1697).** Pass a prior
  `OptimizationResult`, or a result saved with `PersistenceManager.save_result`
  (integrity manifest verified; tampering raises `ValueError`). Trials whose
  dataset, scorer, agent and configuration-space `fp1` fingerprints all match
  and that completed with a measured or unknown cost are reused, count toward
  `max_trials`, and are not charged to the new run's cost limit; in-flight
  trials are never reused or retried. Cloud and hybrid runs raise `ValueError`.
  See `docs/features/resume-from.md`.
- **`resume_from` reuses completed examples of partial trials (#2541, #1697).**
  A prior trial that finished only some examples is re-run for the same config
  with the completed examples (matching example id, input and expected output)
  reused and only the missing ones evaluated, aggregated as one trial. Reused
  examples are not charged again to the cost limit, stay in totals, keep unknown
  cost unknown, and use none of `max_total_examples`. Results without
  per-example data fall back to trial-level reuse. `optimize(eval_dataset=...)` evaluates a per-call dataset (#2541);
  the decorator's dataset is used when it is omitted.

### Removed

- **Migration: `auto_optimize`, `trigger`, `batch_size` and `parallel_trials` are removed (#1370 item 10).** They were hard-removed earlier and still raise `TypeError`, but the refusal says only "use supported arguments such as `parallel_config` or `ExecutionOptions`". Use instead: `auto_optimize` → nothing; calling a decorated function only runs its body, so call `.optimize()` or `.optimize_sync()` on it to optimize. `trigger` → call `.optimize()` or `.optimize_sync()` explicitly. `batch_size` → `parallel_config={"example_concurrency": N}`. `parallel_trials` → `parallel_config={"trial_concurrency": N}`.
- **BREAKING: `strategy=` is removed from `@optimize`, `.optimize()`, `.optimize_sync()` and `OptimizedFunction(...)` (#1370 item 9).** It was the deprecated alias for `algorithm=`. Passing any non-`None` value raises `TypeError` naming `algorithm=<optimizer>`; use `algorithm=` to select the optimizer. A `None` value is treated as not passed. `strategy_params=` is a separate, already-refused parameter and is unchanged.
- **BREAKING: the `budget_limit`, `budget_metric` and `budget_include_pruned` aliases now name their replacement when refused (#1370 item 9).** They were removed in 0.13.0 and still raised `TypeError`, but with a generic "unknown keyword" message on the decorator path. They now raise `budget_limit parameter was removed in 0.13.0. Use cost_limit=<USD> ... or metric_limit=<value> with metric_name=<name> instead.` (the same message on `.optimize()`). Use `cost_limit` for hard USD spend control, `metric_limit` and `metric_name` for other cumulative metrics, and `metric_include_pruned` for pruned-trial accounting.
- **`mock` and `mock_mode_config` are refused with a removal message (#1370 item 6).** They were already rejected by the removal guard; this entry records the public removal. The replacement for test code is `traigent.testing.enable_mock_mode_for_quickstart()`.

## [0.31.1] - 2026-10-24

### Fixed

- **`traigent certify verify` works on a plain `pip install traigent`: the SDK now declares `traigent-schema==7.0.0` and is aligned with that release.** The published wheel declared no schema dependency, so a clean install had either no verifier or whichever `traigent-schema` happened to be present; with PyPI 7.0.0 it refused the repo's agent-quality fixtures with `NON_CLAIM_SET_MISMATCH` because the non-claim catalog wording changed ("measured" -> "reported by the customer"). The internal pin (`scripts/ci/schema-pin.txt`, the pr-gate schema-types checkout, the certify disposition records) moves to the v7.0.0 commit `7104839`, the agent-quality fixtures are regenerated from the Schema builders, and the previous bundle is kept as a negative fixture that must still be refused. Bundles issued against the old wording are not accepted; they must be re-issued. The economics contract fingerprint is unchanged (recomputed).

## [0.31.0] - 2026-10-22

### Changed

- **Finalize propagates ownership/auth errors (#2510).** HTTP 401/403 from the
  session finalize call now raise `CloudServiceError` instead of being swallowed
  as "endpoint unavailable"; only an unavailable endpoint or transport failure
  falls back to backend auto-finalization.
- **Safety compliance target is documented as derived (#2204).** The required
  compliance rate stays derived from a constraint's operator and value
  (`above(x)` needs `x`, `below(x)` needs `1 - x`); explained in
  `docs/features/safety-compliance-target.md`, with a regression test that
  `above()` and `below()` at the same threshold derive different rates.
- **Mock-provenance metadata is documented and guarded (#2493).** Results keep
  the `mock_llm_run` / `mock_llm_mixed` metadata keys; they are described in
  `docs/user-guide/cost_capture.md` and the `traigent-analyze-results` skill, and
  tests show they survive save and load while a legacy result without them is
  reported as unknown, not as a real run.
- **No-model-call examples point at `with_usage(total_cost=0)` (#2449).** The
  unmeasured-cost error and warning now say plainly that a path making no model
  calls should wrap its return value in `traigent.with_usage(value,
  total_cost=0)` to record a measured $0; unknown stays the default. Documented in
  `docs/guides/execution-budget.md`, with a test that a wrapped no-call example
  counts as measured $0 and an unwrapped one stays unknown.

- **User-cancelled runs are now clearly labelled (#2666).** `optimize()` still
  returns the partial result after a Ctrl+C (the caller owns the exit code),
  with `status` CANCELLED and `stop_reason` `user_cancelled`. It now logs one
  warning with counts only (N of M trials finished, result is partial), and
  `traigent results list` has a Status column. Results saved before this
  change show `unknown`. Progress, summary and logging callbacks and the CLI
  summary now say "CANCELLED BY USER" and that results are partial, instead of
  "timeout reached" or "complete".

- **`traigent hooks validate --exit-code` fails on an empty explicit target
  (#2639).** When a target path is given explicitly and contains no
  `@traigent.optimize` functions, the command now exits non-zero; pass
  `--allow-empty` to keep exit 0. With no path (default `.`, as the installed
  pre-push hook runs it) behaviour is unchanged. Without `--exit-code`
  nothing changes.
- **Partially acknowledged runs now report `local_fallback` (#2027).** When the
  backend acknowledges only some of a run's trials, `result_source` /
  `source` is `local_fallback` instead of `cloud_brain`, because the run was
  not fully cloud-confirmed.
- **A run where every trial failed now ends `FAILED` with
  `ALL_TRIALS_FAILED` (#2477),** regardless of the stop reason, including
  `cost_limit` and `execution_budget` stops. The `stop_reason` value itself is
  unchanged.
- **Mock mode no longer skips the cost preflights (#2681).** The pre-run cost
  approval and the model-price coverage preflight now run under plain
  `TRAIGENT_MOCK_LLM`, unless `TRAIGENT_COST_PREFLIGHT_MOCK_EXEMPT=true` is set
  (honored only in mock mode outside production). Fully mocked tests and keyless
  walkthroughs that relied on the skip must set the exemption.
- **BREAKING: non-string hybrid example ids are refused (#2575).** When the
  id a row resolves to (`example_id`, else `input_id`) is not a string (an
  int, float, bool, list or dict), the trial now fails with a
  `ValidationError` naming the position, the field and its type. The hybrid
  protocol defines these ids as strings echoed exactly; a dataset with unique
  int ids that ran before must convert them to strings. A falsy non-string
  `example_id` or `input_id` (`0`, `False`) is refused too; it used to be
  replaced by the `input_id` or the fallback id.

- **BREAKING: a run with `cost` as an objective now refuses to record an unpriced
  call as $0 (#2517).** Strict cost accounting is on by default, so such a run
  raises `OptimizationError` (with `CostTrackingRequiredError` as its
  `__cause__`) instead of ranking the unpriced model cheapest. Remedy: report usage with `traigent.with_usage(...)`, or give
  per-token prices through `TRAIGENT_CUSTOM_MODEL_PRICING_JSON` /
  `TRAIGENT_CUSTOM_MODEL_PRICING_FILE`; set
  `TRAIGENT_STRICT_COST_ACCOUNTING=false` only to turn the error into a warning:
  the unpriced call stays flagged `cost_unmeasured` and is never recorded as $0.
  A trial whose cost is only partly measured (some example reported no usage,
  or a call inside one example reported none) stops the run the same way, and
  the error names up to 5 such examples. A failed example with no cost
  telemetry counts as unmeasured too, unless it reports a cost (`0` included)
  or `provider_attempts: 0`. Fix it
  by wrapping a path that makes no model call in
  `traigent.with_usage(value, total_cost=0)`, adding a price for an unpriced
  model (`TRAIGENT_CUSTOM_MODEL_PRICING_JSON` / `_FILE`), or setting
  `TRAIGENT_STRICT_COST_ACCOUNTING=false`. Without a cost objective and without
  an explicit cost limit the run continues with a warning; an explicit cost
  limit fails closed the same way, because it cannot bound an unknown spend.
  Spend that was reported for a trial flagged `cost_unmeasured` (its
  `cost_lower_bound`) is charged to `cost_limit`, `ExecutionBudget` and the
  cost enforcer as a minimum; the trial keeps its `cost_unmeasured` flag and its
  objective value is unchanged.

### Fixed

- **Example models that litellm now lists with shutdown dates are replaced, and OpenRouter prices no longer depend on litellm bundling them.** `gemini-3.7-flash` is dropped from the providers manifest and walkthroughs 07 and the optimize-and-observe demo (`gemini-3.8-flash` remains); the `model` range preset uses `gpt-5-nano` instead of `gpt-5.4-nano`; commented `claude-sonnet-4-5` ids are removed or point to `claude-sonnet-4-6`; `gpt-5.1` is removed from walkthrough 09. litellm 1.103.7 ships no `openrouter/*` prices, so the SDK now bundles a snapshot of litellm 1.103.4's OpenRouter entries and uses it only for keys litellm lacks. These rates are frozen and can be stale; a model reports estimation method `sdk_snapshot` when the matched candidate was supplied by the SDK snapshot and the rate pair litellm returned equals the snapshot's recorded pair (otherwise `litellm`). Run pricing provenance adds `sdk_snapshot_version` and `sdk_snapshot_models`, the number of snapshot-supplied entries whose installed cost fields are unchanged; it is not a count of models used and not a guarantee about cached lookups.
- **Pre-run cost estimate samples the dataset and shows its assumptions
  (#2498).** Input tokens per example are now estimated from the first 20
  dataset examples (~4 ASCII chars/token, 1 token per non-ASCII char), plus a
  200-token prompt-template allowance (minimum 256), so short inputs can
  estimate below the old 2000-token default; a configured `max_tokens` in the config space is
  the output cap; backend overrides still win and the 1.2x buffer is kept. The
  cost-approval refusal lists model(s), example count, token estimates, source
  and buffer, and states that real billing may differ and the runtime cost
  limit still applies. No example text appears in the message.

- **Provider-billed cost is no longer replaced by the plausibility floor (#2505).**
  A cost read from the provider's own response (`usage.cost`, e.g. OpenRouter's
  billed charge) is tagged `provider_billed` and skips the 50%-of-table-price
  floor, so a cheaper upstream route is recorded as billed instead of at a stale
  table price. Self-reported costs (`with_usage()`, injected `__traigent_meta__`,
  raw paths) and any untagged cost keep the floor and its warning. Each cost now
  carries a source (`provider_billed`, `self_reported`, `table`); the trial's
  `summary_stats["metadata"]["cost_source"]` holds it (or `mixed`) and the
  numeric measure `cost_provider_billed_fraction` gives the billed share.

- **Model defaults no longer point at retiring models (#2650).** The `model`
  range preset drops `gpt-4.1-mini`/`gpt-4.1-nano` for `gpt-5.4-mini`/
  `gpt-5.4-nano`; the OpenAI executor's model allow-list is now derived from the
  SDK's known-models table (case-insensitive, retired families still rejected);
  and `Choices.model()` raises `ValueError` for a provider with no defaults
  instead of silently returning an OpenAI model. `DEFAULT_MODEL` is unchanged.

- **Revived traces keep their content policy and clearing markers (#2604).**
  A late update to an evicted trace now resolves its content mode from the
  trace's own tombstone (a malformed one fails closed to `metadata`), so a
  trace set to `metadata` never sends content under a looser client `record`
  policy. The tombstone also keeps per-field "content was delivered" flags, so
  an `end_trace`/`record_observation` that withholds content sends the clearing
  marker as it would for a live trace. Only the last 4096 evictions are
  remembered: an update to a trace evicted longer ago raises `Unknown
  trace_id`; set a longer `trace_state_grace_seconds` if late updates are
  expected.
- **Ended, delivered traces are evicted from the observability client (#2604).**
  `ObservabilityClient` no longer keeps every trace it ever started. A trace
  that has ended and whose latest snapshot the backend accepted is dropped from
  memory after a grace window (`trace_state_grace_seconds`, default 300 s).
  Traces that are still running, queued, in flight or failed stay for retry.
  Restarting an evicted trace id starts a fresh snapshot.
  Eviction depends on a per-item settled mark kept until the trace is evicted
  (not a bounded delivery cache), and a later update to an evicted trace id
  (`record_observation`, `end_trace`) starts a fresh snapshot instead of raising;
  only ids the client never held still raise `Unknown trace_id`.

- **TVL float ranges that declare `resolution` are now a grid (#1612).** A
  float `range` with a positive `resolution` loads as the discrete values
  `min, min+resolution, ...` (never above `max`); without `resolution` it stays
  continuous (unlike the official TVL default step of 0.001). Grids over 10,000
  points are rejected.
- **TVL registry domains without a `registry_resolver` fail at load on purpose
  (#1616).** The docs now say so: it avoids starting an optimisation with a
  missing setting and differs from the official TVL lazy placeholders.
- **A strict cost-objective run now stops after its first successful trial
  that captured no usage, and keeps its result (#2421).** Previously the run
  billed every trial before raising `UnknownModelError`, and the raise
  discarded the result. The run now stops with `stop_reason="no_usage_captured"`
  (scheduling of new trials stops; trials already in flight may finish), and
  the `UnknownModelError` carries the finished trials as `err.result`. Mock
  LLM mode and `TRAIGENT_STRICT_COST_ACCOUNTING=false` keep the warning
  behaviour; failed trials never trigger the stop.
- **Mock mode now blocks real requests to known LLM provider hosts (#2418).**
  Raw `openai` / `anthropic` clients inside an optimised function, and LiteLLM
  calls that supply their own `litellm_logging_obj`, used to reach the real
  provider (billed if a key was set) while `TRAIGENT_MOCK_LLM=true` or
  `enable_mock_mode_for_quickstart()` was on. While mock mode is on, any
  httpx (including `httpx2`), aiohttp or `requests` request to a fixed list of
  provider hosts now raises `MockModeTransportBlockedError` before connecting.
  The error names only the host, never the path, query, headers or body. The
  guard is inert when mock mode is off, and enabling mock mode fails closed if
  it cannot be installed.

- **`auto_override_frameworks=True` was a silent no-op for sync functions on
  0.27.0 and earlier (#2420).** The override gate is a `ContextVar`, and the
  sync evaluator lane ran the function in a worker thread without the caller's
  context, so the patched framework constructor built the hard-coded model for
  every trial while the results table showed distinct configs. The sync lane now
  runs the function inside `copy_context()` of the caller (commit 02413c33,
  first in the v0.28.0 tag). Async functions were never affected. A regression
  test runs `optimize_sync()` on a sync function and asserts each trial's
  constructor values
  (`tests/unit/evaluators/test_sync_auto_override_context_2420.py`).

  | traigent | auto-override (sync fn) |
  |---|---|
  | 0.27.0 and earlier (checked: no context hand-off in the 0.23.0 to 0.27.0 sources) | no-op, silent |
  | next release containing 02413c33 (the v0.28.0 tag does) | applied |

- **A real `publish_best_config()` no longer raises `CloudBestConfigIntegrityError` after the
  Backend has already committed the publish.** The SDK hashed `provenance` and the unfiltered
  `validation` into a best-config `spec_hash`, the Backend (since #819) hashes neither, so every
  publish looked failed while the server had moved the head. `compute_spec_hash` now applies the
  one frozen `traigent.best_config.v1` rule (TraigentSchema `best_config_schema.json`
  `x-traigent-spec-hash`): provenance not covered, claim/result keys removed from `validation`
  recursively, trimmed `config_id`, effective environment always hashed. Publish verification
  hashes the spec the Backend returned, not the request. A repo or cloud-cache manifest written
  with the old rule now fails closed with "written with an older spec_hash rule" (regenerate it
  or refetch); no data is migrated silently.

- **Observability ingest requests now fit the backend's per-request limits
  (#2600).** The transport used to cut requests only by `batch_size` (up to
  10,000) and bytes. The backend accepts at most 100 traces (422 above it) and
  1,000 observations, nested children included (413 above it), so batches
  above either limit failed and were retained and re-sent unchanged on every
  flush. Each request now carries at most 100 traces and 1,000 observations.
  `batch_size` above 100 is still accepted; it sets how many buffered traces
  trigger a background flush, and that flush is sent as several requests. A
  single trace with more than 1,000 observations can never be accepted, so it
  is now dropped locally (`dropped_by_reason["too_many_observations"]`, named
  in `FlushResult.errors`) instead of blocking the traces batched with it.
  These limits apply only to the SDK's own ingest path; a custom `sender=`
  receives batches cut by `batch_size` and `max_batch_bytes` as before.
- **A rejected trace update no longer lets an older snapshot of the same trace
  go out (#2601).** When an update was dropped (`payload_too_large`, not JSON
  serializable, or `too_many_observations`), the older snapshot already queued
  for that trace was still sent, and the backend stored a stale partial trace
  behind a successful flush. That older snapshot is now dropped with the
  update; if it is already being sent it cannot be recalled, but a failed send
  no longer queues it for a retry. The trace id is named in
  `FlushResult.errors` as before.
- **`flush()` / `close()` no longer re-send traces the backend already has
  (#2604).** Every flush re-submitted the latest snapshot of every trace the
  client had started, and each was sent again. A snapshot identical to the one
  last delivered for that trace is now skipped
  (`get_stats()["skipped_unchanged_items"]`); a changed or never-delivered
  trace is sent as before, and so is any trace whose last delivery came back
  with backend warnings. The transport remembers delivered snapshots for the
  most recent `max_queue_size` traces (10,000 by default); beyond that, older
  traces are sent again on the next flush, as before. `FlushResult.items_sent`
  no longer counts skipped repeats. The client still keeps every trace it
  started in memory; that is unchanged.
- **Suppressed observability delivery is now reported (#2602).** With offline
  mode, `TRAIGENT_DISABLE_TELEMETRY`, or no credential, `flush()` and
  `close()` returned `success=True, items_sent=0` and no warning, the same as
  a real delivery. `success` stays `True` so telemetry never breaks the host
  application, but `warnings` now names the cause and says no traces were
  sent.
- **Offline-mode errors from observability control-plane calls name the real
  cause (#2603).** `submit_feedback`, `add_comment` and the `list_*` / `get_*`
  calls said "skipped because TRAIGENT_OFFLINE_MODE=true" even when
  `TRAIGENT_DISABLE_TELEMETRY`, `TRAIGENT_OFFLINE` or
  `ObservabilityConfig(offline_mode=True)` caused it. The message now names
  each offline variable that is set, or the config flag.
- **Dead and non-public links removed from published surfaces (#2598).** The
  PyPI Documentation URL and the docs site's `site_url` pointed at a domain
  that does not resolve; both now use the docs site
  (https://traigent.github.io/Traigent/). The "API keys detected in code"
  warning linked a domain Traigent does not own; it now links the secret
  management guide. The docs nav's dead "JavaScript SDK" entry is removed
  until JS SDK docs are published, and doc links to a dead community forum and to
  repositories the public cannot open were removed. A new offline test fails
  if any of these come back.
- **`Dataset.to_jsonl` keeps an existing file's permission bits when it
  replaces it.** Re-exporting over an owner-only (`0600`) file under a `022`
  umask used to leave it `0644`. A new file still follows the umask, like
  `open(..., "w")`. Owner and group are those of a new file, as before.
- **The outcome-matrix merge warning no longer logs trial ids.** A trial id
  is a free-form string set by whoever built the result and can carry content,
  so the warning now names the trial by its matrix column index.
- **`TraceIngestionResponse(success=True)` without `spans_ingested` is now an
  unconfirmed count, not a confirmed zero**, so `submit_traces` no longer warns
  that every span went missing. Pass `spans_ingested=0` to state zero. The
  two fields are annotated `int | None` / `bool | None` so an omitted value is
  detectable; after construction they are always an `int` and a `bool`.
- **An unmeasured cost is no longer stored, shown or ranked as $0 (#2517, #2518, #2446).**
  When no LLM usage is captured for an example (for example a raw provider
  client the interceptors do not wrap), the local lane used to estimate tokens
  and record `cost: 0.0` as a measurement. The trial now omits `cost` /
  `total_cost`, sets `cost_unmeasured: 1.0`, keeps the estimated tokens
  labelled with `tokens_estimated`, and the results table prints `unmeasured`.
  The Pareto front excludes a trial missing a configured objective and the batch
  composite score no longer rescales over the objectives that remain. A run
  stopped by the SDK default `max_trials` or the unmeasured-cost safety limit
  records and prints why (`metadata["stop_detail"]`).

- **A hybrid service that reports no cost is unmeasured, not $0 (#2517).**
  `TraigentService` no longer sends `cost_usd: 0.0` for an execute handler that
  returned no cost: the per-item field is omitted, and a batch where any handler
  (or a handler that raised) reported none sends `operational_metrics.cost_unmeasured`
  next to the priced lower bound it must still send as `total_cost_usd`.
  `HybridAPIEvaluator` treats that flag, an omitted or negative cost, and a
  failed row with no reported cost as unknown: the trial carries `cost_unmeasured`
  and no cost total, a per-item `metrics.cost_unmeasured` from the service can no
  longer overwrite that verdict, and the optimization logger and outcome matrix
  never write `0.0` for it. A workflow span sends the known spend floor (0.0 when
  none was reported) as `cost_usd`, always with
  `metadata["traigent.cost_unmeasured"] = true` so consumers can tell it apart
  from a measured cost. Run summaries
  (`get_summary()`, `experiment_stats`) withhold `total_cost` when a trial is
  unmeasured and report `cost_unmeasured_trials` / `cost_lower_bound`.

- **`ObservabilityClient` multi-tag trace/session filters no longer return an
  empty page (#2573).** `list_traces` / `iter_traces` / `list_sessions` /
  `iter_sessions` now send a list `tags` filter as repeated keys
  (`tags=vip&tags=beta`) instead of one comma-joined value, which the backend
  read as the single literal tag `"vip,beta"`. A single string is still sent
  as one value.
- **TVL specs with out-of-range chance thresholds or budgets now fail to load
  (#1616).** `load_tvl_spec` raises `TVLValidationError` when a
  `promotion_policy.chance_constraints[].threshold` is outside `[0, 1]`, or when
  `exploration.budgets` has a `max_trials` or `max_wallclock_s` below 1 or not a
  whole number, or a `max_spend_usd` below 0 or NaN. These are the canonical TVL
  bounds. A threshold above 1 used to make the constraint always pass. The same
  check applies to a `promotion_policy` returned by hybrid config-space
  discovery. `max_spend_usd: 0` still loads, as the TVL schema allows, but a run
  that takes its cost limit from the spec still fails the cost-limit check,
  which needs a value above 0.
- **Hybrid API examples no longer share one id (#2575).** `HybridAPIEvaluator`
  numbered the fallback example id from the position inside the batch, so at
  the default `batch_size=1` every example was sent and recorded as `ex_0`, and
  the outcome matrix merged them into one row. The fallback is now
  `ex_<dataset position>`; a string `example_id` (else `input_id`) in the
  inputs still wins. A dataset that fits in one batch sends the same ids as
  before, and the ids the backend stores for hybrid rows are unchanged. A
  hybrid dataset whose ids repeat now fails the trial with a `ValidationError`
  naming the positions, before any request is sent. `build_outcome_matrix`
  logs a warning when one trial repeats an example id instead of merging the
  cells silently. Statistical-significance tests, the best-config margin and
  the semantic-saturation stop condition, which key per-example scores by id,
  also saw only one example per in-batch position (a single example at the
  default `batch_size=1`) when the rows carry no ids; they now see every
  example, so their results for such hybrid runs can change.

### Added

- **`example_timeout` option, decoupled from the run timeout (#2509).** New
  `@optimize(example_timeout=...)` / `ExecutionOptions(example_timeout=...)`
  (positive number of seconds; default 60) sets the per-example limit for the
  local evaluator and custom-evaluator wrapper. Timed-out examples are counted
  per trial (`trial.metadata["timed_out_examples"]`, run total in
  `result.metadata["timed_out_examples"]`), shown in the progress line, and the
  limit is printed in the run banner. A timed-out example is a failed example
  (quality metrics 0.0, no fabricated cost). **Behaviour change:** the run-level
  `optimize(timeout=...)` no longer sets the per-example limit (it used to), and
  custom evaluators now actually enforce the per-example limit.

- **Paid runs check provider keys before cost approval (#1781).** When a cost
  limit is set or cost is approved (mock mode off), the optimizer validates the
  keys of only the providers the run's models use, once, and raises
  `ProviderValidationError` (provider name and error type only, no key
  material) before any trial. Adds an OpenRouter key check and an explicit
  "skipped" status for Bedrock (`ProviderStatus.skipped`). Honours
  `TRAIGENT_SKIP_PROVIDER_VALIDATION`; `validate_providers` stays callable
  standalone.

- **Cached input tokens and cache-hit rate per trial (#2069).** Trial metadata
  now carries `cached_input_tokens` and `cache_hit_rate` (cached / total input
  tokens), and `OptimizationResult.get_summary()` adds a `cache_note` when hit
  rates differ by more than 20 percentage points across trials, since cost
  comparisons may then reflect run order. Both values are `None` (unknown, never
  0) when a provider does not report cache usage. No behaviour change.

- **RAGAS reports row coverage and fails below a minimum scored share (#2677).**
  For each RAGAS metric the trial metrics now carry integer
  `ragas_<name>_rows_scored` and `ragas_<name>_rows_total`. Rows RAGAS leaves
  undefined are no longer dropped silently: if the scored share is below
  `ragas_min_scored_share` (evaluator config key, or
  `configure_ragas_defaults(min_scored_share=...)`; default 0.5, `0.0`
  disables) the trial fails with a counts-only error. Agent-failed rows still
  count as 0.0 and as scored. The metric value itself is unchanged: rows RAGAS
  leaves undefined are excluded from the mean, not counted as zero. Existing
  runs where fewer than half the rows were scored will now fail instead of
  reporting a partial mean.
- **New stop reason `safety_constraint_insufficient_evidence` (#2481).** A run
  halts with it when a safety constraint is neither proven nor violated for
  lack of enough evidence. `OptimizationResult.stop_reason` can now carry this
  value; code that switches on stop reasons should handle it.
- **Failed custom-evaluator rows are now visible (#2422).** When a
  `custom_evaluator` raises on some but not all rows of a trial, the trial
  metadata records `custom_evaluator_failed_rows` and
  `custom_evaluator_total_rows`, and `result.warning_codes` contains
  `CUSTOM_EVALUATOR_ROWS_FAILED` (per-trial counts in
  `result.metadata["session_summary"]["custom_evaluator_failed_rows_by_trial"]`).
  Counts only. Scoring is unchanged: a raising row still scores 0.0 on quality
  metrics.
- **`TraceRecord` and `SessionRecord` expose `tenant_id` and `project_id`
  (#2605).** Both are optional and filled from the backend's trace and session
  read responses, so a caller can confirm which project its traces landed in
  when the scope was resolved from the API key. They are `None` when the
  response does not carry them.
- **Export a run's failing examples as a regression dataset.**
  `OptimizationResult.failing_examples(threshold=0.5, mode="all_configs")`
  returns the ids of examples that failed in every trial (or, with
  `mode="best_config"`, in every trial of the winning configuration), read from
  the per-example outcome matrix without re-running anything; the selector is
  `traigent.utils.outcome_matrix.select_failing_example_ids`.
  `traigent results export-failures RUN --dataset PATH --out PATH` joins each
  id to the one dataset row whose input and expected_output equal what the run
  recorded for that id (never by guessing the evaluator's id scheme; both are
  compared in the redacted form the run stores, so export with the SDK version
  that ran the optimization), and
  writes the rows as JSONL that `Dataset.from_jsonl` reads back. It writes
  nothing if any id has no recorded input, matches no row, or matches more than
  one. Exported rows without a `metadata.example_id` gain their source id
  (`example_<index>`) so the subset's ids stay unique. `RUN` is a saved result
  name; logger run directories (which record no example inputs) and `local:`
  sessions are refused. New helpers: `Dataset.to_jsonl()` (atomic, refuses
  values JSON would alter) and
  `traigent.utils.regression_dataset.select_examples_by_id(dataset, ids, run)`.
  Nothing is sent over the network.
- **Trace search filters: `model`, `tags`, `outcome_kind`, `has_outcome` (#2564).**
  `BackendAnalyticsClient.search_observability_traces` and the
  `observability_search_traces` MCP tool accept them and validate them before
  any request: tags are exact, sent as repeated `tags` keys and must all match;
  `outcome_kind` is one of the backend's outcome kinds; `has_outcome=False` is
  sent explicitly. Free-text `search`, `user_id` and `session_id` remain
  deliberately unsupported to keep the reader content-free.
- **`ProjectUsageExperimentDTO`: optional `priced_configuration_runs` /
  `unpriced_configuration_runs`.** Both default to `None` and are read from the
  matching keys when present, so clients can tell an unmeasured cost (priced 0,
  unpriced > 0) from a real zero.
- **`traigent.observability.otel`: OpenTelemetry-based observability (extra `observability`).**
  `init` / `instrument` / `observe` / `attributes` / `flush` / `shutdown` /
  `stats`, a bounded best-effort span processor, an OTLP/HTTP exporter (official
  protobuf encoders, retry only on 429/502/503/504 and network errors), an
  egress-authoritative content policy built on a typed allowlist, parent-based
  head sampling with shared vectors, an exposure gate for third-party
  instrumentors, and automatic stamping of active optimization-trial ids on
  every span. The legacy client API is unchanged. See
  `docs/observability/otel.md`.
- **`publish_best_config()` refuses to overwrite an agent head that moved during the run.**
  When the backend discloses the agent a session is bound to, the SDK reads that
  agent's head generation once, when the optimization step starts, and sends it
  with the promoting publish. If another writer advanced the head in the
  meantime the backend answers 409 and the SDK raises the new
  `CloudBestConfigStaleHeadError` (a `CloudPublishUnavailable` subclass, reason
  `stale_head_generation`) carrying `expected_generation`, `current_generation`,
  `agent_id`, `environment` and the refused `best_config`. The published head is
  left untouched and the run's `OptimizationResult` stays available to publish
  again deliberately. Runs against a backend that reports no generation (older
  backend, offline run, no bound agent) publish exactly as before.

### Security

- **Saved optimization results are integrity-checked at load (#1961).**
  `PersistenceManager.save_result` now writes `integrity.sha256.json` with
  sha256 digests of `metadata.json` and `trials.json.gz`; `load_result`
  verifies them and raises a value-free `ValueError` on a mismatch, a missing
  listed file or an unreadable manifest. Results saved before this change have
  no manifest and load with one warning. `load_result` also raises
  `ValueError` when `best_config` lies outside the saved configuration space.
  This detects corruption and casual edits only; it is not tamper-proof,
  since anyone who can rewrite the files can rewrite the manifest too.
  The membership check judges the `best_config` actually returned (a
  disagreeing outer copy raises), reads a plain list as a set of choices (not
  an interval), and rejects a value of the wrong type against numeric bounds;
  two-number tuple ranges are now saved as `{"low", "high"}` in the curated
  `configuration_space`.
- **Old `traigent-tracing` add-ons are ignored (#1894).** An installed
  `traigent-tracing` older than 0.1.1 (or with an unreadable version) lacks the
  span-attribute scrubbers, so the SDK now logs one warning and uses the
  built-in scrubbed tracing instead. The add-on is bumped to 0.1.1.

### Removed

- **BREAKING: `outputs_sample` removed from `InteractiveOptimizer.report_results`
  and the trial-result payload (#2239).** Model outputs are customer content and
  are never sent to the backend. Passing `outputs_sample=` now raises
  `TypeError`, and `error_message`/`metadata` on `report_results` and
  `submit_trial_result` are now keyword-only so a legacy positional
  `outputs_sample` cannot be silently rebound; drop the argument. The SDK no longer puts `outputs_sample` on
  the wire.

- **Candidate runs (`optimize(apply=False)`) are temporarily withdrawn.** Their
  config isolation was not provably consistent under concurrent config
  changes. `apply=False` now raises `ConfigurationError` immediately in every
  entry point that accepts it -- `optimize()`, `optimize_sync()` (checked
  before creating any event loop, coroutine or thread, not deferred to the
  underlying `optimize()` call), and `optimize_with_guidance()` (checked
  before resolving `rewrite_llm`, loading the dataset, or touching any
  dataset override) -- with: "optimize(apply=False) (candidate runs) is
  temporarily unavailable; it will return in a future release. Use
  apply=True (the default)." The `apply` parameter remains in the signature
  and `apply=True` (the default) is unaffected.
- **BREAKING: the inert `mock_mode_config` and `mock` (`MockModeOptions`) parameters
  are removed** (Traigent#1370 Item 6). Both were accepted and ignored since the
  mock-mode retirement. Passing either to `@traigent.optimize`, runtime
  `.optimize()`, `OptimizedFunction(...)` or `validate_optimize_parameters()` now
  raises an error naming the removed parameter (even when the value is `None` or
  `TRAIGENT_DISABLED` is set), and `traigent validate-config` reports a top-level
  `mock_mode_config` / `mock` key as a failure. `MockModeOptions` is no longer
  exported. Mock LLM behaviour is unchanged: use
  `traigent.testing.enable_mock_mode_for_quickstart()` (or the `TRAIGENT_MOCK_LLM`
  env var) instead.
- **BREAKING: `OptimizedFunction(...)` rejects `use_cloud_service` and the singular
  `framework_target`.** Presence alone raises (even `False` / `None`), instead of
  being absorbed. Migration: drop `use_cloud_service` (it had no effect); use
  `framework_targets` in place of `framework_target`.
- **BREAKING: optimizer constructors and `get_optimizer(...)` reject `mock` and
  `mock_mode_config`.** `get_optimizer` wraps the constructor `TypeError` in
  `OptimizationError`; `validate_optimize_parameters()` raises `ValidationError`.
- **BREAKING: evaluators reject `mock` and `mock_mode_config`.** `LocalEvaluator(...)`
  (and every `BaseEvaluator` subclass) now raises `TypeError` for either name,
  even when the value is `None`, instead of storing it in `evaluator.config`.

## [0.30.0] - 2026-09-26

### Added

- **Raw OpenAI SDK calls are cost-captured (#2441, #2442).** With the OpenAI
  override active (`enable_openai_optimization()` or
  `framework_targets=["openai.OpenAI", "openai.AsyncOpenAI"]`), every
  non-streaming `chat.completions.create` / `completions.create` response that
  carries `usage` is charged to the running example, sync and async, including
  every call of a multi-call agent. Streaming calls and responses without
  `usage` are reported as unmeasured. See `docs/user-guide/cost_capture.md`.
- **`COST_OBJECTIVE_PARTIAL_USAGE_CAPTURED` and
  `COST_UNMEASURED_TRIAL_LIMIT_REACHED` warning codes (#2441, #2442).** The
  first marks a cost-objective run where only some trials captured usage. The
  second marks a run stopped by the unmeasured-cost trial limit and carries a
  message naming the ways to continue.

### Changed

- **An unmeasured cost is reported as unknown, not $0 (#2441, #2442).** In the
  custom-evaluator lane, a trial with no captured LLM usage no longer carries
  `input/output/total_tokens`, `input/output/total_cost` or a `cost` objective
  of `0.0`: the keys are left out (or `None` with
  `TRAIGENT_STRICT_METRICS_NULLS=true`). Weighted `best_config` selection
  scores the missing cost as the worst value, so an unmeasured configuration
  no longer wins a cost objective there. The Pareto front, the batch composite
  score, `metrics.get("cost", 0)` constraints and workflow spans do not treat
  it as unknown yet (#2446). The results table prints `n/a` for it. A
  `metric_limit` on a cost metric skips unmeasured trials instead of failing
  the run. Consumers that read these keys must expect them to be absent.
- **Unmeasured-cost runs stop at a default safety limit unless you size them
  (#2441, #2442, #2447).** When trial cost cannot be measured, the cost limit
  cannot bound spend. A run that did not set `max_trials` or
  `max_total_examples` explicitly stops after the default safety limit of 10
  trials (`TRAIGENT_FALLBACK_TRIAL_LIMIT` changes it) with
  `stop_reason="cost_limit"`. **A single unmeasured trial is enough**, even
  when every other trial was measured. This now also applies to
  custom-evaluator runs that previously reported `$0`, including async
  LangChain agents, whose `ainvoke`/`abatch` calls are not captured yet
  (#2445). The result carries `COST_UNMEASURED_TRIAL_LIMIT_REACHED` and a
  message that counts the unmeasured and measured trials and says to set
  `max_trials` explicitly to run more trials, or to capture usage. A run that
  sets `max_trials` or `max_total_examples` explicitly runs up to that size
  and carries `COST_UNMEASURED_TRIALS_RAN` instead. `max_total_examples` caps
  total examples and counts as explicit consent, but does not raise the
  default `max_trials` of 10. A `max_total_examples` passed to `.optimize()`
  stays on the function object for later calls.
  `TRAIGENT_FALLBACK_TRIAL_LIMIT` is now also honoured when `cost_limit` or
  `cost_approved` is set; those paths used to fall back to 10.
  `OptimizedFunction(max_trials=None)` and an MCP `run_optimization` call
  without `max_trials` do not count as explicitly sized.
- **The framework override no longer passes call-time parameters to a client
  constructor that does not accept them (#2441, #2442).** Building
  `openai.OpenAI()` inside an optimized function with
  `framework_targets=["openai.OpenAI"]` used to raise `TypeError: __init__()
  got an unexpected keyword argument 'model'`.

### Fixed

- **`import traigent` no longer imports MLflow (#2436).** With MLflow installed, every
  `import traigent` (and every `@traigent.optimize` run, via
  `traigent/integrations/__init__.py` and
  `traigent/integrations/observability/__init__.py`) eagerly imported the real
  `mlflow` package -- including its `uname` process spawn on some platforms --
  whether or not MLflow tracking was ever configured. `MLFLOW_AVAILABLE` is now
  a cheap `importlib.util.find_spec("mlflow")` check, and the real package is
  imported once, lazily, on first actual use of the MLflow integration. Also
  drops the unused `mlflow.sklearn` / `mlflow.pytorch` flavor-module imports
  entirely (this integration only ever called MLflow's tracking surface).

## [0.29.0] - 2026-09-25

### Added

- **Candidate runs: `optimize(apply=False)`.** Returns the result, with
  `result.best_config` as the candidate, without applying it to the wrapper. A
  candidate run executes on an isolated copy of the wrapper taken at rest: it does
  not change the wrapper's state, results history, current config or runtime
  overrides. Any number of candidate runs may run in parallel with each other and
  with an applying run. Promote a candidate later with `apply_best_config(result)`.
  The default (`apply=True`) is unchanged. The candidate's config and search space
  are snapshotted at candidate start by a type-preserving structural copy
  (classified by type identity: exact `dict`/`list`/`tuple` rebuilt, tuples kept
  as tuples, `None`/`str`/`int`/`float`/`bool` kept, NumPy scalars normalized to
  Python scalars). Any other value -- including container subclasses (a known
  restriction), functions, bound methods, classes, `Enum` members, locks and live
  clients -- makes `optimize(apply=False)` raise
  `traigent.utils.exceptions.CandidateIsolationError` naming the key path; no
  user code runs during the copy.
- **Overlapping applying runs on one wrapper are refused.** A second
  `optimize()` (`apply=True`) on an `OptimizedFunction` that already has one in
  flight now raises `traigent.utils.exceptions.OverlappingOptimizationError` (a
  subclass of `OptimizationStateError`) instead of racing it, where the last
  finisher silently replaced the first winner. `apply_best_config()` takes the
  same exclusive slot and holds it across its commit, so a promotion and an
  applying run can never interleave.

### Changed

- **`import traigent` no longer lets LiteLLM reach the network by default.**
  LiteLLM downloads its model-cost table (and, for Anthropic, its beta-header
  config) from `raw.githubusercontent.com` on its own first import unless
  `LITELLM_LOCAL_MODEL_COST_MAP` / `LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS` are
  already set — a ~5s stall plus a warning on a blocked or restricted network.
  Traigent now sets both (`os.environ.setdefault`, so an explicit value of
  yours always wins) as soon as `traigent` is imported, before anything else
  in the package can import `litellm`. Set `TRAIGENT_LITELLM_LIVE_PRICES=1` to
  opt back into LiteLLM's live fetch. The pin only works if `traigent` is
  imported before `litellm` in your process; if `litellm` was already
  imported first, Traigent logs a debug notice instead of reloading it. See
  `traigent/skills/traigent-quickstart/references/environment-variables.md`.

- **Counting tokens no longer downloads a Hugging Face tokenizer.** Pricing a
  Llama-family model (also Cohere `command-r` and older non-`claude-3`
  Anthropic ids) through `litellm.token_counter()` used to lazily fetch that
  model's "exact" tokenizer from `huggingface.co` on first use — an egress
  audit measured 8 blocked-network attempts and ~24s added latency pricing
  one such model with the host unreachable. Traigent now sets LiteLLM's own
  `disable_hf_tokenizer_download` flag as soon as `traigent` is imported, so
  counting for these models falls back to LiteLLM's tiktoken-based count
  instead — approximate for exactly these models, not an outage. This
  affects only tokenizer selection for counting/encoding; it does not touch
  model calls, so it does not block a customer's own Hugging Face model
  downloads elsewhere in the SDK (Traigent still never sets `HF_HUB_OFFLINE`
  globally). Set `TRAIGENT_HF_TOKENIZER_DOWNLOAD=1` to opt back into
  LiteLLM's original, download-capable exact tokenizer selection. See
  `traigent/skills/traigent-quickstart/references/environment-variables.md`.

- **Declaring a reserved metric's direction opposite its default now warns.** An explicit
  `orientation`/`orientations=` still wins over an SDK-owned default (e.g. declaring
  `total_cost` as `maximize` instead of its `minimize` default), but it now emits
  `traigent.utils.exceptions.ObjectiveDirectionOverrideWarning` naming the reserved
  keyword, its default direction, and the direction you declared. The Traigent Backend
  certificate for that run will refuse to assert a comparison claim for that objective,
  because the declared direction contradicts the reserved keyword's preset; this warning
  surfaces that at declaration time instead of only when the certificate is issued. No
  warning for a bare name taking its canonical default, or for any custom (non-reserved) name.

### Fixed


- **Per-run cost accounting state.** The unpriced-at-runtime model registry and
  the usage-capture counter are now scoped to each `optimize()` run (a
  `ContextVar` inherited by the run's asyncio tasks and SDK worker threads)
  instead of being process-global and reset at every run start. Two agents
  optimizing concurrently in one process no longer wipe or pick up each other's
  records. Code outside a run keeps the previous process-level behaviour.
  `copy_context_to_thread()` / `snapshot.restore()` carry the run's cost state
  into user-created worker threads.
- **A `CancelledError` or `KeyboardInterrupt` that escapes an `optimize()` run no
  longer leaves the wrapper stuck in `OPTIMIZING`** (where `current_config`
  raises); the lifecycle moves to `ERROR`, as for any other failure.

- **A custom evaluator's failed or unpriced examples no longer lower a trial's cost.**
  A failed example was recorded with `cost: 0.0`, and an example that omitted `cost`
  was read as `0.0`, so a trial with half its examples failed reported about half its
  true cost and could win a cost objective (#2404). Cost keys (`cost`, `input_cost`,
  `output_cost`, `total_cost`) are now averaged only over examples that measured
  them, with a warning naming the coverage. A failed example does not fail its
  trial or the run, including under strict cost accounting. Quality metrics keep
  their existing behaviour (a failed example still scores 0.0), and a run where no
  example reports cost is unchanged.

## [0.28.0] - 2026-09-25

### Changed

- **Breaking: bare custom objective names now require an explicit orientation.**
  Traigent previously guessed from spelling and ultimately defaulted every unknown
  name to `maximize`. That made `total_cost` select the most expensive configuration
  and misread names such as `cost_savings` and `accuracy_loss`. Bare names now receive
  a default only for exact SDK-owned metrics: `accuracy`, `success`, `success_rate`,
  and `exact_match_default` maximize; `cost`, `total_cost`,
  `cost_per_example_mean`, `input_cost`, `output_cost`, `latency`, `duration`,
  `response_time_ms`, `avg_response_time`, `avg_response_time_ms`,
  `execution_time_ms`, `error_rate`, `empty_output_rate`, and
  `truncated_output_rate` minimize. Any other bare name raises `ValueError` before a
  trial or hosted session begins. Declare custom metrics with `ObjectiveSchema`, or
  call `create_default_objectives(["my_metric"], orientations={"my_metric":
  "maximize"})`. Explicit valid directions always win. Invalid directions now raise;
  target-banded objectives keep their non-directional band semantics.

- **Unrelated inline datasets no longer share one portal history.** Every inline
  example list was named `inline_dataset`, and that name was sent as the dataset
  identity, so all inline runs of one agent grouped together in history. The generated
  name is no longer sent as an identity. New `EvaluationOptions(dataset_id="...")` lets you
  declare a stable dataset id that survives content edits and `Dataset.name` renames
  (stripped and Unicode-NFC-normalized, 1-255 characters after normalization, otherwise a
  validation error). Two spellings of one name — composed and decomposed — are therefore one
  id, not two histories. An explicit id containing a control or zero-width character is
  rejected naming the codepoint, rather than silently rewritten; the same characters in a
  `Dataset.name` are cleaned out instead, so a dataset name can never fail a run. It is sent on the connected
  grid/random and managed session-create paths. A run with neither an explicit id nor a
  named `Dataset` logs one warning that its history will show "Dataset not linked".
  Offline runs record the identity locally and `traigent sync` sends it; sessions recorded
  before this change sync with no identity. A real `Dataset(name="support-v1")` keeps the
  same identity as before.

- **Breaking: `.optimize()` now rejects a keyword argument it does not recognize.** A
  call-time keyword that is neither a `@traigent.optimize` decorator option nor consumed by
  an optimizer was absorbed into the optimizer's `algorithm_config` and had no effect, so a
  typo silently ran a different optimization from the one you wrote. Such a keyword now
  raises `TypeError` naming it. Remove the argument at the call site, or correct the
  spelling if you meant a real option; there is no compatibility flag, because a keyword
  that reaches this error never had an effect.
  **Options of the optimizer you selected still work**, including every batch- and
  remote-optimizer option (`batch_config`, `pareto_frontier_size`, `base_optimizer`,
  `remote_enabled`, ...). The accepted set is derived from the registered optimizers'
  constructor signatures rather than hand-written, so registering a plugin optimizer — or
  adding a parameter to an existing one — cannot break its callers.
  The shipped `walkthrough/` examples passed
  `show_progress=` to `.optimize()`, which was never a parameter of it and never did
  anything; it is removed from all 21 example call sites and no example's behaviour changes.
  The parameter that does control the live progress bar is `progress_bar`: `True` forces one,
  `False` suppresses it, `None` (the default) auto-enables it in an interactive terminal.

- **Breaking: `PromptRewriter.rewrite()` no longer accepts `plan`, and `TextDocument` no
  longer exposes `trainable`.** Both were dead: `rewrite()` ignored `plan` entirely and
  nothing in the package ever read `trainable`. `PromptRewriter` is exported from
  `traigent.generation` (`__all__`), so this is a source-breaking change for any caller
  passing `plan=` or a third positional argument — those now raise `TypeError` rather
  than being silently ignored, and reading `.trainable` raises `AttributeError`. The
  TypeScript SDK's rewriter never had the parameter, so this restores cross-SDK parity.
  Remove the argument at the call site; there is no replacement, because it never had an
  effect.

- **Breaking: a model with no price is no longer scored as free when you optimize for cost.**
  Previously a call whose model had no price table entry and no provider-reported cost
  was recorded as `$0.00`, and because the optimizer minimizes cost it ranked that
  configuration cheapest: an unpriced model won `best_config` over a priced one of
  equal accuracy. When `TRAIGENT_STRICT_COST_ACCOUNTING` is unset, runs whose
  objectives include `cost` are now strict at runtime and stop at the first such call
  with the fix in the message. Provider-reported costs (OpenRouter) still price the
  call, and the pre-run coverage preflight is unchanged. Set
  `TRAIGENT_STRICT_COST_ACCOUNTING=false` to restore the previous behavior, which
  records `$0` and warns (`UNPRICED_MODEL_RUNTIME`). Runs without a cost objective are
  unchanged. Two more ways a cost run recorded `$0` are covered: a response that carries
  token counts but no model name to price them now fails the same way, and a cost-objective
  run that captured no LLM usage at all fails too, because an unmeasured `$0` is not a
  cheap configuration. Strict mode raises `CostTrackingRequiredError` at the first such
  trial, mock-LLM runs included (mock mode never bypasses cost enforcement); fix it with
  `traigent.with_usage(value, total_cost=0)` for a path that makes no model call, custom
  pricing (`TRAIGENT_CUSTOM_MODEL_PRICING_JSON`), or `TRAIGENT_STRICT_COST_ACCOUNTING=false`,
  under which the run only warns (`COST_OBJECTIVE_NO_USAGE_CAPTURED`);
  `result.metadata["pricing"]["usage_captured"]` reports whether any usage was measured.
  `cost_per_1k` now counts as a cost objective. The LangChain and Pydantic AI callback
  handlers read the setting when constructed, so set
  `TRAIGENT_STRICT_COST_ACCOUNTING=true` explicitly when optimizing through them.
  Upgrade note (#2421): 0.27.x only warned for both this case and an objective
  orientation defaulted to `maximize`; from 0.28.0 both are errors.

### Fixed

- **Dataset row ids you wrote yourself were sent to the Traigent service.** If your
  dataset rows carried an `example_id` (or `dataset_example_id` / `input_id` / a nested
  id in row metadata), that string was used verbatim as the per-example id on every
  trial submission — so a row keyed by its question text, ticket subject, or account
  number put that text on the wire. Per-example ids sent to the service are now always
  generated by the SDK: either the positional `example_<index>` id, or the opaque
  `ex_<hash>_<index>` id derived from the dataset name and the row's position. Your own
  id is unchanged in the results you get back and in the on-disk trial logs, and you can
  recompute the opaque id locally to join service-side insights back to your rows.

- **The path of your source file could leave your machine.** When the file defining the
  optimized function was outside both the working directory and the installed package —
  running a script by absolute path from another directory, or a notebook with a
  temporary working directory — the absolute path was sent, which includes your
  operating-system username and the directory layout above your project. The same value
  also shaped the reported module name. Only a project-relative path is sent now; when
  none can be derived, just the file name is sent.

- **Non-numeric metrics are now rejected instead of being sent.** Metrics are numeric by
  contract so that no text ever crosses to the Traigent service, but a metric holding a
  string (an LLM judge's rationale, a captured response, an error excerpt) was only
  warned about and then submitted — including through two secondary copies of the trial
  metrics that skipped the check entirely. A non-numeric metric in a trial's measures now
  causes that trial's submission to be rejected and logged at error level — the trial will
  not appear on the backend until the evaluator returns a number for that metric. You will
  not see a raised exception; look for "Rejecting submission (measures contract
  violation)" in your logs. Any non-numeric value in the secondary trial-metric copies is
  dropped with a warning instead, key by key, rather than rejecting the whole trial. Keep
  rationale and explanation text local, in your own logging or the on-disk trial logs.

- **`offline=True` and OpenTelemetry.** Documented, in `docs/api-reference/telemetry.md`,
  that `offline=True` does not turn off OpenTelemetry export: with
  `TRAIGENT_TRACE_ENABLED=true` and `OTEL_EXPORTER_OTLP_ENDPOINT` set, evaluation spans
  still go to the collector you configured.

- **`SafetyValidator.validate()` ignored the constraint operator, so `below()` safety
  gates were trivially satisfiable** (#2204). Aggregate validation compared the
  Clopper-Pearson lower bound on the per-trial compliance rate directly against the
  constraint's raw metric threshold, regardless of `above()`/`below()`. That comparison
  happened to read sensibly for `above()`, but for `below()` a *strict* (small) metric
  threshold produced a *lenient* compliance bar — e.g. `hallucination_rate().below(0.1)`
  only required ~10-18% of trials to comply. **Behavior change existing users will
  notice: any `below()` safety gate that was reporting "satisfied" may now correctly
  report "not satisfied"** — this is the fix, not a regression, but it changes the
  pass/fail verdict of runs that rely on it. `above()`/`>=`/`>` gates are unaffected: the
  required compliance rate for those operators is unchanged. See the PR that closes #2204
  for the exact compliance-rate rule now used for `below()`/`<=`/`<`, and an open question
  for a future owner decision about whether that rule should become an explicit API
  parameter.

### Added

- **The run's finalize request now carries a selection receipt.** In non-strict modes,
  when the SDK selects a winner, the `session_aggregation` sent on session finalize
  includes `selection`: the winning trial id, the exact ranking-eligible trial ids it
  was chosen over (unique, sorted), their count and a `sha256:` digest, the SDK's selection reason code, and the
  winner-vs-runner-up margin as already computed for `result.best_config_margin`. The
  Backend binds it to the session's own trials; the SDK never recomputes ranking. The
  receipt carries only ids, counts, a digest, bounded numbers and labels — no config
  values, prompts, or example content — and is rebuilt from an allowlist at egress. No
  winner means no `selection` key, and strict (certified) mode sends no receipt at all.
  Duplicate ids in the eligible set are never merged: the receipt is withheld with a
  count-only warning. A margin with a non-finite number, an inverted `ci95`, a winner
  different from the receipt's, or more configs than eligible trials is omitted rather
  than sent. Requires the TraigentSchema build pinned in `scripts/ci/schema-pin.txt`
  (now `df06e6dc`).
- **Each run records where its prices came from.** `result.metadata["pricing"]` holds
  the LiteLLM price-table source (`local` or `remote`, from LiteLLM 1.93), any fetch
  fallback reason, and whether strict cost accounting was on and why. It is attached
  after the run and is not sent to the Traigent service.
- **Docs: restricted networks and reproducible cost.** The environment-variable
  reference now explains LiteLLM's import-time GitHub fetch, the Hugging Face
  tokenizer download for Llama-family models, and the variables that turn both off.
- **`EvaluationOptions(task_type=...)`** — a coarse task category for the run
  (`multiple_choice`, `exact_match`, `text2sql`, `code_generation`, `summarization`, …)
  sent as `task_type` on `POST /api/v1/sessions` from both session-create paths. The
  Traigent service maps it to an evaluator-quality anchor policy — which verifiable
  ground truth, if any, an audit of your evaluator may use. You never name an anchor;
  unknown values resolve to "no anchor". Without it the evaluator-quality audit abstains
  as `no_anchor_designation` on every run, which is what the first real audit did on
  2026-09-03.

## [0.27.0] - 2026-08-22

### Changed

- **Cryptography 49.0.0 → cryptography 50.0.1.** The published floor is now
  `cryptography>=50.0.0` and the shipped lock selects 50.0.1, closing
  CVE-2026-69247 / GHSA-g6cj-pr64-35w5. This is possible because the integrations
  extra now uses `mlflow-skinny` instead of full MLflow 3.15.1 and its
  incompatible `cryptography<50` constraint. Pandas is a direct integrations
  dependency so `mlflow.search_runs(..., output_format="pandas")` remains
  available.
- `traigent[integrations]` now bundles MLflow's tracking/client runtime, not the
  full MLflow server and model stack. Install the supported client surface with
  `python -m pip install "traigent[integrations]"`.
- The dependency graph no longer adds full MLflow, `mlflow-tracing`, Alembic,
  Flask and Flask-CORS, Gunicorn and Waitress, Docker, PyArrow, Graphene and its
  GraphQL packages, Huey, Mako, PrettyTable, Skops, Blinker, ItsDangerous,
  wcwidth, or Werkzeug. SQLAlchemy is deliberately not on this list: it remains
  present through `langchain-community`, although Traigent does not promise it
  as an MLflow SQL-backend extra.
- Model-flavor modules remain importable, but their execution dependencies are
  not supplied by the skinny runtime. Add only the flavor dependency you use,
  for example `python -m pip install "traigent[integrations]" scikit-learn`.
  PyTorch users can add their platform-appropriate `torch` build instead.
- Full MLflow 3.15.1 cannot share the current Traigent environment because its
  `cryptography<50` requirement conflicts with Traigent's security floor. The
  skinny-only environment does not support local SQLite or other SQL tracking
  URIs. Those require a separate environment or service running a compatible
  full MLflow stack; point Traigent at that service's remote tracking URI.
  Otherwise wait for a full MLflow release that supports `cryptography>=50`;
  do not install full MLflow alongside this Traigent release.

### Removed

- **The public `traigent[dspy]` extra and its locked dependency chain are
  removed.** The import-optional DSPy adapter remains available to applications
  that provide their own compatible DSPy installation, but Traigent no longer
  brings `dspy-ai`, `dspy`, or `diskcache` into its shipped lock. This does not
  attest a user-managed DSPy installation as safe: DSPy's current dependency
  chain includes `diskcache`, and CVE-2025-69872 has no patched release at the
  time of this release. Users who deliberately retain DSPy must manage and review
  that dependency risk separately instead of installing `traigent[dspy]`.
- **Named strategy presets removed** (#2100, #2101). The advisory selection rules
  behind `max_accuracy_then_cheapest_within_epsilon`, `quality_floor_min_cost`, and
  `pareto_frontier` are the technique, not something a public package ships readable
  source for; that logic belongs in the backend. The presets are gone outright — there
  is no shim and no compatibility alias — which removes the surface
  both #2100 and #2101 were reported against and stops it being published again. The
  removal takes effect from this release onward and does not alter anything already
  published. `traigent.api.strategy_presets` is deleted along with all eight symbols
  it exported from `traigent` and `traigent.api`
  (`ADVISORY_SELECTION_NOTICE`, `NormalizedStrategyPreset`, `StrategyPresetError`,
  `StrategyPresetValidationError`, `UnknownStrategyPresetError`, `VALID_PRESET_NAMES`,
  `normalize_strategy_preset`, `select_strategy_preset`). Use `algorithm=<optimizer>`
  to choose a search algorithm and `objectives=[...]` to declare what is being
  optimized.

  Scope note for anyone tracking **#2101**: removing the presets removes the surface that
  reported the defect, not its underlying cause. #2101's root cause — the built-in
  exact-match rate occupying `metrics["accuracy"]` when `accuracy` is not the ranked
  metric, so a graded `metric_functions` scorer registered under another name still leaves
  `metrics["accuracy"] == 0.0` — is **not** fixed here, and is being addressed separately.
  What is fixed is that no preset silently floors or ranks on that value any more.
- **Decorator `strategy=` / `strategy_params=` now raise `TypeError`.** Both parameters
  stay in the signature so the error can say what happened instead of reading as a typo.
  Passing one of the three retired preset names reports the removal explicitly.
- **Runtime `.optimize(strategy=<preset name>)` and `.optimize(strategy_params=...)` now
  raise `TypeError`.** `strategy_params` raises on every non-`None` value, whether or not
  `strategy` is also passed. `strategy=<optimizer name>` is unaffected: it remains the
  pre-existing, unrelated deprecated alias for `algorithm=`. The three retired names are
  matched exactly, so a name you have registered yourself via `register_optimizer` still
  resolves to your optimizer — including a casing such as `"PARETO_FRONTIER"`, which the
  registry treats as a distinct name from `"pareto_frontier"`.
- **`OptimizedFunction(...)` raises `TypeError` for `strategy=<preset name>`,
  `strategy_params=` and the former internal `strategy_preset=`.** The constructor takes
  `**kwargs`, so these were accepted as unknown keywords, stored, and never read — the
  call returned an ordinary result for a request that asked for a preset. Other `**kwargs`
  keys, and a non-preset `strategy=` value, are unchanged.
- **Migration — the exception *type* changed, so an `except ValueError:` around one of
  these calls no longer catches it.** The deleted preset errors were declared as
  `StrategyPresetError(ValueError)`, with `UnknownStrategyPresetError` and
  `StrategyPresetValidationError` deriving from it. Everything above now raises
  **`TypeError`**, which is not a `ValueError`:

  ```python
  try:
      result = fn.optimize_sync(strategy_params={"epsilon": 0.02})
  except ValueError:
      result = fall_back()
  ```

  now lets the `TypeError` propagate. Widening the `except` is not the fix: no preset name
  and no `strategy_params` value works any more, so the call itself has to go. Replace it
  with `algorithm=<optimizer>` and `objectives=[...]`.

  The TVL-spec route raises the same `TypeError`, which means it is the one spec failure
  that does **not** arrive as `TVLValidationError`/`ValidationError`: an `except
  ValidationError:` wrapped around a spec-driven `optimize()` catches every other
  malformed-spec case but lets this one through. Catch `TypeError` as well if a spec whose
  `strategy` names a retired preset has to be handled rather than fixed.
- **A TVL spec naming a retired preset in `optimization.strategy` / `exploration.strategy`
  now fails when the spec is loaded**, with the same by-name message, instead of loading
  clean and dying mid-run as `OptimizationError: Unknown optimizer '<preset>'` after a
  session had already been created.
- **`traigent validate-config` fails a config whose `"algorithm"` is a retired preset
  name**, with the same by-name message, instead of reporting "Configuration validation
  passed" for a config that cannot run. Only the three retired names are checked; the
  route still does not validate algorithm names in general.
- **`traigent results rerank` loses `--preset`, `--epsilon`, and `--floor`.** `--weights`
  is the only remaining mode and is now required, so a bare invocation fails with Click's
  missing-option error rather than the SDK's former "use exactly one of" message.
- **Supersedes the 0.14.0 entry "`strategy=` non-preset alias removed"**, whose closing
  guidance — "Use one of the documented preset names" — is no longer valid advice; there
  are no documented preset names. That historical entry is left as written.
- Not removed: `OptimizationResult.preset_selection` and `traigent.api.types.PresetSelection`,
  including their persistence round-trip and the CLI's display-only rendering. They are
  retained solely so a result persisted by an older SDK build still loads and still shows
  its selection record. No code path in this build populates them. The `strategy_preset`
  key is no longer written to session or trial metadata, and is no longer reconstructed
  when reading a pre-#2031 legacy artifact (such artifacts still load).

### Changed

- **The eval audit reports a review tier instead of its scoring model** (#1881). Same
  reasoning as the strategy-preset removal above: the scorer is the technique, not
  something a public package ships readable. `OptimizationResult.eval_audit.scored`
  previously returned, for every scored item, a continuous `defect_score`, its exact
  `defect_percentile`, the raw `features` map, and `contributing_signals` — each carrying
  the model coefficient (`weight`) and its additive `contribution`. Together with the
  documented functional form, that published the estimator itself and a ranked dataset
  to fit against.

  `ItemDefectScore` now carries `example_id`, `review_tier` (`"high"` / `"elevated"` /
  `"normal"`, relative to this run) and `primary_reason` (`"never_correct"` /
  `"mean_wrong"` / `"instability"`). `DefectSignal` is removed from the public surface.
  The ranked worklist is unchanged — items still arrive most-in-need-of-review first, and
  **the list order is the ranking**, so "work the top of the list" behaves exactly as
  before. `flagged` and `summary` are untouched.

  The scorer itself is unchanged in behaviour and still refittable via
  `defect_score_intercept` / `defect_score_weights` on `compute_eval_audit` — pass a dict
  fitted on your own labeled subset to calibrate the ranking to your data. It is now
  **private**, along with everything that carries the model: `compute_defect_scores`,
  `DEFECT_SCORE_WEIGHTS`, `DEFECT_SCORE_INTERCEPT` and `DEFECT_SCORE_FEATURES` are renamed
  with a leading underscore, and the two refit parameters default to `None` rather than to
  the shipped coefficients, so the signature does not publish them either. A projection is
  only a boundary if there is no supported way around it.

  Code reading `item.defect_score` or `item.defect_percentile` should switch to
  `item.review_tier`, and code reading `item.contributing_signals[0].feature` to
  `item.primary_reason`. Code that only iterated `scored` in order needs no change. Code
  importing `compute_defect_scores` or the `DEFECT_SCORE_*` constants directly was reading
  the estimator and has no replacement; use `compute_eval_audit` and the refit parameters.

## [0.26.0] - 2026-08-02

Security and correctness release. Hardens every egress path the SDK owns
(cloud URLs, telemetry, tracing headers, dataset paths) to fail closed, and
corrects the multi-objective and early-stopping machinery that decides which
configuration wins.

### Added

- **Cumulative execution budgets.** `ExecutionBudget` (root-exported,
  experimental) is shared across the evaluation and optimization phases of a
  run, so a budget means the same thing whichever phase spends it (#1980).
- **No-execution evaluation-compatibility contract.** `validate_evaluation_contract()`
  statically checks an evaluator/dataset pair before any model call, reporting
  typed `ContractFinding`s. New root exports: `validate_evaluation_contract`,
  `EvaluationContractReport`, `ContractFinding`, `ContractCode`,
  `EVALUATION_CONTRACT_VERSION`.
- **Economics telemetry.** Contract-first telemetry emission with a sealed
  prepared-batch identity and provenance. `EconomicsTelemetryClient` is now a
  root export, matching the schema-owned Python/JS parity manifest; it stays
  lazy, so `import traigent` does not pull in `traigent.economics`.
- **Observability receipts.** Telemetry receipts plus a run-level zero-span
  invariant, so a run that emitted nothing says so instead of looking healthy.
  `SpanResult` is now root-exported.
- **W3C trace context propagation.** When an OpenTelemetry span is active, the
  SDK injects `traceparent` on backend, hybrid, analytics, and evaluation HTTP
  calls, so backend spans join the caller's trace (#1882, #1893).
- **Statistical ties on `best_config`.** Results now mark when the winner is not
  significantly better than the runner-up, using a paired significance test with
  confidence intervals and a multiplicity correction for post-hoc runner-up
  selection (#1866).
- **Syncable local session id.** `OptimizationResult` exposes the local session
  id so an offline or partially-synced run can be reconciled later (#2020).
- **Backend attribution block.** Guidance and decision surfaces accept and
  surface the optional `attribution` block returned by the backend, with the
  contract bounds enforced client-side (#2018).

### Fixed

- **Multi-objective selection was wrong in several ways.** Dominance and
  hypervolume are now driven by the *configured* objective set rather than
  whatever a trial happened to report; hypervolume handles the 1-D and
  mixed-completeness cases; frontier trimming preserves completeness; and the
  public no-arg hypervolume default is safe. NaN could previously leak through
  scalarization (#1940, #1941, #1942, #1944, #1945).
- **Early stopping stopped at the wrong time.** The plateau window is now
  compared against a pre-window baseline instead of itself, thresholds are
  derived from the configured orientation instead of being hardcoded, a declared
  orientation is honored in every selection path, and an invalid
  `early_stopping_min_delta` is rejected at the config boundary rather than
  silently coerced. The `OptimizationStrategy` positional ABI is preserved.
- **Retired model IDs.** Retired IDs are swept from `_KNOWN_MODELS` and the
  model tables, with a runtime denylist and an assertion that every finite table
  is complete (#1936, #1937).
- **Cost constraints priced inconsistently.** `model_cost_constraint` now prices
  canonical-first and falls back to litellm, matching the estimation path (#1958).
- **Idempotency on retry.** A retried `/optimize` POST sends a stable
  `Idempotency-Key`, so a network retry cannot create a second run.
- **Local-fallback reporting.** When a run falls back to local search the SDK
  says so in user terms and picks the remedy from the typed reason rather than
  parsing backend prose (#2024). Non-fatal config-space warnings from
  `@optimize` are surfaced, and a degenerate config space warns once instead of
  once per pinned knob.
- **Strict session-id contract in the CLI.** Whitespace-only and padded session
  ids are rejected, and `sync --clean` requires the resolved id (#2030).
- **Dataset path resolution.** A root-relative dataset path resolves against the
  cwd when the root join misses, nested relative datasets pass an absolute path
  to `safe_open`, and the evaluator's cwd retry no longer raises out of the
  registry.
- Submission attempts, not `result.trials`, drive the sync-id predicate (#2020).
- `math.isnan` replaces a self-comparison NaN check in `ExecutionBudget`.
- Runtime and CI are pinned to TraigentSchema 5.0.0.
- Mock multi-objective walkthroughs now demonstrate the cost/latency trade-off,
  and real-mode example summaries print latency in ms rather than seconds.

### Security

- **Cloud URL SSRF guard hardened against IMDS and link-local egress.** The
  guard now blocks the cloud-metadata endpoint and link-local ranges, including
  IPv6-transition encodings of them (`::ffff:169.254.169.254` and friends). This
  is the highest-severity fix in the release.
- **Telemetry egress requires SDK auth.** The economics telemetry client sends
  nothing without a credential — no anonymous egress path remains. Telemetry is
  revalidated at the transport boundary, exact contracts are enforced, and
  prepared-batch issuance is sealed with bound identity and provenance.
- **No `tracestate` forwarding.** Only `traceparent` is propagated to the
  backend; `tracestate` can carry third-party vendor data and is dropped.
- **Repr/detail leaks closed** in the economics surfaces, with root-export
  parity so an error's string form cannot expose payload contents.
- **Dataset validation fails closed.** Relative dataset-path escapes are
  rejected, resolution `OSError` fails closed against a concrete containment
  base, and every dataset row is validated — not just the first five.

### Dependencies

- `pyasn1` 0.6.4 — CVE-2026-59884, CVE-2026-59885, CVE-2026-59886.
- `gitpython` 3.1.54 — two GHSA advisories.
- `pillow` 12.3.0.

### Docs

- `add_agent_span` documentation aligned with the `SpanResult` return value.

## [0.25.0] - 2026-07-18

Client-sequenced grid/sync release: online mode is the default and always
supported for grid, random, and auto — local decision-making never blocks
transmission of results to the backend.

### Added

- **Grid & random runs finish locally, then sync.** Connected `grid`/`random`
  runs now enumerate every planned configuration even when the backend closes
  the tracking session early — the run no longer truncates at ~4 configs. Such
  a run completes locally, persists every trial, and is marked
  `backend_tracking="partial"` / `persistence_status="degraded"` so you can tell
  it was client-sequenced. `auto`/cloud-brain behavior is unchanged (#1938,
  #1947).
- **Offline runs are now syncable.** An offline optimization mints a local
  session, mirrors every trial to `sessions/<id>.json`, and finalizes to a
  sync-eligible status — so `traigent local list` shows it and
  `traigent sync --all` uploads it once you reconnect. Local storage is no
  longer coupled to backend connectivity (#1939, #1947).

### Fixed

- Hybrid MCP transport now classifies transport errors correctly and falls back
  cleanly when a model has been retired; retired model IDs removed from the
  provider tier tables (#1930, #1931, #1932, #1933, #1934).
- `update_best` no longer errors when a run declares no objectives (#1909).
- The optimizer meta-skill is no longer re-injected unbounded each epoch — its
  injection is gated and capped (#1929).

### Security

- Skill-training input is hardened against invisible-character prompt injection:
  default-ignorable Unicode (including non-`Cf` `Default_Ignorable_Code_Point`)
  is stripped before the meta-skill injection scan (#1926, #1929).
- MCP floor raised to `>=1.28.1,<2` to pick up CVE-2026-59950 (websocket
  Host/Origin validation) and CVE-2026-52870 (task-handler session scoping)
  (#1946).

### Dependencies

- `anyio>=4.14.2` (new floor; IDNA2008 TLS hostname certificate matching,
  AIKIDO-2026-889297) and `mcp>=1.28.1,<2.0.0` in the `hybrid` and `mcp` extras
  (#1943, #1946).

### Docs

- Examples and public docs use current-catalog model IDs, validated against
  `models.yaml`; assorted public-doc accuracy fixes (#1903, #1909, #1917, #1921).

## [0.24.0] - 2026-07-16

### Added

- **Eval-defect audit** (`result.eval_audit`, opt-in, zero-cost by default): a
  per-example × per-config outcome matrix persisted with each run (#1838/#1889),
  deterministic dataset-defect detectors — never-correct, token-leak,
  cross-family consensus-on-wrong (#1880/#1897) — and a continuous 0-1 defect
  score with percentile ranking per example via `result.eval_audit.scored`
  (#1881/#1901). Pure functions of already-persisted run data: no LLM calls,
  no network.
- `setup_logging(logger_name=...)`: confine SDK logging to a scoped logger
  instead of the root logger (opt-in; default behavior unchanged) (#1883/#1899).
- `TRAIGENT_OPTIMIZATION_LOG_MAX_RUNS`: opt-in retention pruning of old local
  run directories — never touches the active run, errs on keeping data
  (#1884/#1899).

### Security

- Span error strings are scrubbed before OTLP export in both the core and
  plugin tracing paths: exception messages/payloads are redacted of emails,
  keys, and secrets before entering any trace backend (#1885/#1898).
- The outcome-matrix loader refuses artifacts resolving outside the artifacts
  directory (symlink containment).

- `@observe` exception metadata now honors the content gate. `error_message`
  carries free-form content — exception strings routinely interpolate prompts,
  records, and PII that pattern redaction cannot catch — so it now follows the
  same rule as `input_data`/`output_data`: withheld entirely under the
  metadata-only default, replaced with `[REDACTED]` under
  `content_mode="redacted"`, and sent verbatim only under
  `content_mode="record"`. `error_type` (a class name, never content) is
  retained in every mode. Closes the error-path egress gap left open when
  0.21.0 made `@observe` metadata-only.

### Added

- `sync_session_id` on the exceptions a failed run raises — `OptimizationError`
  (and therefore the subclasses raised from inside a run, e.g.
  `CloudBrainUnavailableError`) and the typed `ResolutionError` (#2029). This
  closes the gap #2020 recorded and left open: a run that raises mid-flight
  never returns an `OptimizationResult`, so #2020's field could not reach the
  caller — yet the trials that already completed are durably on disk, because
  trials are persisted per-trial rather than batched at finalize. Since
  `traigent sync --all` **skips failed sessions**, those trials were strandable
  with no supported way to name them.

  ```python
  try:
      result = agent.optimize_sync()
  except (OptimizationError, ResolutionError) as exc:
      if exc.sync_session_id:
          subprocess.run(["traigent", "sync", exc.sync_session_id], check=True)
      raise
  ```

  The id comes from the same locality + durability predicate the success path
  uses, so it means exactly what it means on `OptimizationResult` — including
  the store-relative caveat — and is `None` for the same reasons, plus one
  more: a failure before any session exists has nothing to name. The attribute
  defaults to `None` on every one of these types, so it is safe to read
  unconditionally without `getattr`.

  `ResolutionError` is **not** wrapped to carry the id. Its exact type is the
  RFC 0001 §3.4 public contract that lets callers tell a governance rejection
  (stale certificate, evidence leak) from a generic failure, so the id is
  attached in place and the type identity is preserved.

  Scope, precisely. The class-level `None` default — and therefore the promise
  that a bare `exc.sync_session_id` is safe — covers `OptimizationError`,
  its subclasses and `ResolutionError`. Non-`Exception` exits (`SystemExit`,
  `GeneratorExit`, a test framework's outcome exceptions) also get the id
  attached before they propagate, and are never swallowed, but have no class
  default: read those with `getattr(exc, "sync_session_id", None)`.
  `KeyboardInterrupt` / `asyncio.CancelledError` are not affected — they still
  return a partial `OptimizationResult` carrying #2020's field rather than
  raising. `CostLimitExceeded` inherits the attribute but always reads `None`:
  the only thing that raises it is the pre-run cost-approval gate, which fires
  before a session exists, and a mid-run cost limit stops gracefully instead of
  raising.

- `OptimizationResult.sync_session_id` — the id of the run you just finished in
  **that run's local session store**, and the argument
  `traigent sync <SESSION_ID>` accepts against that store (#2020).
  Populated for offline / no-egress runs, no-API-key local-fallback runs,
  explicit-local runs with backend tracking disabled, runs that degraded to
  local-only mid-flight, runs whose trials the backend did not all acknowledge,
  and runs the backend closed early (#1938); `None` when the backend tracked the
  run end-to-end (nothing to upload) or when no local record can be read for it.
  This is the supported surface — read it, not `metadata`. The id is
  store-relative: `traigent sync` is a separate process that resolves its store
  from the environment, so a run that passed the programmatic
  `local_storage_path` option must point the CLI at the same root
  (`TRAIGENT_RESULTS_FOLDER="<that path>" traigent sync <id>`) — the SDK logs a
  warning naming that root when the two differ. For a backend-early-complete
  (#1938) or partially-acknowledged run (which includes a run that degraded to
  local-only mid-flight, since degradation means at least one trial went
  unacknowledged), the trials already submitted are on the
  portal, so syncing re-imports them as a separate experiment — a deliberate
  trade-off, since the SDK's own message for those shapes tells the user to
  sync.

  `result.metadata["local_session_id"]` is also touched, but it is **not** a
  clean mirror and never was: on connected runs `attach_session_metadata` sets
  it to the **backend** session id (so it was never a "this run was offline"
  marker — use `result.source` for provenance), while #1939 set it to the local
  id on offline runs. This release additionally populates the local id for
  no-key, tracking-disabled, degraded, unacknowledged-trial, and #1938 runs —
  and, deliberately, **stops** writing it when no local record can be read for
  the id, so a value `traigent sync` would reject is never surfaced. That last
  part is a narrowing relative to #1939, not a superset.

  Known gaps — two shapes deliberately left uncovered:

  - Backend persistence failed / finalize was not acknowledged. An exception
    out of finalize cannot be distinguished from a committed write whose
    response was lost, so that failure **does not by itself** produce an id —
    the persistence-failure handler deliberately does not add one, because
    handing one out could duplicate a run the backend already holds. It does
    not take one away either: the id is assigned before the finalize block, so
    a run that already qualified under another clause (e.g. partial
    acknowledgement) keeps the id it was given even if finalize then fails.
    The log no longer advises whole-store `traigent local sync` (#2028); it
    points at the portal session id. A targeted repair path is follow-up work.
  - ~~A run that raises mid-flight re-raises instead of returning a result (the
    orchestrator's FAILED path), so no `sync_session_id` is delivered even
    though the local record holds the trials that completed.~~ **Closed by
    #2029** (below): the id now rides on the raised exception.

### Changed

- **BREAKING (default behaviour):** `DatasetConverter.sdk_dataset_to_backend_examples`
  and `upload_sdk_dataset_to_backend` now **fail closed** on a dataset row that
  cannot be converted, raising `DatasetValidationError` instead of dropping the
  row (#1722, `g6:dataset-row-drop`). Previously each failure was logged once and
  counted into a local `error_count` that was discarded before any caller could
  see it, while `ExampleSetMetadata.total_examples` reported the POST-drop count
  — so an upload that silently lost rows reported `success=True, errors=[]`. A
  shorter dataset changes what the optimization is measured against, and a
  dropped row was indistinguishable from a row that was never there.

  Escape hatch: pass `strict=False` (on either method) to accept the drop, and
  `conversion_errors=[]` to the converter for the structured per-row records.
  `upload_sdk_dataset_to_backend` now reports drops in `ConversionResult.errors`
  and no longer returns `success=True` when the backend rejected examples as
  `invalid`. `metadata.total_examples` is now the INPUT row count in both modes.

  A dataset in which every row converts is unaffected.
- **Breaking (narrow):** `TraigentClient(algorithm=..., no_egress=True)` now
  raises `ConfigurationError` at **construction** for the managed algorithms —
  `bayesian`, `optuna`, `tpe`, `cmaes`, `nsga2`. Previously the client
  constructed and the run failed later, at `optimize()`. The combination can
  never work: those algorithms require managed optimization, which requires
  egress. Failing at construction reports it where it can be acted on, with the
  algorithm named. Local algorithms (`grid`, `random`) are unaffected and still
  construct with `no_egress=True`. Fallout of wiring `no_egress` into execution
  intent (#1776); pinned by
  `TestManagedAlgorithmsWithNoEgressIsABreakingChange`.
- No behaviour change for `no_egress=True` combined with an explicit deprecated
  `execution_mode="hybrid"`/`"cloud"`: the run still fails closed with
  `CloudEgressBlockedError` and sends nothing. The `execution_mode` attribute
  does read `hybrid` while the resolved policy reads `local_only, offline=True`,
  which is confusing, but the transport guard — not that attribute — is what
  stops the request, so the contradiction is cosmetic and is reported loudly
  rather than silently resolved in either direction.
- `traigent auth whoami` no longer guesses at a 403 it cannot attribute. It now
  reports `forbidden_indeterminate` and says both causes are possible, instead
  of defaulting to "the key lacks a required scope — grant the scope rather than
  rotating the key", which was stated with full confidence for AWS WAF, Akamai
  and API Gateway blocks that never reached Traigent (#1775).

### Fixed

- `ProductionMCPClient` no longer launders programming errors into benign
  degradation (#1774, #1777). Two related, user-visible behavior changes ship
  together:
  - `MCP_AVAILABLE` now reflects whether the `mcp` package is actually
    importable, rather than a nonexistent `mcp.client.stdio.StdioClientTransport`
    symbol the import block reached for — so it flips `False` -> `True`
    wherever `mcp` is installed. The stdio-transport path this newly exposes
    is not yet ported: `connect()` now raises `NotImplementedError` naming the
    real API (`stdio_client`) instead of quietly returning `False`.
  - `call_tool()` now re-raises `AttributeError` / `TypeError` / `NameError` /
    `ImportError` / `NotImplementedError` instead of routing them into the
    local fallback path and returning a synthetic `success=True,
    is_fallback=True` response with a fake `fallback_*` id. Genuine
    transport/backend failures still fall back exactly as before; only
    programming-error signatures are excluded from fallback.
  Any caller relying on the previous silent-`False` / silent-fallback
  contract for these specific failure modes should catch the new exceptions
  explicitly.

- `traigent sync` now explains what it wants when an id is not found: the old
  `Session <id> not found` gave no path forward for the common case of passing
  `optimization_id`, which `sync` does not accept (#2020).

- `ObservabilityClient` fails fast when no credential resolves. With
  `offline_mode` off and neither an API key, a JWT, nor a non-blank
  `Authorization`/`X-API-Key` in `extra_headers` (gateway/proxy auth counts;
  whitespace-only values do not), the client logs one actionable warning
  naming `TRAIGENT_API_KEY` (or `traigent auth login`) and disables its own
  network lanes, instead of emitting unauthenticated ingest requests that
  401-retry-storm behind an opaque "ingest rejected with status 401".
  Suppression is lane-aware, not a global offline flip: a custom `sender`
  keeps owning ingest delivery, a custom `request_sender` keeps owning
  control-plane calls, and blocked control-plane requests raise a clear
  "no credential resolved" error. `config.offline_mode` is left untouched.
  Blank explicit credentials are also treated as absent by
  `build_headers()`, so they can never overwrite working auth supplied via
  `extra_headers`. Telemetry never raises into the host app.

## [0.23.0] - 2026-07-14

Multi-objective metric-contract release.

### Changed

- **CONTRACT (owner-approved):** `metrics["cost"]` is the per-trial TOTAL on
  every lane (local, hybrid, pruned), reconciling with `total_cost`; the
  per-example mean moved to `metrics["cost_per_example_mean"]` (#1853, #1869).
- **CONTRACT (owner-approved):** the bare `metrics["latency"]` metric is
  MILLISECONDS on every lane; the local builtin previously recorded seconds
  (1000x cross-lane disagreement). `execution_time` stays seconds (#1855, #1872).
- Declared objective orientation is authoritative everywhere: the schema-less
  name-guess fallback now matches whole tokens (no more `uptime` treated as
  minimize), warns whenever an orientation is guessed, and plain-list unknown
  names warn before defaulting to maximize (#1852, #1870).

### Fixed

- `best_metrics` returns the winner's replicate MEAN in aggregated/hybrid runs,
  matching `best_score`; result selection stamps `winning_trial_ids` and
  persistence round-trips them (save/load keeps the aggregated winner identity)
  (#1854, #1871, #1874).

### Added

- One-shot run-level warning when a config's outputs are empty/whitespace at a
  high rate — truncation/parsing/refusal signal (#1851, #1867).
- CONTEXT-mode phantom `best_config` warning covers the no-overlap case: a tuned
  knob that is neither a function parameter nor read via `get_config()` warns
  at decoration time (#1856, #1868).

### Dependencies

- json-repair 0.61.4 (#1875).

## [0.22.0] - 2026-07-14

Weighted-selection contract release (backfilled entry; tag `v0.22.0`).

### Changed

- **CONTRACT (owner-approved):** default/uniform-weight multi-objective runs —
  strategy presets included — return the weighted-aggregate winner as
  `best_config`, not the accuracy-argmax; terminal selection and the post-hoc
  weighted artifact agree (#1846, #1850).
- Trial "score" single-meaning: `Trial.score` is populated with the primary
  objective's value; when a custom `scoring_function` owns "accuracy", the
  builtin exact-match scorer is recorded as `metrics["exact_match_default"]`
  and `metrics["score"]` carries the optimization signal (#1845, #1849).
- `ObjectiveSchema` is threaded into every post-hoc `calculate_weighted_scores`
  call site, so declared minimize orientations are honored instead of
  name-pattern autodetection (#1846 follow-up, #1857).


### Changed (observability transport)

- `ObservabilityClient.flush(timeout=0)` and `close(timeout=0)` now perform an
  immediate poll rather than treating zero as the configured 30-second flush
  timeout. No deadline-exceeded warning is emitted for this intentional
  poll-style use. No-argument flush and close retain synchronous delivery.
- `items_pending` and transport `pending_items` now count both buffered and
  in-flight payloads, so a timed-out sender remains visible until it completes.
  `get_stats()` also exposes `oldest_inflight_age_seconds` to diagnose custom
  senders that do not return.

### Fixed

- Observability delivery keeps exactly one sender active, including after a
  bounded flush returns before its sender completes. A later flush waits for
  that sender within its own deadline before beginning another batch.
- Health callbacks run after transport locks are released, and batch-delivery
  failure events explicitly identify their batch (`item_count` and capped
  `trace_ids`) instead of implying one callback per payload.
- The atexit observability close is explicitly bounded by the default
  `flush_timeout` (30 seconds). This intentionally favors a bounded interpreter
  shutdown over guaranteed delivery of a very slow final backlog.

## [0.21.3] - 2026-07-11

### Added

- Additive SmartOps Planner V2 client and `traigent guidance` CLI with strict
  treatment/profile provenance, opaque decision execution, server-integrity-tagged structured
  resolution, explicit idempotent receipt submission, and lifecycle reopen
  commands.
  The existing `traigent next-steps` v1 surface remains unchanged.

### Fixed

- Correct the registered observability issue-list MCP wrapper so it matches the
  six-argument helper contract instead of raising a runtime ``TypeError``.
- Enforce Planner V2 treatment isolation even outside strict experiment mode;
  strict mode additionally rejects fallback and incomplete context.
- Validate exact action economics, implementation hash, attempt-bound argv,
  receipt scope, and live equal execution/lease expiries before presenting a
  resolved operation. The server integrity tag remains opaque to public clients.
- Describe rule parity and certified session-utility advantage without implying
  policy agreement or a product KPI guarantee, and validate reopen/receipt
  lifecycle transitions fail-closed.

- Declare `tenacity` as a dependency so litellm's retry helpers
  (`completion_with_retries`) work on a clean install (#1824).

## [0.21.2] - 2026-07-09

### Fixed

- **Backend session now finalizes on every failed exit path in the
  orchestrator, not just on success.** Previously a run that raised
  mid-optimization could leave its backend-tracked session open; finalize is
  now reached on every exit path (#1765, #1819).

## [0.21.1] - 2026-07-08

Session-aggregation and egress-hardening release: closes the finalize-path
gap left by 0.21.0's `@observe` metadata-only default and folds session
result submission into a single, sanitized path.

### Added

- Live-contract CI lane: schedule/dispatch runs are gated until prerequisites
  (a minted key, read from a private file rather than stdout) are met, and
  the lane validates `session_aggregation` payloads against a real backend
  before merge (#1815, #1817).

### Changed

- **`session_aggregation` rollup folded into `finalize`, replacing the dead
  `submit_result` shim.** Session objectives and cost now flow through one
  path instead of two (#1811).
- Budget cost backfill is now limited to completed trials, matching typed
  session objective/cost metrics (#1814, #1816).

### Fixed

- **SDK egress boundary hardened for `session_aggregation`.** `sdk_version`
  is bounded against a malformed override, scalar label fields and
  content-free map keys in the aggregation builder are bounded, label
  matching uses `fullmatch` (rejecting a trailing newline), and
  `statistical_significance` is sanitized before it leaves the SDK.

## [0.21.0] - 2026-07-08

Observability hardening release. Enterprise-grade privacy posture for the
`@observe` instrumentation plus latency/usage accuracy fixes across the
SDK, backend, and portal.

### Changed

- **BREAKING (behavioral): `@observe` is now metadata-only by default.** The
  decorator and `ObserveContext` no longer send function arguments or return
  values to the observability backend by default — only span metadata (name,
  type, timing, tags, session/environment, and token/cost fields you pass).
  To restore raw input/output capture, opt in per span with
  `@observe(..., content_mode="record")` or globally with
  `TRAIGENT_OBSERVABILITY_CONTENT=record`. Use `content_mode="redacted"` to
  emit redaction placeholders. This closes an egress path where prompt/response
  content left the process by default. **Migration:** if you relied on seeing
  prompts/outputs in the dashboard, set `content_mode="record"` on those spans
  (only for spans whose I/O is safe to store).
- Recorded span latency now measures only the wrapped function body. Previously
  the span start was stamped before SDK trace-setup work, so transport/setup
  overhead (tens of ms) was misattributed to application latency.
- Token and cost usage fields are nullable end-to-end (SDK DTO → backend schema
  and model → portal). Unknown usage now renders as `—` instead of a misleading
  `0` / `$0.0000`; a measured zero still renders as `0`. Completed generation
  spans with no usage log a one-time warning rather than implying auto-capture.

### Fixed

- Observability transport no longer blocks the calling application thread on
  batch-size flushes: sends run on a daemon flush thread, and payload
  redaction/serialization happen before acquiring the transport lock. An age
  timer stays armed as a backstop so a tail item is never stranded if the flush
  thread is in its death window when the next item arrives.
- Telemetry drops (queue full, oversized/non-serializable payloads, closed
  transport, failed batches) are no longer silent: each updates stats/errors and
  emits a `health_callback` event.
- Unknown `ENVIRONMENT`/`TRAIGENT_ENV` labels now log a warning (without leaking
  the raw value) instead of being silently ignored; a missing `session_id`
  renders as `—`.

## [0.20.1] - 2026-07-06

Patch release for the managed optimization dispatch fix wave and adjacent
SDK honesty/hardening fixes shipped on develop after 0.20.0.

### Changed
- Named smart optimization for managed-backend users now binds supported
  algorithm names (`bayesian`, `tpe`, `optuna`, `optuna_tpe`, and
  `optuna_random`) to the typed backend Optuna strategy and serializes
  `optimization_strategy` on session creation. Unsupported smart names such
  as `nsga2` and `cmaes` now fail before backend session creation with a
  capability message instead of creating an orphaned session or returning a
  misleading zero-trial result. (#1758, #1752)

### Fixed
- Dict-input evaluation now warns when metadata-only parameters are defaulted
  instead of silently accepting the defaulted shape. (#1756, #1746)
- Local run-log persistence preserves trial/configuration fidelity and keeps
  orchestrator builder compatibility. (#1757, #1747, #1748)
- CLI algorithm/model surfaces now match public behavior and remove unsourced
  Claude model guesses. (#1759, #1751)
- Callback failures derived from `BaseException` are contained without
  breaking optimization control flow. (#1760, #1749)
- Objective reporting now honestly records unmatched objective metrics instead
  of implying a measurement exists. (#1761, #1691)
- API-key validation failures are classified as auth/permission failures rather
  than generic backend/network errors. (#1762, #1754)
- Prior unreleased develop fixes since 0.20.0: public onboarding skills repo
  selection (#1737, #1623), early-stop decorator propagation (#1739, #1692),
  unpriceable OpenRouter cost handling (#1740, #1597), redaction fail-open
  tightening (#1742, #1649, #1650), exact ruff pin extraction in preflight
  (#1743, #1550), analytics insight value validation (#1744, #1662), and
  companion error message threading (#1745, #1885).

## [0.20.0] - 2026-07-05

Fail-closed hardening release. A systematic silent-failure audit of the
SDK↔backend integration (25 findings) closed the classes of error that were
being suppressed or silently degraded without telling the user, and added
reusable enforcement so they cannot silently recur.

### Fixed
- Metric/scoring-function exceptions no longer silently score an objective
  0.0: a failing objective metric now fails the trial (excluded from
  best-config selection) instead of fabricating a score; informational-metric
  failures are recorded as structured `metric_errors`. (#1722)
- CLI commands now return honest exit codes — `optimize`/`validate`/`check`
  exit non-zero on real failure (was always exit 0); `auth login`/`refresh`
  fail when credential persistence fails; `plan`/`next-steps` use stored
  credentials and fall back to localhost, not the prod cloud. (#1721)
- Decorator/session contract: `ExecutionOptions` now rejects misspelled option
  keys (was `extra="allow"`, silently swallowed); `@optimize(default_config=)`
  is now sent on the session-create wire (was materialized locally only);
  `validate_providers` docs corrected to the real standalone function. (#1723)
- Trial/result persistence made honest: failed-trial error messages now use the
  wire key the backend reads (`error_message`), so they are no longer dropped;
  a session rollup that was never transmitted is reported `persistence_status=
  "degraded"` instead of `"succeeded"`; measures-contract violations fail closed
  instead of submitting unvalidated metrics; weighted-score partial failures
  now record attempted/failed counts. (#1724)
- Warm-start visibility: seed drops are surfaced (drop-reason histogram +
  candidate count) instead of debug-logged and discarded; the seed cap keeps
  the most recent (not oldest) configs and signals truncation; a classic-REST
  seed-build error reports `degraded` instead of silently omitting warm-start.
  (#1725)
- `create_optimization_workflow` now raises on a missing `agent_id` /
  `experiment_run_id` (previously only `experiment_id` was checked). (#1726)
- Backend session finalization is retried before reporting failure. (#1730)

### Added
- Reusable silent-failure checkers (Phase D): a report-only, ratcheted
  AST lint that flags new swallowed/silently-substituted wire and cost
  failures in `traigent/cloud`, `traigent/cli`, and the pricing modules, plus
  unknown-parameter rejection tests pinning that public entrypoints reject
  unknown kwargs. (#1727)

## [0.19.3] - 2026-07-04

Hotfix: user-declared objective weights now reach the backend.

### Fixed
- `ObjectiveSchema` / ACL weights are now serialized to the backend at
  session creation as `{name, orientation, weight}` objective dicts.
  Previously only bare metric names crossed the wire, so backend-routed
  optimization silently equal-weighted all objectives and the portal
  showed "0 weights / optimization objective: not reported" with a
  0/80/20 display fallback. Pre-existing in all prior releases; the
  backend counterpart mirrors the declared objectives into the run
  metadata the portal reads. (#1715, #1716; TraigentBackend#1987)

## [0.19.2] - 2026-07-04

Multi-run analytics release: agents can now read the experiment-group
cohort — one aggregated, source-preserving table of results across runs
for the same agent + dataset.

### Added
- Three analytics MCP tools exposing the experiment-group cohort
  endpoints: `analytics_list_experiment_groups`,
  `analytics_get_experiment_group`, and
  `analytics_list_experiment_group_configuration_runs` (one row per
  configuration-run across the cohort's runs, carrying `configuration`,
  `measures`, status, `trial_number`, and source ids). Rows remain
  individual source runs — grouped, never merged or deduped by config
  hash. (#1707)
- Server/tool parity guard: every `ANALYTICS_TOOL_NAMES` entry must be
  registered on the FastMCP server, so a defined-but-unregistered tool
  can no longer ship silently. (#1707)

### Fixed
- `traigent next-steps` now honors `TRAIGENT_BACKEND_URL` /
  `TRAIGENT_API_URL` — the `--backend-url` option previously ignored the
  documented environment variable and silently fell back to
  `http://localhost:5000`. Wiring and help text now match
  `traigent plan`. (#1707)

## [0.19.1] - 2026-07-03

No-silent-legacy hardening release: five classes of silent failure now either
work correctly or fail loudly.

### Fixed
- `ObjectiveSchema` weights now govern `best_config` selection for grid/random
  runs via observed-range (min-max, orientation-aware) weighted scoring;
  per-trial `metrics["score"]` is populated and post-hoc
  `calculate_weighted_scores` uses the same scorer. Flipping weights
  0.9/0.1 ↔ 0.1/0.9 on an accuracy/cost tradeoff now flips the winner. (#1682)
- `warm_start_transfer` returned in the session-create response now reaches
  `result.metadata` (previously dropped; runs reported `no_seed_configs` from
  valid cloud-tracked priors). An explicit `warm_start_from` that applies 0
  seeds emits a warning naming the refusal reason. (#1683)
- Dataset file-not-found errors name the resolution rule
  (`TRAIGENT_DATASET_ROOT` vs cwd), the registry-resolved path, and the exact
  candidate tried — the doubled-path case is self-diagnosing. (#1684)

### Changed (fail loud instead of silent)
- Smart algorithms (`bayesian`, `tpe`, `cmaes`, `nsga2`, `optuna*`) raise an
  actionable error when the managed cloud path cannot execute them, instead of
  returning a silent 0-trial COMPLETED result with `best_config=None`. Runtime
  `optimize(algorithm=...)` smart overrides re-resolve to cloud-required
  policy (no silent local fallback). (#1681)
- `.optimize()` rejects decorator-only arguments at call time with a
  move-it-to-the-decorator `TypeError` — `warm_start_from` and 39 sibling
  options were previously swallowed silently. (#1683)
- Deprecated `execution_mode` selectors (notably `"edge_analytics"`) raise
  `ConfigurationError` with `algorithm=` + `offline=` migration guidance on
  every entry path (decorator, `initialize`, `TraigentConfig`, client) —
  previously a silent 0-trial run. On the wire, `metadata["mode"]` now carries
  the canonical `local`/`hybrid`/`hybrid_api` vocabulary. (#1684, #1393)
- Nonpositive cost limits raise at configuration time; a budget-gate block
  logs "budget gate blocked N planned trials (estimated $X > limit $Y)"
  instead of silently completing with 0 trials. (#1684)
- Flagship multi-objective examples and docs migrated off removed/deprecated
  parameters (`execution_mode`, `budget_limit`). (#1684)

## [0.19.0] - 2026-07-03

### Added
- `SemanticSaturationStopCondition` rebuilt from the shipped schema plan
  (FR-SDK-SEMANTIC-SATURATION-V1).
- Surrogate (pre-screen) evaluator: a cheap second scorer over captured
  outputs, with an e2e co-evolution demo in mock mode.
- Smart-pruning producer wired end-to-end: per-example pruning is reachable
  from the SDK, with real per-example accuracy threaded into pruning progress
  and live-e2e-confirmed correctness/durability fixes.
- `list_sessions()` with typed `SessionSummary`; `delete_session` defaults to
  non-destructive and `cascade=True` now calls the backend DELETE.
- Experiment group analytics client.

### Changed
- Deprecation warnings for the legacy session contract and the
  `edge_analytics` wire value (now `local`).
- Self-describing default experiment names.
- Real streaming token-cost accounting with a plausibility clamp on
  self-reported costs; `budget.max_cost_usd` is sent on typed session create
  so the backend cost cap arms.

### Fixed
- Abort on systematic provider failures instead of reporting fake
  convergence; fail fast when the optimizer is unavailable instead of
  hanging.
- Offline-sync finalization is status-aware and skips terminal non-COMPLETED
  experiments; sync CLI surfaces terminal-skip warnings.
- Trial-results table no longer double-scales 0-100 metrics; cost capture
  works when the config has no `model` key.
- `FunctionDescriptor` identity, metric batching, and audit-alert
  ratchet-surfaced bugs.

### Security
- `RestrictedUnpickler` pinned to a precise (module, name) allowlist,
  closing a pickle deserialization RCE vector.
- CLI login rate limiting enforced; file-read containment for CWE-23.
- Sensitive tuned config values are redacted on the privacy-mode submission
  path; safety-sensitive-key blocking is non-bypassable on best-config
  drift; CI-approval token expiry compared in UTC.

## [0.18.0] - 2026-06-27

### Added
- Added a no-content-egress cloud-brain canary test that captures serialized
  session, next-trial, metrics, and finalize payloads and asserts dataset
  example content never crosses the backend boundary.

### Changed
- Rewrote execution-mode guidance around `algorithm` and `offline`: cloud-first
  `auto`, explicit local `grid`/`random`, zero-egress offline mode, result
  provenance, and legacy selector deprecations.

### Removed
- Removed public pruner exports: `CeilingPruner`, `CeilingPrunerConfig`,
  `StatisticalInferiorityPruner`, and `StatisticalInferiorityPrunerConfig`.
- Dropped the `optuna` runtime dependency.
- Removed `register_optuna_optimizers` and the legacy Optuna feature flag/env
  var (`OPTUNA_ROLLOUT`, renamed during the managed-routing migration).
- Smart algorithms (`bayesian` and the Optuna family) now route to the Traigent
  cloud; the local SDK supports `grid` and `random` only.
- Removed 7 production-dead internal modules (`config_builder`,
  `llm_processor`, `refactoring_utils`, `service_registry`, `event_manager`,
  `langchain/discovery`, empty `telemetry` package) and their tests.

### Fixed
- Per-config `cost` metric is now wired to the authoritative `total_cost`, so
  the `minimize cost` objective is no longer inert and the portal no longer
  shows `$0` per config on a real paid run; a model unpriced at runtime is
  surfaced on the result (and fails closed under
  `TRAIGENT_STRICT_COST_ACCOUNTING`).
- `traigent sync` / `traigent local sync` no longer fail every completed
  session with `409 EXPERIMENT_HAS_NO_RUNS`; sync now creates the experiment
  `PENDING`, uploads runs, finalizes to `COMPLETED`, resumes idempotently, and
  returns a non-zero exit on failure.
- Runtime `optimize(algorithm="grid"|"random")` with a portal key now stays
  local and exhaustive instead of routing to the cloud sampler.
- `traigent quickstart` runs on a bare install (uses base `litellm`, not the
  `integrations` LangChain extra) and fails closed when no trial succeeds.
- `ObjectiveDefinition` fails closed on unimplemented normalization strategies
  (`z_score`/`robust`) instead of silently behaving like `min_max`.

### Dependencies
- Bumped `langsmith` 0.8.3 → 0.8.18 and `pydantic-settings` 2.14.1 → 2.14.2.

## [0.14.1] - 2026-06-19

### Fixed
- **Cloud session creation HTTP 400 resolved.** `_typed_configuration_space()` now
  normalizes scalar fixed values (e.g. `temperature=0.0`) to single-choice categoricals and
  infers `"float"`/`"int"` types for untyped range dicts (e.g. `{"low": 0.0, "high": 1.0}`).
  Previously these passed through to the backend un-typed, triggering `VALIDATION_ERROR`
  and silent fallback to local-only mode (`cloud_url=None`).

## [0.14.0] - 2026-06-19

### Added
- **Composite telemetry rides the measures channel.** `composite_measures(run)`
  (`traigent.knobs.telemetry`, re-exported from `traigent.knobs`) flattens a composite
  run's RFC 0002 §3.10 content-free telemetry — `escalation_rate`, `stage_selected`, and
  the per-gate `gate_margin_pass_rate` map — into flat, identifier-safe, numeric-only keys
  (e.g. `composite_escalation_rate`, `composite_stage_selected`,
  `composite_gate_0_margin_pass_rate`). Merge it into the metrics your decorated function
  returns and the `composite_*` keys ride the existing per-trial measures wire channel as
  ordinary numeric metrics — no new wire surface. Keys are capped with headroom below the
  backend `MeasuresDict` 50-key ceiling (truncated deterministically with a logged warning,
  never raised mid-trial), and the output is content-free by construction (the adapter reads
  `run.measures` only, never `run.output`). New docs page
  `docs/concepts/composite-knobs.md` covers the pattern catalog, executing a composite,
  certified selection with a `binary_cascade`, and telemetry-to-measures; runnable offline
  example at `examples/advanced/composite-knobs/composite_telemetry.py`.

### Changed
- **Timing metrics now emit canonical millisecond keys** (#1225). Model latency is
  reported as `response_time_ms`, evaluation wall time is reported as
  `execution_time_ms`, and execution duration is no longer copied into
  `response_time_ms`. Legacy seconds keys `model_response_time` and
  `function_duration` remain populated for one minor-version compatibility window;
  remove them after the next minor once downstream dashboards have migrated.
- **Unpriced models now block instead of warn-and-continue.** When a real run includes
  models with no known pricing, the SDK now requires explicit confirmation: interactive
  terminals get a blocking prompt; non-interactive runs fail closed before any trial.
  Pre-approve with `cost_approved=True` (must be a real boolean) or
  `TRAIGENT_COST_APPROVED=true` (exact value), or supply custom pricing via
  `TRAIGENT_CUSTOM_MODEL_PRICING_JSON`/`_FILE`. `TRAIGENT_STRICT_COST_ACCOUNTING=true`
  still hard-fails without prompting; mock runs are unaffected.

### Removed
- **`BudgetStopCondition` class removed.** The class is no longer exported from any
  public module. Replace usage with `cost_limit=<value>` in `.optimize()` calls, or
  use `metric_limit=<value>` + `metric_name=<name>` for metric-based stopping.
- **`TRAIGENT_TRACES_ENABLED` environment variable removed.** The deprecated plural-form
  alias is no longer read. Use `TRAIGENT_TRACE_ENABLED=true` (singular) instead. Setting
  the old variable will have no effect and tracing will remain disabled.
- **`OptimizedFunction.config_space` property removed.** The property has been removed
  from the public API. Access the configuration space through the `TVLParameterAgent`
  interface or via decorator introspection helpers.
- **`strategy=` non-preset alias removed.** Passing an unrecognized string to `strategy=`
  in `.optimize()` now raises `ValueError` immediately rather than falling back silently.
  Use one of the documented preset names.
- **`budget_limit`, `budget_metric`, `budget_include_pruned` runtime override keys
  removed.** Passing any of these as keyword arguments to `.optimize()` now raises
  `TypeError`. Migrate to `cost_limit=<value>` for cost-based stopping, or
  `metric_limit=<value>` + `metric_name=<name>` for metric-based stopping.

## [0.12.0] - 2026-06-06

### Added
- **Content-logging opt-out for optimization logs** (#1069). `TRAIGENT_LOG_EXAMPLE_CONTENT=false`
  (or `OptimizationLogger(..., log_example_content=False)`) keeps per-trial ids and metrics on
  disk while omitting the per-example `query` / `response` / `expected` content — without having
  to enable full privacy mode. Defaults to on for DX. The logger now also writes a `.gitignore`
  (`*`) into the log root (`./.traigent/optimization_logs/` by default) so prompt/response
  content isn't accidentally committed, and `docs/api-reference/telemetry.md` documents the
  default location, what is persisted, and that on-disk redaction covers structured PII only.

- **Onboarding CLI** — `traigent onboard`, `traigent auth device-login`, `traigent quickstart`,
  and `traigent first-prompt --agent claude|cursor|codex`. (Backfilled 2026-08-14; previously
  recorded only as a "New in 0.12.0" note in the getting-started guide.)
- **Stdio MCP server** — `traigent mcp serve` exposes the SDK's MCP server to coding agents over
  stdio. (Backfilled 2026-08-14, same provenance.)
- **Agent workflow spans** — `add_agent_span()` records user-defined agent spans; see
  `docs/api-reference/telemetry.md`. (Backfilled 2026-08-14, same provenance.)

### Removed
- **Breaking in 0.12.0:** removed Python-orchestrated JavaScript optimization through the temporary JS bridge. `ExecutionOptions.runtime`, all `ExecutionOptions.js_*` fields, `traigent.bridges.*`, and `traigent.evaluators.JSEvaluator` are no longer available. JavaScript/TypeScript users should migrate to native `@traigent/sdk` optimization with `optimize(spec)(agentFn)` and `await wrapped.optimize(...)`; see the JS SDK's `docs/getting-started/minimal-integration.md` and `docs/MIGRATION_FROM_PYTHON.md`.

### Fixed
- **`BenchmarkClient` now attributes generation to the active project** (#1066). It read
  `TRAIGENT_PROJECT_ID` but applied it to the bare `/api/v1` root, which `scope_api_path`
  leaves unrewritten — so `generate_sync` posted to the unscoped `/api/v1/datasets/generate`
  and the benchmark was not project-scoped (a tenancy / data-isolation gap for multi-project
  tenants). With a project set it now targets the project-scoped backend route
  `POST /api/v1beta/projects/{id}/benchmarks/generate` (the `/datasets/generate` alias is not
  project-scoped on the backend; the project-scoped generate route is registered under
  `benchmarks`). With no project set, behavior is unchanged.

### Security
- **Standalone backend clients now honor `TRAIGENT_OFFLINE_MODE`** (#1068). Seven publicly-exported clients — `EvaluationClient`, `PromptManagementClient`, `EnterpriseAdminClient`, `ProjectManagementClient`, `CoreMetricsClient`, `BenchmarkClient`, `ExampleInsightsClient` — previously ignored offline mode and performed outbound HTTP (carrying evaluator definitions, prompt text, tenant/admin records, per-example features) even with `TRAIGENT_OFFLINE_MODE=true`, breaking the documented air-gapped guarantee. They now **fail closed** at the request boundary with a clear `OfflineModeError` (new, `traigent.utils.error_handler`) via the shared `raise_if_backend_offline()` guard — so a caller learns the request was deliberately blocked instead of silently leaking off-box. Behavior is unchanged when offline mode is off.
- SDK auth and security policy checks now use `treat_as_production_policy()`, which treats unset or unknown environment names as production-safe by default. Local development JWT validation and mock password auth now require an explicit non-production environment such as `ENVIRONMENT=development` or `TRAIGENT_ENV=development`.
- Bump `litellm` floor from `>=1.83.0` to `>=1.83.7` to fix [GHSA-xqmj-j6mv-4862](https://github.com/BerriAI/litellm/security/advisories/GHSA-xqmj-j6mv-4862) — prompt-template SSTI in `POST /prompts/test` that could run arbitrary code in the LiteLLM Proxy process. 1.83.7 renders templates in a sandboxed Jinja environment.
- Bump `langchain-core` floor `>=1.2.22` → `>=1.2.28` (CVE-2026-40087 — improper element neutralization in templates).
- Bump `langchain-openai` floor `>=0.3.30` → `>=1.1.14` (GHSA-r7w7-9xr2-qq2r — SSRF). Major-version-line bump; lock currently resolves to 1.2.x.
- Lock-only bumps for transitive deps to clear Aikido CVEs: `fonttools` 4.60.1 → 4.62.1 (CVE-2025-66034), `langgraph-checkpoint` 3.0.0 → 4.0.2 (CVE-2026-27794, unsafe deserialization → RCE), `filelock` 3.20.0 → 3.29.0 (CVE-2025-68146, CVE-2026-22701), `sqlparse` 0.5.3 → 0.5.5 (GHSA-27jp-wm6q-gp25), `pygments` 2.19.2 → 2.20.0 (CVE-2026-4539). Two further uv.lock advisories — `ragas` (CVE-2026-6587, SSRF) and `diskcache` (CVE-2025-69872, code injection) — have no upstream patch yet and remain open; tracked separately.

### Migration notes
- **`langgraph-checkpoint` 3.x → 4.x:** the 4.0 release drops default deserialization of payloads serialized with the legacy `"json"` serde mode. Users running `langgraph` with a persistent checkpoint saver (SQLite, Postgres, Redis, etc.) whose stored state contains JSON-format blobs will see deserialization failures unless they configure `serde` with an explicit `allowed_json_modules` list. Traigent does not bind `langgraph-checkpoint` directly — it arrives transitively through the `langgraph` dependency — so this only affects projects that also use `langgraph` checkpointers in their own code. See [CVE-2026-27794](https://github.com/langchain-ai/langgraph/security/advisories) for the underlying RCE that motivated removing the default.

### Changed
- **CI approval gate:** running `optimize()` in local/offline mode within a CI
  environment now requires explicit approval via `TRAIGENT_RUN_APPROVED=1`.
  `TRAIGENT_MOCK_LLM` no longer bypasses this gate — mock and offline runs in
  CI are intentionally included (a purpose-built approval signal replaces an
  env-var bypass of a security control). Cloud-mode runs are unaffected.
  Migration: set `TRAIGENT_RUN_APPROVED=1` in CI for legitimately-approved
  runs.
- **Strict evidence modes now fail closed in promotion** (#1103,
  FR-SDK-FAIL-CLOSED-PROMOTION-V1). When a TVL promotion policy declares a strict
  evidence mode — `require_calibration.enabled: true` or `chance_constraints` —
  the verdicts *no decision*, *insufficient samples*, and *gate exception* now
  WITHHOLD promotion instead of silently falling back to the permissive simple
  comparison, and the terminal selector returns either the gate-certified
  incumbent verbatim or an explicit no-winner result
  (`reason_code="NO_CERTIFIED_SELECTION"`, empty `best_config`,
  `best_score=None`) instead of re-deriving a winner by raw score.
  **Behavior change for existing specs that already declare
  `chance_constraints`:** runs whose evidence never certifies a winner now
  return the explicit no-winner result; no best config is applied or
  snapshotted, so `export_best_config()` raises `ConfigurationError` instead
  of exporting an uncertified config. Runs with certified winners, and all
  specs without strict declarations, are unchanged. First-trial incumbency
  counts as initialization, not certification.
- **Dual-licensed** under `AGPL-3.0-only OR LicenseRef-Traigent-Commercial`: declared the SPDX
  license expression in package metadata (PEP 639 via `setuptools>=77`), added `license-files`,
  per-module SPDX headers, and `COMMERCIAL-LICENSE.md`; aligned `NOTICE`, `README`, and
  `DISCLAIMER`. Commercial terms remain available under separate agreement; see
  `COMMERCIAL-LICENSE.md` and `CONTRIBUTOR-LICENSING.md`. No version bump in this change.
- Agent platform helpers now distinguish executable platforms from configuration-mapping-only platforms: `get_supported_platforms()` reports only executor-backed platforms, while `get_mapping_platforms()` returns all registered mappings.
- Agent executors without real cost-estimation support now raise `NotImplementedError` instead of returning an authoritative-looking zero-cost estimate.
- Langfuse trace metrics now include an `observations_partial` numeric flag in `to_measures_dict()` when observation pagination returns incomplete metrics.
- `OptimizationJob.wait()` now raises `PlatformCapabilityError` with an actionable
  experimental-feature message instead of `NotImplementedError`. This is an
  intentional public exception-type change to remove a concrete public
  `NotImplementedError` stub; callers that handled the old error should catch
  `PlatformCapabilityError` or `TraigentError`.
- Cost enforcement invariant checks now treat the cost-limit bound as an admission-time permit rule. `assert_invariants()` still detects stranded permits and reservation drift, but it no longer flags valid post-trial actual-cost overruns while other admitted permits remain in flight.
- `metric_limit` in parallel mode is evaluated after each batch and may overshoot by up to `parallel_trials - 1` trials; use `cost_limit` when a hard spend bound is required.
- Deprecated `budget_limit` stop-condition aliases now report `OptimizationResult.stop_reason="metric_limit"` instead of `"cost_limit"`. Use `cost_limit` for hard USD spend control and `metric_limit` with `metric_name` for soft cumulative metric stopping.
- Built-in hypervolume convergence now reports `OptimizationResult.stop_reason="convergence"`; arbitrary custom stop conditions still report the generic `"condition"` reason unless explicitly mapped.

### Fixed
- Trial tenants now pass quota checks until `trial_ends_at` and are blocked after expiry.
- Unsupported hybrid keep-alive now marks the session status as `unsupported` instead of treating every tracked session as alive.

## [0.11.4] - 2026-04-04

### Fixed
- Mock mode reported 0% accuracy when callers passed custom `metric_functions` because the mock evaluator returned a constant value that didn't satisfy the user-provided metric closure. The mock now honors registered `metric_functions` so mock-mode optimizations produce non-trivial scores (#649).

## [0.11.3] - 2026-04-04

### Changed
- Release-prep version bump on top of 0.11.2; no user-visible behavior change. Published to PyPI at 2026-04-03T22:27:47Z (2026-04-04 local release date) to align metadata with the next-patch release pipeline.

## [0.11.2] - 2026-04-01

### Fixed
- Quickstart accuracy always 0% with real LLMs - add system prompt for concise answers and use contains-match instead of exact-match (#642)
- CI publish verification retry improvements (#640)

## [0.11.1] - 2026-04-01

### Fixed
- Quickstart fails when run from any directory other than project root - set `TRAIGENT_DATASET_ROOT` to package directory (#636)
- PyPI publish verification broken pipe - save curl response to file instead of piping (#635)
- Consistent `resolve()` for dataset path in quickstart

## [0.11.0] - 2026-03-30

### Added
- **DeepEval metric integration** - `DeepEvalScorer` bridges DeepEval metrics into Traigent's `metric_functions` system
- **Rich results table** - Formatted ASCII table with box-drawing characters for optimization output
- **Interactive vendor error handling** - Pause/resume prompts on rate limits and budget exhaustion
- **Evaluation kwargs** - Configurable per-evaluation parameters for hybrid wrapper service
- **Run labeling** - Optional `run_label` on `OptimizationResult` for experiment tagging
- **Session creation circuit breaker** - Graceful fallback when backend is unreachable
- **RAG walkthrough demo** - New `walkthrough/demo/optimize_rag.py` example

### Changed
- Default backend URL changed from `localhost:5000` to `https://portal.traigent.ai` - SDK devs should set `TRAIGENT_BACKEND_URL=http://localhost:5000` explicitly
- `ExperimentRunDTO.status` default changed from `"pending"` to `"not_started"`
- `HybridEvaluateRequest.config` type narrowed from `dict[str, Any]` to `dict[str, ScalarValue]` (`config` is now a deprecated alias for `kwargs`)
- Keyring credential storage removed in favor of file-only storage (`~/.traigent/credentials.json` with `0600` permissions) to avoid macOS Keychain prompts
- Schema validator package renamed from `optigen_schemas` to `traigent-schema`

### Removed
- **`benchmark_id` from `HybridExecuteRequest` and `HybridEvaluateRequest`** - Breaking change for external hybrid service consumers
- **`benchmarks_revision` from hybrid request DTOs**
- `hello.py` replaced by `hello_world.py`
- `traigent/experimental/` package (simple_cloud platforms)
- `traigent/conftest.py` (moved to `tests/conftest.py`)

### Fixed
- Credential file write TOCTOU race fixed with atomic `os.open()` + mode `0o600`
- Credential file read now verifies and tightens permissions if overly permissive
- Auth rejection log spam suppressed with instance-scoped deduplication at DEBUG level
- `pydantic` added to core dependencies
- `traigent-schema` made optional for public installs
- Missing `aiohttp.ClientTimeout` added to `DatasetConverter` and OAuth2 sessions
- Vendor error classification anchored to contextual patterns (`"status 429"` instead of bare `"429"`)
- `_safe_copy` in DeepEval integration now raises `TypeError` instead of silently returning shared mutable instance
- Silent `except Exception: pass` in `_finalize_optimization` replaced with debug logging
- Dead methods removed from orchestrator (`_check_batch_vendor_failures`, `_maybe_pause_on_cost_limit`, `_handle_vendor_pause_in_loop`)

### Breaking Changes
- `create_session()` return type changed from `str` to `SessionCreationResult` dataclass.
  `SessionCreationResult.__str__` returns the session ID so most existing code continues
  to work without changes, but explicit `isinstance(result, str)` checks will need updating.

  **Before (v0.10.x):**
  ```python
  session_id: str = create_session()
  ```
  **After (v0.11.0+):**
  ```python
  result = create_session()
  session_id: str = result.session_id   # explicit
  # or: str(result)                      # via __str__
  ```
- `HybridExecuteRequest` and `HybridEvaluateRequest` no longer accept `benchmark_id` parameter
- Default backend URL is now cloud instead of localhost

## [0.10.0] - 2026-02-07

### Added
- **LangChain/LangGraph native callback handler** - Native instrumentation for LangChain and LangGraph workflows via `TraigentCallbackHandler`
- **Langfuse observability bridge** - Integration with Langfuse for unified observability across platforms
- **Namespace parsing utilities** - Agent namespace extraction from span names for multi-agent optimization
- **Agent-specific metrics utilities** - Automatic per-agent metric aggregation for multi-agent workflows
- **Workflow traces visualization** - Graph-based visualization of multi-agent workflow execution
- Multi-agent parameter and measure mapping system
- `AgentConfiguration` types for explicit agent groupings
- `agent` parameter on `Range`, `Choices`, `IntRange` classes
- `agent_prefixes` for prefix-based agent inference
- TVL support for `agent` field on tvars
- Content scoring and data integrity improvements
- Pre-rendered architecture diagram (replaces inline Mermaid)
- Click-to-play demo thumbnails with animated SVG playback

### Changed
- **Root directory reorganization** - Consolidated 40+ root items to ~14
- Moved `baselines/` to `configs/baselines/`, `runtime/` to `configs/runtime/`
- Consolidated `mypy.ini` and `pytest.ini` into `pyproject.toml`
- Backend session metadata now includes `agent_configuration`
- Improved type safety across API types
- Improved node context restoration on chain end to prevent metric misattribution
- README trimmed ~30% with all examples fixed to include required params

### Fixed
- Agent ID validation to fix edge cases in multi-agent workflows
- Mock mode metrics simulation for cost and accuracy in demos

## [0.9.0] - 2025-01-09

### Added
- Core optimization decorator (`@traigent.optimize`)
- Grid, Random, and Bayesian optimization strategies
- TVL (Traigent Variable Language) specification support
- LangChain and DSPy integration adapters
- Edge analytics execution mode
- Cloud and hybrid execution modes
- Privacy-preserving optimization mode
- Parallel trial execution support
- Stop conditions (plateau detection, max trials)
- Plugin architecture for extensibility

### Changed
- Refactored plugin architecture for modularity

### Security
- JWT-based authentication for cloud operations
- Input validation and sanitization
