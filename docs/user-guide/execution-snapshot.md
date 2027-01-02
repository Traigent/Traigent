# Storing the execution snapshot

An execution snapshot is one verifiable bundle of everything an optimization
used: the evaluation dataset rows, the configuration and configuration space,
the agent's source, prompts and tool definitions, the evaluator's source, the
environment, the run settings and trials, and your uncommitted git changes
(unless you turn that off). It is written to storage **you own** (by default a
folder on your machine; or a local directory, an S3, Google Cloud Storage or
Azure Blob container, or a private GitHub repository you choose) and can be
verified later.

**Every run through `optimize()` is snapshotted unless you turn it off.**

## On by default

With nothing configured, a run stores its snapshots in the folder `execution-snapshots`
under the SDK's local storage path:

1. `local_storage_path` of the function, when you set it;
2. else `$TRAIGENT_RESULTS_FOLDER`;
3. else `~/.traigent`, so `~/.traigent/execution-snapshots`.

**The dataset rows, prompts and source of your agent and evaluator are stored
there in clear text.** Only well-known credential formats are left out. A folder
the SDK creates is private to your user (`0700`, files `0600`, where the
platform has these modes), and an existing default folder of yours with wider
permissions is narrowed to `0700`. The folder gets a `.gitignore` containing `*`, so one
inside your repository is never untracked content. The first snapshot of a
process logs one `INFO` line saying so; `result.snapshot_ref.locator` gives the
path. A store's `repr`, the SDK's warnings and its errors never show a folder,
bucket, account or repository: ask for `store.locator()` when you need it.

**A run connected to Traigent therefore sends the snapshot links by default**
(IDs, status and reason codes, never content): see
[What a connected run sends](#what-a-connected-run-sends).

A default folder that is itself a symbolic link is not used (a symlinked home
or results folder is fine). A folder that is refused, or cannot be created or
written, never changes the run:
`result.snapshot_status` is `unavailable` and one warning is logged.

### Turn it off

For one function:

```python
@traigent.optimize(..., execution={"snapshot_store": False})
def my_agent(question): ...
```

Everywhere:

```bash
export TRAIGENT_SNAPSHOTS=off   # also 0, false or no, in any case
```

A value of `TRAIGENT_SNAPSHOTS` that is not recognised (`on`, `1`, `true` and
`yes` leave snapshots on) also turns them off, with one warning. A store you
pass as `snapshot_store` is always used, whatever the variable says.

Turning off `TRAIGENT_LOG_EXAMPLE_CONTENT` (`false`, `0`, `no`, `off` or empty),
which keeps example content off the disk, turns the default snapshots off too,
with one `INFO` line. `TRAIGENT_SNAPSHOTS=on` does not override it; a store you
pass is still used.

`privacy_enabled=True` turns the default snapshots off too, and so does the
`TRAIGENT_PRIVACY_MODE` environment variable set to anything but `0`, `false`,
`no`, `off` or empty (any case); a store you pass is still used.

When off,
nothing is captured, written or sent.

Decorating an optimized function again keeps its `snapshot_store` (with its
`snapshot_certificate` and `snapshot_g1_deadline_days`),
`snapshot_uncommitted_files` and `privacy_enabled`, unless the outer decorator
sets its own. `privacy_enabled=True` on an outer decorator turns an inherited
store off; the environment variables treat an inherited store as a passed one.

### Delete it

**Nothing is cleaned up automatically**, and every run adds to the folder.
Delete it whenever you like (`rm -rf ~/.traigent/execution-snapshots`); you can then no
longer restore or compare the runs it held. To keep some of them, see
[Free up space](#free-up-space).

## What is stored by default

A snapshot holds your dataset rows, configuration, prompts, the source of your
agent and evaluator, your lockfile and install metadata, and the project's
Python files the run loaded **exactly as they are on disk, committed or not**.
It goes only to the snapshot store (the default folder, or the one you
choose), and
**anyone who can read that storage can read all of it**. A file holding a
well-known credential format is left out; other private text is not detected.

Other committed files, such as a prompt file your agent reads, are **not**
stored. The commit pins them: the snapshot records their number, paths and git
blob IDs in `agent/git.json` (up to 1000 names, then only the number; the file
names stay in your storage) and stays `complete` while they match the commit.
`traigent checkout` and the restored README say how many there are and which to
take from the commit. **The commit must still be reachable**: a squashed or
never-pushed commit can disappear, and those files with it. A changed or staged
file that is not stored makes the snapshot `partial`, as does an untracked one
git does not ignore, or having no commit at all.

`traigent snapshot-diff` compares these files by blob ID when the two commits
differ, and says `cannot tell` when it cannot (a cut list, or a snapshot without
one).

To leave out uncommitted work, set `snapshot_uncommitted_files` to `False`:

```python
execution={"snapshot_uncommitted_files": False}  # with any snapshot store
```

(`build_execution_snapshot` takes `capture_uncommitted_files=False`.) Then every
project file git does not track, or that differs from the commit, is left out,
and with it the source and state of any function defined in one. The snapshot is
`partial` and says so. If git cannot be read, every project file counts as
uncommitted. Values the run used (dataset, configuration, declared prompts,
metric names, which are the keys of `metric_functions`, and trial scores) are
still stored.

Nothing in `traigent.snapshot` contacts Traigent. The snapshot is built and
stored on your side. A run that is connected to Traigent does send which
snapshot IDs belong to it: see [What a connected run sends](#what-a-connected-run-sends).

## Store them somewhere else

```python
from traigent.snapshot.backends import LocalDirStore


@traigent.optimize(..., execution={"snapshot_store": LocalDirStore("/data/snapshots")})
def my_agent(question): ...


result = my_agent.optimize_sync(max_trials=10, random_seed=7)
result.snapshot_start_ref  # captured before the first trial
result.snapshot_ref  # captured after the run, with the trials
result.snapshot_status  # "complete", "partial" or "unavailable"
result.snapshot_reasons  # why it is not complete (closed codes, below)
result.snapshot_start_status, result.snapshot_start_reasons  # the first capture
```

The snapshot's content never leaves your storage, and it never blocks or fails a
run: an incomplete capture is marked `partial`, and if capturing or writing
raises, one warning is logged and the status is `unavailable`. These result
fields are not saved with the result.

A snapshot is written before the first trial and again after the last one, before
a connected run's session is closed, in the run's own process. A slow or stalled
remote store therefore delays the run, by at most 300 seconds for each of the
two (`traigent.snapshot.CAPTURE_PHASE_SECONDS`). After that the store calls end
with `deadline_exceeded`, the run goes on, and the result shows the snapshot as
`unavailable` or `partial`. A run that fails has no end snapshot.

### What a connected run sends

A run connected to Traigent (it has a server-issued run ID) sends two small
links, one for each snapshot, so that the run can be found and checked later.
Each holds only:

- the phase (`start` or `end`) and the snapshot ID (the manifest digest);
- the status (`complete` or `partial`) and the reason codes below;
- on the start link of a rerun, the reference of the run it was restored from.
  It is read from `traigent-checkout.json` in the current working directory only.
  When one is attached, an info log line names the file. The file stays after the
  rerun, so a later, unrelated run started in that directory gets the same
  parent: delete the file to stop this.

No content, storage location, file name, count or free text is sent. An offline
run, or a run without a run ID, sends nothing, and no link is sent for a
snapshot that could not be captured. The links follow the same egress settings as
the rest of the run.

Some cases send less than both links:

- Certificate mode (`snapshot_certificate`) sends only the start link.
- A run that raises sends no end link.
- The end snapshot is taken before completion callbacks run, so an
  `on_optimization_complete` callback can still change the returned result
  afterwards.

A link that fails never changes the run: it is tried at most twice, with the same
body, for at most 10 seconds in total, then one warning is logged. When both links
of a run fail in the same way, the warning is logged once for the run. The outcome
is kept on the result, locally:

```python
result.snapshot_start_link_status  # "recorded", "conflict", "unknown",
result.snapshot_end_link_status    # "not_recorded", or None: no link applied
```

`conflict` means the link was refused: a different one is already recorded for
that phase, or the run is already closed. `unknown` means no readable answer
arrived in time, so Traigent may or may not have recorded the link.
`not_recorded` means it was not stored: the capture or the preparation of the
link failed, or Traigent refused it.

A snapshot lets you restore **the same inputs, not identical outputs**: the
deployed model, its sampling, and anything your agent reads that is not listed
here can still differ.

`complete` means there are no reasons. The start capture has no trials yet, so
they count only after the run. The end status and reasons include the start's: a
gap before the first trial (for example a lockfile added during the run) stays
one. A built-in evaluator is identified by the SDK
version and the objectives, and is not a reason.

A start snapshot that could not be captured or stored does not stop the end one.
The end snapshot is stored, recorded and linked with its own status, and the
result alone says `partial` with `START_NOT_CAPTURED`. That code is in no record
and no link: the missing start says the same, and `traigent checkout` warns
about it. (Certificate mode refuses to start instead.) The codes of a snapshot:

| Code | Meaning |
|------|---------|
| `AGENT_SOURCE_UNAVAILABLE` | The agent source or a project helper file could not be captured, or code the agent uses is not stored: a declared `helper_modules` entry, or a loaded module outside the project that is not installed (an editable install, an extra `sys.path` entry, a zip file, also one inside the project; installed means below a `site-packages` folder or the prefix of the running interpreter, not merely in a folder of that name; a module of the standard-library folder that the standard library does not have is not part of it). It also covers code defined beside the agent and its scorers in a `__main__` that has no file (a notebook, an interactive session, `python -c`): a function or class there is not stored, and it is listed only as `__main__`, without names or source. Only digests of the others are kept. A file whose name a restore could not write on every platform (a reserved device name such as `CON.py`, a colon, a trailing dot or space) is not stored either: the snapshot is `partial` and lists it under a neutral name. A loaded module counts as stored only when its own file is, not another with the same bytes. A declared `helper_modules` entry whose name is a file of the project needs that file stored; any other name is matched by its digest alone, as there is no path to compare. When the agent itself comes from an installed package, that package's loaded modules count as not stored too (other installed packages are dependencies and are listed in `environment/packages.json`). |
| `AGENT_STATE_UNAVAILABLE` | Partial arguments, closure cells, defaults or attributes cannot be stored as they are. |
| `PROMPTS_NOT_CAPTURED` / `TOOLS_NOT_CAPTURED` | Not declared with `declare_agent_assets` (declare `{}` for none), declared only as a digest, or not JSON. |
| `DATASET_NOT_CAPTURED`, `EVALUATOR_NOT_CAPTURED`, `CONFIG_SPACE_NOT_CAPTURED`, `TRIALS_NOT_CAPTURED`, `SETTINGS_NOT_CAPTURED` | That input could not be stored. `TRIALS_NOT_CAPTURED` also means a trial score is not a finite number. `EVALUATOR_NOT_CAPTURED` also covers the state of a scorer (below), and a scorer that comes from an installed package, whose other modules are not stored. `TRIALS_NOT_CAPTURED` also means the examples some trial evaluated, or which trial won, are not known. `SETTINGS_NOT_CAPTURED` also means the run used an option that is not stored, such as constraints, a promotion gate, a budget, a resume source, a surrogate evaluator, a callback of your own or custom model pricing from the environment, or that the algorithm that ran is not `grid` or `random` (a cloud-guided run), and covers the runtime, package and install-metadata parts. |
| `NO_LOCKFILE` | No `uv.lock`, `poetry.lock`, `Pipfile.lock` or `pdm.lock` in the agent's project. |
| `NO_SEED` | No random seed was set. |
| `GIT_UNAVAILABLE` | The agent is not in a git repository. |
| `UNCOMMITTED_CODE_NOT_CAPTURED` | A file of the project is changed from the commit and neither it nor the diff is stored. By default the changed Python files the run loaded are stored, so this is about other files. |
| `UNTRACKED_FILES_NOT_CAPTURED` | The project has untracked files that are not stored (by default, ones the run did not load as source, lockfile or install metadata); a snapshot store of your own inside the project counts, the default folder does not. |
| `SECRET_DETECTED` | A part, or its file or metric name, holds a well-known credential format and was not stored. |
| `INPUT_CHANGED_DURING_RUN` | The dataset, configuration space, evaluator, agent, run settings, installed packages, lockfile, install metadata or git commit differed after the run. Files the run writes, and a snapshot store inside the project, do not count. |

Callbacks are not captured, so a run with a callback of your own is not
complete. The SDK's own progress display does not count.

The status of a snapshot you verify later follows the same rule as the result:
see [Verify levels](#verify-levels).

Apply `declare_agent_assets` to your function itself (below `@traigent.optimize`
when you use it as a decorator):

```python
from traigent.identity.agent_build import declare_agent_assets

declare_agent_assets(agent, prompts={"system": PROMPT}, tool_definitions={})
```
 Closure cells and instance attributes that your
agent changes while it runs, such as counters or caches, count as a changed
input.

### Certificate evidence (`snapshot_certificate`)

`execution={"snapshot_store": store, "snapshot_certificate": True}` also writes
local client evidence for a certificate. It needs a store you pass, not the
default folder. In this mode the run is refused with
`SnapshotBindingError` before any trial if the dataset, evaluator or
configuration space cannot be captured or (online) the certificate service is
not ready, and after the run if an input changed. `snapshot_g1_deadline_days`
requires this mode. A connected run in this mode sends the start link only: the
end snapshot is taken on the returned result, after the session is closed, so
`snapshot_end_link_status` stays `None`. A link that fails adds no refusal.

## Finding a run's snapshots

The run ID is `result.optimization_id`. A connected run also has a server ID, a
UUID, on `result.experiment_run_id`, and is indexed under both: use either. The
server ID is recorded from the start of the run, so `result.optimization_id` still
finds it when the run could not be closed and `result.experiment_run_id` is
`None`. With the ID and the store, no network or live process is needed:

```python
from traigent.snapshot import lookup_run
from traigent.snapshot.backends import LocalDirStore

found = lookup_run(LocalDirStore("/data/snapshots"), run_id)
found.start  # None, or snapshot_id, status and reasons, as recorded
found.end    # None for a run that failed before finishing
```

Each snapshot a run publishes also gets a small record in the same store, at
`runs/<sha256 of the run ID>/<start|end>.json`, holding only the format
(`tri1`), the phase, the snapshot ID, the status, the reason codes and, for a
connected run, its server ID (`server_run_id`, otherwise `null`) and whether the
record is under that ID (`under_server_id`). The server ID is written only to
your own store.
`lookup_run` validates it and reads the manifest it names, not the parts: it
reports what was recorded, plus what the manifest lists as missing. It does not
check integrity; `verify_snapshot` and a restore do. **The index is only as trustworthy as
whoever can write to your store**: records are unsigned and a snapshot does not
name its run, so a writer can point a run at another snapshot. If you need more
than that, keep the snapshot ID (`result.snapshot_ref`) yourself. The first record of a phase stays, and a run
that stopped before its trials started may have none. A record that cannot be
written is tried once more; if that fails too, a warning names the snapshot and
`result.snapshot_status` is `partial` instead of `complete`, with no reason code:
the snapshot is stored, but the run ID does not find it.

## History of runs: `traigent snapshot-log`

```bash
traigent snapshot-log                    # recent runs of the default folder
traigent snapshot-log --store /data/snapshots --limit 50
traigent snapshot-log <run id or sha256:...>
```

**Without a target** it lists the most recent runs of a local folder, newest
first: time, status, phases, server run ID (or `local run`), snapshot ID and
size. It also shows how many runs there are and how much space the folder uses.
The IDs of local runs cannot be shown, because only their hash is stored: use the
snapshot ID. A snapshot that no run record names is listed too. Its status is
`unknown` unless its manifest already shows a gap. Damaged entries are counted
and named. The listing reads manifests and run records only. Other stores cannot
be listed: give a run ID or a snapshot ID.

**With a target** it shows that snapshot and then the snapshots it was started
from, newest first. This works with every built-in store. A run started in a
folder that `traigent checkout` restored records that folder's snapshot as its
parent, also offline: the manifest's optional `lineage` member holds
`parent_snapshot_id` and, when known, `parent_run_ref`. The
`traigent-checkout.json` in the current directory is read once, before the
start snapshot. Delete the file if a run should not record a parent. The parent
is not an input: it changes no completeness, no difference and no exit code.

The last line says why the history ends: the run started without a parent, the
snapshot does not record one (made by an older version or outside a run, or
`traigent-checkout.json` could not be used), or the parent is not in this store
or could not be read. The run reference shown for a parent is the one the run
started from it recorded or, when it recorded none and the store is a local
folder, the one named by the run records that name the snapshot shown, if they
all name one. A note says when the references in those records and the recorded
one are not all the same.

Neither form asks Traigent or changes anything. To tell completeness, history
reads the settings, Git and trials parts, up to 32 MiB in all; above that it
says `unknown` and why. For a run ID the run's start counts too, as at
checkout: an end snapshot whose start is missing or damaged is not `complete`.
Other stored content is not checked: `traigent checkout` checks what it
restores.

| Exit code | Meaning |
|-----------|---------|
| 0 | shown, also when the default folder holds no snapshots yet |
| 1 | the `--store` folder does not exist |
| 3 | cannot tell: something could not be read |
| 2 | wrong usage |

In Python: `list_runs(store)` and `snapshot_history(target, store=store)` from
`traigent.snapshot`.

## Free up space

Nothing deletes snapshots for you. Copy the runs you want to keep into a new
folder, then delete the old one yourself.

```bash
# First stop the runs that write to the old folder.
traigent snapshot-log                                       # choose what to keep
traigent snapshot-copy <run id or sha256:...> --to /data/snapshots-kept
```

1. Stop every run that writes to the old folder. A run that is still going
   would split its snapshots between the two, or lose them.
2. Copy. A run ID copies its run records and the snapshots they name: both, or
   only one when only one phase was recorded, which the command says. A snapshot
   ID copies its whole run too when the old store is a local folder and run
   records link its two snapshots; in other stores it copies that snapshot only,
   so give the run ID there.
   `--with-parents` adds the parent snapshots, `--all` takes every readable run
   of a local folder and the snapshots no run record names, and `--store` names
   the old store when it is not the default folder.
3. Go on **only if the command exited 0**: what you named is then in the new
   folder and was read back. Anything the command did not copy is lost when you
   delete the old folder, so read the list the command printed and its notes first. As
   an extra check you can restore one run from the new folder: `traigent checkout
   <run id> --store /data/snapshots-kept --to check`.
4. Delete the old folder yourself.

`snapshot-log` on the new folder is not the check: it reads no stored content,
so it can show a run whose content is missing.

When you select runs by ID, other runs are not copied, and neither are
snapshots that no run record names, unless you name them. `--with-parents` also
copies the parent snapshots, and from a local folder each parent's whole run
when run records link it.
What the command did not copy is lost when you delete the old folder.

Copying by a server run ID from a store that cannot be listed (a bucket, for
example) cannot find the records under the local run ID. The command says so and
exits 3: the run is then found in the new store by its server run ID and snapshot IDs only.
Copy by the local run ID, or from a local folder, to copy both.

`--to` must not be the old store or overlap it: neither folder may contain the
other, and in the same bucket, container or repository and branch neither prefix
may contain the other.

The new folder needs room for everything you keep before you delete the old one.
The default folder is where runs look and write: move the new folder there, or
pass it as `--store` (and as `snapshot_store` for new runs). Links saved
elsewhere to snapshots you did not copy stop working, and so do saved
`locator` addresses of the old folder.

`snapshot-copy` never changes the old store. It checks every part, writes parts
first, then the manifest, then the run records, and reads all of it back, so run
it again after an interruption. It exits 0 when everything asked for was copied
and read back, 3 when only part of it was, 1 when nothing was and 2 on wrong
usage. Run records that are damaged or disagree, and that could belong to what you
copy, keep it from exiting 0. When you name a snapshot that no run record names,
it is copied alone, and the command says so. In Python:
`copy_snapshots(targets, to=new_store, store=old_store)`; go on only if
`result.complete`.

From a local folder, exit 3 also means that part of a run **may** be left
behind. What was copied is known to be whole when its run has records for both
its start and end snapshot (records that disagree do not count). When it is
not, everything in the old folder's `snapshots/` that no whole run explains
could be the other half: a snapshot that was not copied, a damaged or
unfinished one (an interrupted write can leave one), or a stray entry. Only a
readable snapshot of the same phase is ruled out. The command names up to five,
readable ones first, and how many more. It cannot tell for certain: an
unrelated snapshot can cause it. Name the readable ones too, or use `--all`.
Copying cannot settle the damaged, unfinished or stray ones: keep the old
folder until you have checked them.

**Do not use lifecycle or expiry rules on a bucket that holds snapshots.** Equal
content is stored once and shared between snapshots, so an old object can belong
to a new run. A rule that deletes by age breaks new snapshots. Copy what you keep
into a new bucket or prefix instead.

## What can change a result without being reported

A snapshot can be `complete` and the result still differ, because nothing sees:

- module globals or class attributes changed while the run goes on;
- plain values of a notebook or interactive session, such as a prompt string set
  in another cell: they are not stored, and nothing reports it;
- environment variables your agent reads itself (only a fixed list of the SDK's
  limits is stored);
- a change made and undone between the captures at the start and at the end;
- a source file edited before `traigent` was first imported but after your code
  imported it, or edited and then compiled again by another process.

Model and service behaviour, and data your agent reads from outside, are not part
of a snapshot either.

Files that git ignores are not seen: nothing reports that one is missing.
Inside the project, anything below a folder named `venv`, `.venv`, `.tox`,
`node_modules`, `site-packages` or `dist-packages` is treated as installed.

Every module of the project loaded in the process is captured. Two agents of one
project that run in one process therefore appear in each other's snapshot, and a
store shared by a team then holds both.

One part holds at most 256 MiB, or the store's `max_object_bytes` when that is
less (50 MiB for GitHub). A larger file or dataset is recorded as `TOO_LARGE`,
the rest of the snapshot is stored, and the snapshot is `partial`. Certificate
mode refuses instead when a part exceeds the store's limit.

A snapshot stores source files as they are on disk. A stored file modified
after `traigent` was first imported, whose bytecode file (`__pycache__`) does not
match it, may not be the code that runs: the snapshot is `partial`. Where Python
writes no bytecode (`-B`, `PYTHONDONTWRITEBYTECODE`, a read-only folder), every
file modified after that moment counts, even one imported after the change.
An edit in the same second that keeps the file's size is not seen.

Capturing does not run your objects' code. State that can only be read by running
it (behind `__getattr__` or `__getattribute__`, or held in a container base
class) is reported as `AGENT_STATE_UNAVAILABLE` or `EVALUATOR_NOT_CAPTURED`.
One exception: when a function's module has an import loader of your own and no
source file on disk, Python asks that loader for the source.

## What a v1 snapshot does and does not say

A v1 snapshot is an **unbound client declaration**. It says "these bytes were
captured". It does not say "this is what ran": the manifest is not signed or
bound to a run. Treat the manifest digest as the snapshot's name, and keep it
somewhere you trust. Each manifest carries 32 random bytes (`nonce`), so the
digest does not let anyone who sees it confirm a guess about the content.

## Capture and store

```python
import time

from traigent.snapshot import (
    CAPTURE_PHASE_SECONDS,
    EvaluatorInputs,
    build_execution_snapshot,
    publish_snapshot,
    verify_snapshot,
)
from traigent.snapshot.backends import (
    LocalDirStore,
)  # or S3Store, GCSStore, AzureBlobStore, GitHubStore

snapshot = build_execution_snapshot(
    dataset=examples,  # a list / dataset object, not a generator
    config={"model": "gpt-5.6-luna", "temperature": 0.2},
    config_space=config_space,
    agent=my_agent,
    agent_id="support-agent",  # optional: adds the agent build digest
    evaluator=EvaluatorInputs(metric_functions={"accuracy": accuracy}),
    declared_assets={"prompts": {"system": SYSTEM_PROMPT}, "tool_definitions": {}},
)

store = LocalDirStore("/data/snapshots")
deadline = time.monotonic() + CAPTURE_PHASE_SECONDS
ref = publish_snapshot(store, snapshot, deadline=deadline)  # SnapshotRef
assert verify_snapshot(store, ref.manifest_digest).integrity == "ok"
```

For S3 install the extra and pass a bucket and prefix:

```bash
pip install "traigent[snapshot-s3]"
```

```python
from traigent.snapshot.backends import S3Store

store = S3Store("my-bucket", "traigent/snapshots")  # uses your default AWS credentials
```

Remote endpoints must use HTTPS. For an S3-compatible service pass your own
boto3 client built with `endpoint_url=...`; the store then tests, once before
the first write, that the endpoint honours conditional writes
(`If-None-Match: *`) and refuses it otherwise; only a `412` answer counts as
proof (a `409` conflict is retried later, never remembered as support). Only
endpoints that pass this check are supported. The client must expose its
endpoint (`client.meta.endpoint_url`), or the store refuses it. The extra
requires `boto3>=1.35.2`, the first release whose `PutObject` accepts
`IfNoneMatch`. Plain `http://` is refused unless you pass
`allow_insecure_local=True` **and** the host is `localhost`, `127.0.0.1` or
`::1`.

### Backends

| Backend | Install | Destination | Atomic create |
|---------|---------|-------------|---------------|
| `LocalDirStore(root)` | none | `file://<root>` | hard link, no clobber |
| `S3Store(bucket, prefix)` | `traigent[snapshot-s3]` | `s3://<bucket>/<prefix>` | `If-None-Match: *` |
| `GCSStore(bucket, prefix)` | `traigent[snapshot-gcs]` | `gs://<bucket>/<prefix>` | `if_generation_match=0` |
| `AzureBlobStore(container_client, prefix)` or `AzureBlobStore.from_account(account_url, container, credential, prefix)` | `traigent[snapshot-azure]` | `azblob://<account host>/<container>/<prefix>` | `upload_blob(overwrite=False)` |
| `GitHubStore(repo, branch, prefix)` | none (uses `requests`) | `github+v2://<owner>/<repo>@<branch>[/<prefix>]` (a `/` in the branch is `%2F`, e.g. `github+v2://acme/agents@feature%2Ffix/snapshots`) | Contents API `PUT` without `sha` |

"Not there" and "could not look" are different answers: `read` returns `None`
only when the object is surely absent. A missing folder, bucket, container or
repository raises. Two backends need a list permission for this:

- **Google Cloud Storage** needs `storage.objects.list` as well as
  `storage.objects.get` and `storage.objects.create`: a missing bucket and a
  missing object answer the same way, so reading an absent name lists it to tell
  them apart.
- **S3** needs `s3:ListBucket` on the bucket as well as `s3:GetObject` and
  `s3:PutObject`: without it S3 answers `403` for an absent name, so the read
  raises instead of returning `None`.

Every backend refuses to overwrite: if the object already exists with the same
bytes the write is a no-op, with different bytes it raises `CONFLICT`. Locators
never contain a query string, user name or token; for Azure any SAS token in
the URL is dropped from the locator and from the store's own attributes (the
credential stays inside the `ContainerClient`). Custom GCS emulator endpoints and
Azure account URLs follow the same HTTPS rule as S3 (plain `http://` only for
loopback with `allow_insecure_local=True`).

```python
from traigent.snapshot.backends import AzureBlobStore, GCSStore

gcs = GCSStore("my-bucket", "traigent/snapshots")  # Application Default Credentials
azure = AzureBlobStore.from_account(
    "https://myaccount.blob.core.windows.net", "snapshots", credential, "traigent"
)
```

S3-compatible services are supported only if they pass the conditional-write
probe described above; the probe creates and deletes one `<prefix>/.probe/<id>`
object on first write, so the credential needs `DeleteObject` there (a failed
delete is ignored and leaves that one small object).

### GitHub repository store

```python
from traigent.snapshot.backends import GitHubStore

store = GitHubStore("my-org/eval-snapshots", branch="main", prefix="traigent")
# the token is read from the GITHUB_TOKEN environment variable (token_env=...) on every call
```

Safety rules:

- **Private repositories only by default.** The repository's visibility is
  checked once, before the first request that touches content; a public repository
  raises `UNSAFE_DESTINATION` unless you pass `allow_public=True` (and then
  anyone can read the snapshot, including your source and dataset rows).
- **The branch must already exist.** A missing branch, or an empty repository
  with no commits, raises `NOT_FOUND`. Create the branch (one initial commit)
  first; the store never creates branches or repositories.
- **Append-only.** Objects are created with the Contents API without a `sha`, so
  GitHub refuses to replace a file; an existing file is read and compared. Each
  object is one commit on the branch, writes are serialized, and a branch-advance
  conflict (409) is retried at most 3 times with 1, 2 and 4 second backoff.
- **50 MiB per part.** The SDK refuses any part over 50 MiB before writing
  anything (GitHub warns above 50 MiB and rejects above 100 MiB). Each snapshot
  is a handful of small commits, so GitHub suits small snapshots; use S3, GCS or
  Azure for large datasets.
- **Rate limits.** `Retry-After` and `x-ratelimit-reset` are honoured. A
  secondary rate limit without those headers (a `429`, or a `403` whose message
  names a secondary limit) waits the documented minimum of 60 seconds. One
  operation (`read` or `create_if_absent`, including its preflight, conflict
  rereads and backoff) sleeps at most 60 seconds in total, after which
  `BACKEND_UNAVAILABLE` is raised. A plain permission `403` is `AUTH`. Every
  request has a 30 second timeout.
- **A deadline bounds everything.** No wait or request goes past the caller's
  deadline; the call then raises `DEADLINE_EXCEEDED`.
- **A 404 on an object is checked.** After a missing-object `404` the store
  re-checks the branch: a deleted branch or lost repository access raises
  `NOT_FOUND` instead of reading as "object absent".
- **The token goes only to the API host.** Redirects are followed only within
  the same scheme and host as `api_url`; a redirect anywhere else, or one with
  userinfo or a backslash, raises `UNSAFE_DESTINATION` and the token is not
  sent. The URL checked is the prepared URL that is actually sent. The token is never stored, shown
  in `repr` or put in an error. For GitHub Enterprise pass
  `api_url="https://<host>/api/v3"` (HTTPS required).

### Reading a store you built with your own client

A store's address, such as `s3://bucket/prefix`, does not keep the client you
passed to it (a custom S3 endpoint, or your own S3, Azure or GitHub client or
session). `--store` on the command line builds a default client from the
address. To read such a store, pass the object in Python:

```python
import boto3

from traigent.snapshot import load_snapshot, lookup_run
from traigent.snapshot.backends import S3Store
from traigent.snapshot.checkout import checkout_snapshot
from traigent.snapshot.diff import compare_snapshots

client = boto3.client("s3", endpoint_url="https://storage.example.com")
store = S3Store("my-bucket", "traigent/snapshots", client=client)

checkout_snapshot(run_id, store=store, to="restored")

first = lookup_run(store, run_id).end.snapshot_id
second = lookup_run(store, other_run_id).end.snapshot_id
for group in compare_snapshots(
    load_snapshot(store, first), load_snapshot(store, second)
):
    print(group.group, group.status)
```

`lookup_run(...).end` is `None` when the store holds no end snapshot of that
run.

## Bring your own storage

`snapshot_store` takes any object with these three members. There is no base
class to inherit.

| Member | What it must do |
|--------|-----------------|
| `max_object_bytes` | The largest object the store takes, a positive integer, or `None`. A part over it is left out of the snapshot and listed as `TOO_LARGE`. |
| `create_if_absent(key, data, *, deadline)` | Write `data` under `key` unless the name is taken, atomically. Return `CreateResult.CREATED`, or `EXISTED_IDENTICAL` when the same bytes are there; raise `CONFLICT` for other bytes. A name never changes its bytes. |
| `read(key, *, max_bytes, deadline)` | Return the bytes, or `None` only when the store can be reached and surely holds no such name. Raise if it could not look. Raise `TOO_LARGE` for more than `max_bytes`, before holding the whole object in memory. |

Keys are relative names such as `blobs/sha256/<hex>`; add your own prefix.
`deadline` is a `time.monotonic()` value: stop waiting when it passes and raise
`DEADLINE_EXCEEDED`. Errors are `SnapshotStoreError` with a closed code; anything
else a store raises is reported as `backend_unavailable`, and none of its text is
kept. Calls can come from several threads at once. An eventually consistent
backend does not qualify: what was written must be readable at once.

A complete store in one SQLite file:

```python
import contextlib
import sqlite3
import time
from pathlib import Path

from traigent.snapshot import CreateResult, SnapshotErrorCode, SnapshotStoreError


class SqliteStore:
    """Snapshots in one SQLite file."""

    max_object_bytes = 32 * 1024 * 1024

    def __init__(self, path):
        self._uri = Path(path).resolve().as_uri()
        with self._open(time.monotonic() + 30, mode="rwc") as database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS objects "
                "(name TEXT PRIMARY KEY, data BLOB NOT NULL)"
            )

    @contextlib.contextmanager
    def _open(self, deadline, mode="rw"):
        left = deadline - time.monotonic()
        if left <= 0:
            raise SnapshotStoreError(SnapshotErrorCode.DEADLINE_EXCEEDED)
        try:
            # mode=rw: a file that has gone is an error, not an empty store.
            database = sqlite3.connect(
                f"{self._uri}?mode={mode}", uri=True, timeout=left
            )
            try:
                with database:  # one transaction
                    yield database
            finally:
                database.close()
        except sqlite3.Error:  # its text can name the file
            raise SnapshotStoreError(SnapshotErrorCode.BACKEND_UNAVAILABLE) from None

    def create_if_absent(self, key, data, *, deadline):
        with self._open(deadline) as database:
            written = database.execute(
                "INSERT OR IGNORE INTO objects VALUES (?, ?)", (key, data)
            ).rowcount
            if written:
                return CreateResult.CREATED
            (held,) = database.execute(
                "SELECT data = ? FROM objects WHERE name = ?", (data, key)
            ).fetchone()
        if held:
            return CreateResult.EXISTED_IDENTICAL
        raise SnapshotStoreError(SnapshotErrorCode.CONFLICT)

    def read(self, key, *, max_bytes, deadline):
        with self._open(deadline) as database:
            row = database.execute(
                "SELECT length(data), CASE WHEN length(data) <= ? THEN data END "
                "FROM objects WHERE name = ?",
                (max_bytes, key),
            ).fetchone()
        if row is None:
            return None
        if row[0] > max_bytes:
            raise SnapshotStoreError(SnapshotErrorCode.TOO_LARGE)
        return row[1]
```

Pass the object to a run, and to the functions that read:

```python
from traigent.snapshot import lookup_run
from traigent.snapshot.checkout import checkout_snapshot


@traigent.optimize(..., execution={"snapshot_store": SqliteStore("snapshots.db")})
def my_agent(question): ...


result = my_agent.optimize_sync(max_trials=10)

store = SqliteStore("snapshots.db")
lookup_run(store, result.optimization_id)
checkout_snapshot(result.optimization_id, store=store, to="restored")
```

The SDK ships the tests a store has to pass (they need `pytest`):

```python
from traigent.snapshot.conformance import SnapshotStoreConformance


class TestSqliteStore(SnapshotStoreConformance):
    def make_store(self, tmp_path):
        return SqliteStore(tmp_path / "snapshots.db")

    def make_absence_unclear(self, store, monkeypatch):
        monkeypatch.setattr(store, "_uri", store._uri + ".gone")
```

Limits of a store of your own:

- The SDK cannot prove that a store is atomic or private. Run the tests above;
  where the data goes and who can read it is up to you, and the content is in
  clear text.
- The SDK stops waiting for a call at its deadline, also for a store that
  ignores it, and makes no further call of that phase. It cannot interrupt the
  call itself, which may finish in the background: a write it then makes must
  still never change the bytes a name holds.
- The shipped tests cannot check a store that is slow in the middle of a call.
- The commands (`traigent checkout`, `traigent snapshot-diff`,
  `traigent snapshot-log`, `traigent snapshot-copy`) take addresses
  of the built-in stores only. Use the Python functions, which take your object,
  and `result.snapshot_ref.locator` is `None` unless the store has a
  `locator()`.

## Restore a snapshot: `traigent checkout`

`traigent checkout` restores a snapshot from your storage into a new or empty
folder, so you can repeat a run with the same inputs. **Same inputs, not
identical outputs**: models and services can answer differently the next time.

Without `--store` it searches the default folder
(`$TRAIGENT_RESULTS_FOLDER/execution-snapshots`, else
`~/.traigent/execution-snapshots`). Pass
`--store` for any other storage, including the folder of a function's own
`local_storage_path`.

```bash
# A run stored in the default folder.
traigent checkout <run id> --to ./restored

# By snapshot ID: no call to Traigent (your storage may use the network).
traigent checkout sha256:<64 hex> --store file:///srv/snapshots --to ./restored

# By run ID (result.optimization_id, or the server ID in
# result.experiment_run_id): found in the run index of your storage; works offline.
traigent checkout <run id> --store s3://bucket/prefix --to ./restored
```

A run restores its end snapshot; `--phase start` restores the one taken before
the first trial. When no end snapshot is recorded the command says so and stops.
A local `--store` folder must exist.

### Where a run's snapshot ID comes from

The run index in your storage (see [Finding a run's snapshots](#finding-a-runs-snapshots))
is always read. Anyone who can write to the storage can change it, so when
Traigent is configured (credentials, `TRAIGENT_PROJECT_ID` or `--project-id`,
online mode) it is asked too, with the run reference or UUID you gave, or with
the server ID the index records for the run; only that ID is sent. So either ID
of a connected run gives the same answer and the same refusal. A server ID you
give is the only ID asked about, and a record under it that names another server
ID, or none, is refused. A writer of your storage can still redirect a lookup by
`result.optimization_id`, which Traigent does not know, by changing both the
snapshot and the server ID of its record; the output then says that Traigent was
asked about the recorded server ID. A `result.optimization_id` and a server UUID
look alike, so a writer who also rewrites `under_server_id` can do the same to a
server UUID that Traigent does not know (a run of another project, or one it no
longer has). Keep the snapshot ID if that matters.

- Both name a snapshot and they differ: the command refuses and says which
  source names which. Pass the snapshot ID you trust.
- Traigent is not configured, or does not know the run: the index is used and the
  output says so. When the index records a server ID that Traigent does not know,
  the output is a `WARNING`.
- Traigent fails for another reason: the index is used, with a `WARNING`.

The folder holds the captured parts under their names in the snapshot, plus:

- `README.md`: the snapshot ID, whether it is complete (and why not), git
  commit and uncommitted changes, Python version, platform, seed, and the steps
  to rerun.
- `traigent-checkout.json`:
  `{"format": "tco1", "snapshot_id": "sha256:...", "parent_run_ref": "experiment_run_..." or null}`.
  `parent_run_ref` is the run you checked out, when its Traigent run reference
  is known; a connected run started in this folder records it as its parent.
- `traigent-manifest.json`: the snapshot's manifest as stored, which holds the
  digest of every restored file.
- `traigent-reasons.json`: every reason code checkout knew about, including the
  ones only the run's records name, and whether the run's other snapshot is
  unknown (`companion_unread`: it is damaged, or no start is recorded), for
  `load_inputs`.

**Review the code before you run it.** The command never installs, imports,
evaluates or runs anything it restored, and never runs git.

Safety rules:

- The manifest is checked against the snapshot ID and every part against the
  manifest before anything is written.
- The folder is built beside the target and renamed into place. If the command
  fails or is interrupted with Ctrl-C, nothing is left behind (a killed process
  can leave a `.traigent-checkout-*` folder next to the target).
- The target itself must not be a symbolic link. Links above it are followed
  once, at the start.
- A stored manifest over 8 MiB, or a part larger than the manifest declares, is
  refused.
- Reading stops just past a size limit for a local folder, S3, Google Cloud
  Storage and Azure Blob Storage. A GitHub store reads an object whole before it
  is refused.
- A snapshot whose file names could leave the folder (for example `..`,
  absolute paths, `:`, reserved Windows names, `.git`) is refused as a whole.
  So is one with names the filesystem of the target folder would merge, such as
  names differing only in case or Unicode form there; where it keeps them apart
  they are restored.
- Files are readable by you only and are not executable.
- At most 1000 parts and 512 MiB; raise with `--max-parts` (a snapshot never
  holds more than 4096) and `--max-total-bytes`.

| Exit code | Meaning |
|-----------|---------|
| 0 | restored, complete |
| 3 | restored, partial: not everything was captured, the run's link is partial (for example an input changed during the run), or the run's other snapshot is damaged or its start is not recorded |
| 1 | failed, nothing written |
| 2 | wrong usage |

A snapshot given by its ID alone is judged as it is: a start snapshot holds no
trials, so it reports `TRIALS_NOT_CAPTURED`.

The same from Python:

```python
from traigent.snapshot.checkout import checkout_snapshot

result = checkout_snapshot(
    "sha256:<64 hex>", store="file:///srv/snapshots", to="restored"
)
print(result.status, result.reasons)  # "complete" or "partial"
```

A failure raises `CheckoutError` and writes nothing.

## Rerun from a restored folder

`load_inputs` returns what a rerun needs as Python values, in the form the
decorator and `optimize()` take.

### Rerun a restored run

Say the run optimized `agent` from `my_agent.py` and scored it with `scorer`
from `my_scorer.py`. Restore it, and review the restored code:

```bash
traigent checkout <run id> --to ./restored
```

Save this as `rerun.py` and run `python rerun.py` in `./restored`. Your own code
must be importable, for example with `PYTHONPATH` set to your project folder.

```python
import traigent
from traigent.identity.agent_build import declare_agent_assets
from traigent.snapshot.inputs import load_inputs

from my_agent import agent  # your own code
from my_scorer import scorer

inputs = load_inputs(".")  # the folder `traigent checkout` wrote
print(inputs.missing)  # what you have to supply or check yourself
print(inputs.edited)  # files changed since the restore
print(inputs.gaps)  # not empty: the two calls below refuse

if inputs.declared_assets:  # the prompts and tools the snapshot holds
    declare_agent_assets(agent, **inputs.declared_assets)
optimized = traigent.optimize(scoring_function=scorer, **inputs.decorator_kwargs())(agent)
result = optimized.optimize_sync(**inputs.optimize_kwargs())
print(result.best_config)
```

`rerun.py` passes what the snapshot holds. Change your existing script instead
when it sets things a snapshot does not hand out, such as callbacks,
constraints or a budget. Point its `eval_dataset` at your original data, or at
the restored copy (see below). `traigent snapshot-diff` then reports the script
you edited.

`dataset/examples.jsonl` is in Traigent's own format. Do not rename it over your
original data file. It keeps Python types: a tuple, for example, is stored as
`{"__tuple__": [...]}`, and only `load_inputs` turns it back. Your script can
read the file directly only when your rows are plain JSON with no dictionary
whose only key is `__tuple__` or `__dict__`.

The dataset's name is not stored. The restored dataset is named `restored`. If
your rows carry their own `example_id` and you match examples across runs, set
`inputs.dataset.name` to the name your run used before you call
`decorator_kwargs()`. A connected run sends the dataset's name.

It imports and runs nothing from the folder and checks every file it reads
against `traigent-manifest.json`, which must match the snapshot ID in
`traigent-checkout.json`. You may edit the restored files; `inputs.edited` names
the ones you changed. `inputs` also holds `best_config`, `declared_assets` (for
`declare_agent_assets`), `agent_state`, `evaluator_state` and `settings`.

`agent_state` and `evaluator_state` are the values your agent and scorers carried
besides their source: closure cells, partial arguments, defaults and attributes.
The two calls do not apply them and do not check for a mismatch. When the
restored files, as they are now, hold any, `inputs.missing` says so (for a
scorer, which one): compare them with your own. It says nothing about a file you
have emptied.

When `inputs.gaps` is not empty (for example the scorer was not captured, so it
is stored only under a positional name such as `evaluator_1`, or the dataset is
missing), `decorator_kwargs()` and `optimize_kwargs()` raise `InputsError` and
name the gaps, so a rerun never silently uses something else. Supply them,
check them, and pass `accept_gaps=True`.

A run that was not local is a gap, with one exception. A run connected to
Traigent that searched with `grid` or `random` is not one: the SDK chose and
evaluated those configurations on your machine. A `hybrid_api` run (an external
service evaluates) stays a gap, and so does a run where the service chose the
configurations. Prompts or tools that were declared but not stored,
and a trial count the run did not state (when this SDK's default is another) are
gaps too. A random search that had no seed is accepted, but it may choose other
configurations than the run did; `inputs.missing` says so. A rerun states
`max_trials` only when the run did, so the safety limit
on unmeasured cost applies to it as it did to the run.

The gaps include the blocking reasons that only the run index or Traigent's link
recorded, and each environment limit of the run (by name) that is set
differently now; set it as it was and load again. Editing a restored file does
not block: the two calls warn and name the edited files.

What you still do yourself: get the code and dependencies, import your agent and
scorer, set environment variables and keys, set any run option that is not
stored (callbacks, constraints), and approve cost again (`cost_approved` is
never restored).

Without the original repository, make one new folder of the captured files and
commit them there before you rerun. Without git the SDK records only the agent's
own folder, so files above it (such as the lockfile) would be missing and the
rerun would look different. From the restored folder:

```sh
mkdir ../rerun &&
cp traigent-checkout.json ../rerun/ &&
cp -R evaluator/source/. ../rerun/ &&
cp -R agent/source/. ../rerun/ &&
cp -R environment/project/. ../rerun/ &&
cp -R environment/lock/. ../rerun/ &&
mkdir ../rerun/restored-dataset &&
git -C ../rerun init &&
echo /restored-dataset/ >> ../rerun/.git/info/exclude &&
git -C ../rerun add -A &&
git -C ../rerun commit -m "restored from a snapshot" &&
cp dataset/examples.jsonl ../rerun/restored-dataset/
```

The dataset is then in `../rerun/restored-dataset/`, which git ignores because
it is data of the run and not code: load it from the restored folder with
`load_inputs`, or point your script at it when your rows are plain JSON with no
dictionary whose only key is `__tuple__` or `__dict__`. Leave out those three
lines when the snapshot has no dataset.

The lines are one chain: if `../rerun` already exists, or a step fails, nothing
after it runs. Leave out a line whose folder the snapshot does not have; the restored
`README.md` lists only the ones that apply. The agent's files are copied after
the evaluator's, so its copy of a shared file wins. `traigent-checkout.json`
names the run you restored from; committed with the rest, a connected rerun
records it as its parent and still shows no difference.

The script that starts the run is part of the captured code. A rerun started
from another script, such as one that uses `load_inputs`, reports that one file
as a difference.

## What differs: `traigent snapshot-diff`

```bash
traigent snapshot-diff <run id or sha256:...> <run id or sha256:...>
```

`--store` is as for `checkout`.

It compares the inputs of two snapshots (a run means its end snapshot;
`--phase start` compares the ones taken before the first trial) and reports each
group as `same`, `differs` or `cannot tell`: agent code, agent state, prompts,
tools, dataset, configuration space, settings, evaluator, environment, install
metadata, trials and the committed files that are not stored. It shows part, setting, parameter and package names, counts
and dataset row positions, never content. A group with something that was not
captured is `cannot tell`, never `same`. The manifest's nonce and capture time
and the trial IDs never count. When Traigent answered for a run that was itself
restored from another one, that parent run is shown.

Git (commit and uncommitted changes) is listed apart as context and does not
change the exit code; the code groups decide whether code changed. When only one
of the runs was outside a git project and something differs, a line says so. A run whose
project files were changed and not captured stays `cannot tell` for agent code.

The two runs may have found the project folder at different levels (a git
repository in one, none in the other). Source files that differ only by one
leading folder are then matched and compared by content, and the group says so.

When both snapshots were taken after a run, a separate "Scores" section lists,
metric by metric, the trials with the same configuration: original, new and
difference. Only the objectives are scored; `--all-metrics` adds the other
metrics. Several trials of one configuration are shown as a group (count, min,
max), never paired by order, and a missing value is "not recorded". Scores, and
which configuration won, are results: they are never reported as a changed input
and never change the exit code.

| Exit code | Meaning |
|-----------|---------|
| 0 | no difference |
| 1 | differences |
| 3 | cannot tell: something was not captured, or a snapshot could not be read |
| 2 | wrong usage |

## What each part contains

| Part | Contents |
|------|----------|
| `dataset/examples.jsonl` | One JSON row per example (`input`, `expected`, and `id` / `metadata` when present), in order. Decoding it gives the same dataset fingerprint as the original. A generator or other non-materialized input is refused, never consumed. A value that is not plain JSON makes the part unavailable (`NOT_SERIALIZABLE`); nothing is stringified. |
| `config/config.json`, `config/config_space.json` | Typed, ordered JSON (below): the selected configuration and the space, with ranges and choices, numeric and boolean types and the order of names kept. |
| `agent/callable.py` | The agent callable's source. |
| `agent/source/<project path>` | Each project source file the SDK finds loaded in the agent's project (the helper modules). |
| `agent/assets/prompts.json`, `agent/assets/tool_definitions.json` | The prompts and tool definitions you declare with `declare_agent_assets` or pass as `declared_assets`. The SDK cannot discover these. |
| `agent/bound_state.json` | Partial arguments, closure cells, defaults and attributes, when they can be stored as they are (typed JSON). |
| `agent/git.json` | Commit, dirty flag, project-relative entry path and counts of the changed and untracked files left out. Never a remote URL. |
| `agent/git_diff.patch` | Only with `capture_dirty_diff=True` (below). |
| `evaluator/<role>/<name>.py` | Source of the custom evaluator, scoring function and each metric function. External evaluators have no source (`EXTERNAL_EVALUATOR`). |
| `evaluator/<role>/<name>.state.json` | What that callable carries besides its source (partial arguments, closure cells, defaults, attributes), when it has any. |
| `evaluator/source/<project path>` | The project helper files of those evaluator callables. A second file with the same project path, from another project, is under `evaluator/source/@root2/<project path>`. |
| `environment/runtime.json` | Python version and implementation, platform and SDK version. |
| `environment/packages.json` | Installed distribution names and versions. |
| `environment/project/<project path>` | `pyproject.toml`, `setup.cfg`, `setup.py` and `requirements*.txt` / `.in` files (also under `requirements/`) of the agent's project, when present. |
| `environment/lock/<filename>` | The project's lockfile; without one, `environment/lock` is unavailable (`NO_LOCKFILE`). A lockfile is stored as it is, so check that yours holds no private index credentials. |
| `run/settings.json` | The requested `algorithm` and, after the run, `algorithm_ran` (`auto` can end up running `random`), `max_trials`, timeout, objectives, random seed (`null` if none), parallelism and the other options that change trials, sampling, stopping or scoring, from a fixed list of names (`omitted_options` is true if the run used one that is not stored). `limits` holds what a fixed list of environment variables set, as numbers, flags and fixed words. No keys, URLs, headers or environment strings. |
| `trials/trials.jsonl` | One row per trial: id, configuration, status, `metrics` (the trial's own scores by name; a failed or pruned trial can have none, `{}`; a score that is not a finite number is `null` and makes the snapshot `partial`), `examples` (the positions in `dataset/examples.jsonl` it evaluated, `null` if unknown) and `selected` (the winner). Only trial-level scores are stored, not per-example scores. Only in the snapshot taken after the run. |

The manifest (`tes1`, canonical JSON) lists every part with its SHA-256 and
size, the legacy fingerprints (`dataset_fp1`, `config_space_fp1`, `agent_fp1`,
`evaluator_fp1`), the evaluator code identity, the agent build digest, and
`snapshot_coverage.agent` (`complete` only when callable, helper modules,
prompts, tool definitions and bound state were all stored). The snapshots of a
run also carry `lineage` (see
[History of runs](#history-of-runs-traigent-snapshot-log)). The manifest digest
is `sha256:` plus the SHA-256 of the manifest bytes.

A part that cannot be captured is recorded as unavailable with a closed reason
code, so a partial snapshot says exactly what is missing.

### Typed values

The configuration, the configuration space, dataset rows, stored options, trial
configurations and callable state are JSON in the order you gave. A tuple, which
in a configuration space means a range, is written `{"__tuple__": [...]}`. Read
them back with `traigent.snapshot.decode_value`, or:

```python
from traigent.snapshot import load_snapshot, rebuild_config_space, rebuild_settings

snapshot = load_snapshot(store, result.snapshot_ref.manifest_digest)
space = rebuild_config_space(snapshot)
settings = rebuild_settings(snapshot)  # random_seed, algorithm_ran, options, ...
```

Only `None`, `bool`, `int`, finite `float`, `str`, `list`, `tuple` and `dict`
with text keys are stored this way. Anything else, a subclass of these included,
makes that part unavailable.

Before anything is stored, every part is checked for well-known credential
formats (private key blocks, AWS access key ids, GitHub, Slack, OpenAI,
Anthropic, Google and Traigent API keys, and a password or token inside a URL
such as a private package index). A part that matches is not stored
(`SECRET_DETECTED`), and a file or metric name that matches is replaced by a
neutral `redacted-<n>` name. This is a narrow check, not a guarantee: other secrets and
personal data in your inputs are stored as they are, in your storage.

## Uncommitted changes (opt in)

`capture_dirty_diff` is off by default and the part is recorded as
`NOT_REQUESTED`. Turn it on only if you accept that the diff can contain
anything you changed in your working tree, including secrets you edited:

```python
snapshot = build_execution_snapshot(agent=my_agent, capture_dirty_diff=True)
```

It is `git diff --no-ext-diff --no-textconv --binary HEAD` for the agent's
project (staged and unstaged changes against `HEAD`), capped at 10 MiB
(`TOO_LARGE` beyond that). The diff is read as a stream and git is stopped as
soon as the cap is crossed, so a huge diff never sits in memory. The diff never
includes untracked files; the ones the run loaded are stored as their own parts
(see [What is stored by default](#what-is-stored-by-default)), the others are
only counted. `capture_dirty_diff=True` with `capture_uncommitted_files=False`
is refused.

## Verify levels

`verify_snapshot(store, manifest_digest)` returns two independent answers:

- `integrity`: `ok`, `manifest_mismatch` (the stored manifest is not the one
  you asked for), `part_missing` or `part_corrupt`. `problems` lists which
  parts.
- `completeness`: `complete` or `partial`, with the codes above in `reasons`
  (the same rule as `result.snapshot_status`); `unavailable` lists each missing
  part with its reason. It says nothing about intactness.

A missing manifest raises `SnapshotStoreError(NOT_FOUND)`. Authentication and
transport failures always raise and are never reported as "missing".
`load_snapshot` returns the snapshot only after validating every byte string.

Republishing the same snapshot writes nothing new. Rebuilding produces a new
snapshot (the manifest has a new `nonce` and `created_at`), but unchanged parts
are stored once.

## Errors

`SnapshotStoreError` carries only a closed `code`, the part path and the
backend name. No provider message, URL, credential or content is attached, and
errors are raised without a chained cause.
