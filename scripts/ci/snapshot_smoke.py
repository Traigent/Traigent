"""Record, restore and rerun an execution snapshot on this operating system.

Run with the Python that has Traigent installed. Offline, no keys, no model
calls. Everything is written below a temporary folder whose name holds a space
and a non-ASCII letter. Exits non-zero with a plain message on a mismatch.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_ROWS = [
    {"input": {"text": "h\u00e9llo\r\nw\u00f6rld"}, "expected": "long"},
    {"input": {"text": "\u05e9\u05dc\u05d5\u05dd"}, "expected": "short\r\n"},
    {"input": {"text": "plain"}, "expected": "long"},
]

_AGENT = """\
import traigent
from traigent.api.functions import with_usage


def run(text):
    config = traigent.get_config()
    value = config["temperature"] * config["k"] * len(text)
    return with_usage("long" if value > 8.0 else "short\\r\\n", total_cost=0.0)
"""

_SCORER = """\
def scorer(output, expected):
    text = output["text"] if isinstance(output, dict) else output
    return 1.0 if text == expected else 0.0
"""

_REPORT = """\
print("OUT " + json.dumps({
    "run_id": result.optimization_id,
    "status": result.snapshot_status,
    "reasons": list(result.snapshot_reasons or ()),
    "digest": result.snapshot_ref and result.snapshot_ref.manifest_digest,
    "locator": result.snapshot_ref and result.snapshot_ref.locator,
    "trials": [[t.config, t.metrics["accuracy"]] for t in result.trials],
}))
"""

_RECORD = (
    """\
import json

import traigent
from traigent.identity.agent_build import declare_agent_assets

from agent import run
from scorer import scorer

declare_agent_assets(run, prompts={"system": "be brief"}, tool_definitions={})
result = traigent.optimize(
    eval_dataset="rows.jsonl",
    objectives=["accuracy"],
    configuration_space={"temperature": (0.0, 2.0), "k": [1, 2, 3]},
    scoring_function=scorer,
    offline=True,
)(run).optimize_sync(algorithm="random", random_seed=11, max_trials=4)
"""
    + _REPORT
)

# Run in a restored folder: only the restored copies of the code are importable.
_RERUN = (
    """\
import json
import sys
from pathlib import Path

import traigent
from traigent.identity.agent_build import declare_agent_assets
from traigent.snapshot.inputs import load_inputs

sys.path[:0] = sorted(
    {str(p.parent.resolve()) for p in Path(".").rglob("*.py") if p.name in
     ("agent.py", "scorer.py")}
)
from agent import run
from scorer import scorer

inputs = load_inputs(".")
rows = [[e.input_data, e.expected_output] for e in inputs.dataset.examples]
assert rows == json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), "rows"
assert not inputs.edited, f"restored files read as edited: {ascii(inputs.edited)}"
declare_agent_assets(run, **inputs.declared_assets)
optimized = traigent.optimize(scoring_function=scorer, **inputs.decorator_kwargs())(run)
result = optimized.optimize_sync(**inputs.optimize_kwargs())
"""
    + _REPORT
)


class Mismatch(Exception):
    """Something differs from what the run recorded."""


def _check(condition: object, message: str) -> None:
    if not condition:
        raise Mismatch(message)


def _environment(home: Path) -> dict[str, str]:
    """This process's environment, offline, without keys, writing below ``home``."""
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in ("TRAIGENT_API_KEY", "TRAIGENT_BACKEND_URL", "PYTHONPATH")
    }
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        TRAIGENT_RESULTS_FOLDER=str(home / "results"),
        TRAIGENT_OFFLINE_MODE="true",
        TRAIGENT_COST_APPROVED="true",
        TRAIGENT_SNAPSHOTS="on",
    )
    return env


def _call(
    what: str, args: list[str], cwd: Path, env: dict[str, str], code: int = 0
) -> str:
    done = subprocess.run(
        args,
        cwd=cwd,
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        check=False,
    )
    _check(
        done.returncode == code,
        f"{what} exited with {done.returncode}:\n"
        f"{done.stdout[-2000:]}\n{done.stderr[-4000:]}",
    )
    return done.stdout


def _result(output: str) -> dict[str, Any]:
    lines = [line for line in output.splitlines() if line.startswith("OUT ")]
    _check(len(lines) == 1, "a run printed no result")
    return dict(json.loads(lines[0].removeprefix("OUT ")))


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def _project(project: Path, env: dict[str, str]) -> bool:
    """Write the project; commit it when git is there. Whether it was."""
    project.mkdir()
    _write(project / "agent.py", _AGENT)
    _write(project / "scorer.py", _SCORER)
    _write(project / "uv.lock", "version = 1\n")
    _write(project / "record.py", _RECORD)
    _write(project / "rows.jsonl", "".join(json.dumps(row) + "\n" for row in _ROWS))
    git = shutil.which("git")
    if git is None:
        return False
    identity = ["-c", "user.name=smoke", "-c", "user.email=smoke@example.invalid"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "init"]):
        _call(f"git {args[0]}", [git, *identity, *args], project, env)
    return True


def _smoke(root: Path) -> None:
    from traigent.snapshot import load_snapshot
    from traigent.snapshot.locator import local_store_path

    home = root / "home"
    home.mkdir()
    env = _environment(home)
    project = root / "project"
    with_git = _project(project, env)

    first = _result(
        _call("the run", [sys.executable, "record.py"], project, env),
    )
    # Without git the snapshot says so, and checkout exits 3 (partial).
    expected = ("complete", []) if with_git else ("partial", ["GIT_UNAVAILABLE"])
    _check(
        (first["status"], first["reasons"]) == expected,
        f"snapshot status is {first['status']}: {', '.join(first['reasons'])}",
    )
    _check(len(first["trials"]) == 4, "the run did not try four configurations")

    locator = first["locator"]
    _check(str(locator).startswith("file://"), "the locator is not a file:// address")
    folder = local_store_path(locator)
    default = home / "results" / "execution-snapshots"
    _check(
        folder is not None and os.path.samefile(folder, default),
        "the locator does not name the folder the snapshot was stored in",
    )
    load_snapshot(locator, first["digest"])

    rows = root / "rows.json"
    _write(rows, json.dumps([[row["input"], row["expected"]] for row in _ROWS]))
    _write(root / "rerun.py", _RERUN)
    for name, exists, store in (
        ("new folder", False, []),
        ("empty folder", True, ["--store", locator]),
    ):
        target = root / f"restored {name}"
        if exists:
            target.mkdir()
        _call(
            f"checkout into a {name}",
            [sys.executable, "-m", "traigent", "checkout", first["run_id"]]
            + ["--to", str(target), *store],
            root,
            env,
            code=0 if with_git else 3,
        )
        again = _result(
            _call(
                f"the rerun from the {name}",
                [sys.executable, str(root / "rerun.py"), str(rows)],
                target,
                env,
            )
        )
        _check(
            again["trials"] == first["trials"],
            f"the rerun from the {name} tried other configurations or scores",
        )
    print(
        f"snapshot smoke OK on {sys.platform}: recorded, restored into a new and "
        f"an empty folder, and rerun with the same trials (git: {with_git})"
    )


def main() -> int:
    with tempfile.TemporaryDirectory(
        prefix="traigent smoke \u00e9 ", ignore_cleanup_errors=True
    ) as temporary:
        # This process reads the store too: same settings as the runs.
        os.environ.pop("TRAIGENT_API_KEY", None)
        os.environ.pop("TRAIGENT_BACKEND_URL", None)
        os.environ["TRAIGENT_OFFLINE_MODE"] = "true"
        try:
            _smoke(Path(temporary))
        except Mismatch as problem:
            print(
                "snapshot smoke FAILED: "
                + str(problem).encode("ascii", "backslashreplace").decode("ascii"),
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
