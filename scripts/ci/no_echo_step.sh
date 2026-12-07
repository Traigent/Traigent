#!/usr/bin/env bash
# Run the no-new-echo scanner against <base-sha>, fetching what the diff needs.
# Usage: no_echo_step.sh <base-sha>
set -euo pipefail

base="${1:?usage: no_echo_step.sh <base-sha>}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! git cat-file -e "${base}^{commit}" 2>/dev/null; then
  git fetch --no-tags --depth=1 origin "$base" >/dev/null 2>&1 || true
fi

# The three-dot diff needs a merge base: deepen a shallow clone until it exists.
if git cat-file -e "${base}^{commit}" 2>/dev/null; then
  tries=0
  while ! git merge-base "$base" HEAD >/dev/null 2>&1; do
    if [[ "$(git rev-parse --is-shallow-repository)" != "true" ]] || ((tries >= 5)); then
      break
    fi
    git fetch --no-tags --deepen=200 origin >/dev/null 2>&1 || break
    tries=$((tries + 1))
  done
  if ! git merge-base "$base" HEAD >/dev/null 2>&1 \
     && [[ "$(git rev-parse --is-shallow-repository)" == "true" ]]; then
    git fetch --no-tags --unshallow origin >/dev/null 2>&1 || true
  fi
fi

exec python3 "$here/check_no_echo.py" --base "$base"
