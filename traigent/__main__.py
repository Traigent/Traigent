"""Entry point for ``python -m traigent`` (same as the ``traigent`` script)."""

from __future__ import annotations

import sys

from traigent._site_imports import site_only_imports

if "mcp" in sys.argv[1:]:
    # ``python -m`` searches the current folder first; the MCP server must not.
    with site_only_imports():
        from traigent.cli.main import cli
else:
    from traigent.cli.main import cli

if __name__ == "__main__":
    cli()
