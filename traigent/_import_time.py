"""When ``traigent`` was first imported in this process.

A snapshot reads source files after they were imported; a file changed later
than this may not be the code that runs.
"""

from __future__ import annotations

import time

__all__ = ["IMPORTED_AT"]

IMPORTED_AT = time.time()
