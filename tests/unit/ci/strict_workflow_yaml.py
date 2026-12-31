"""Load a workflow file the way the CI tests must read it: duplicate keys are an error.

``yaml.safe_load`` keeps the LAST of two equal mapping keys, silently. A second
``permissions:`` (or ``if:``) appended under a job would therefore replace the one
every guard inspects, while GitHub's own parser treats the duplicate differently or
rejects it. Every CI workflow test in tests/unit/ci loads workflows through
:func:`load_workflow`, which fails loudly instead. Keys that differ only by case
(``permissions`` / ``Permissions``) count as duplicates: a guard that looks up one
spelling must not be bypassable by adding the other.
"""

from __future__ import annotations

from typing import Any

import yaml


class DuplicateWorkflowKeyError(AssertionError):
    """A workflow mapping repeats a key; the test cannot trust what it parsed."""


class _StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> Any:
        seen: dict[Any, int] = {}
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=True)
            try:
                hash(key)
            except TypeError:
                continue
            if isinstance(key, str):
                key = key.lower()
            # Two identities per key: the constructed value (so ``on`` and ``true``,
            # both True, collide) and the source text (so ``on`` and ``'on'``,
            # ``true``/``'true'``, ``null``/``'null'``, ``1``/``'1'`` collide even
            # though they construct to different Python objects).
            identities: list[Any] = [("value", type(key) is bool, key)]
            if isinstance(key_node, yaml.ScalarNode):
                identities.append(("text", key_node.value.lower()))
            for identity in identities:
                if identity in seen:
                    raise DuplicateWorkflowKeyError(
                        f"duplicate mapping key {key!r} at line "
                        f"{key_node.start_mark.line + 1} (first at line "
                        f"{seen[identity]}); the workflow is ambiguous, so no "
                        "guard can be trusted"
                    )
            for identity in identities:
                seen[identity] = key_node.start_mark.line + 1
        return super().construct_mapping(node, deep=deep)


def load_workflow(text: str) -> Any:
    return yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - SafeLoader subclass
