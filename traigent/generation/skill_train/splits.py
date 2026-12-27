"""Deterministic train/selection/test splitting for skill training."""

from __future__ import annotations

import math

from traigent.evaluators.base import Dataset
from traigent.utils.example_manifest import SPLIT_TEST, declare_split, mark_derived
from traigent.utils.logging import get_logger

from ._deterministic_indices import deterministic_index_order

logger = get_logger(__name__)


def _subset(dataset: Dataset, indices: list[int], name: str, split: str) -> Dataset:
    subset = Dataset(
        examples=[dataset.examples[i] for i in indices],
        name=name,
        description=dataset.description,
        metadata=dict(dataset.metadata or {}),
    )
    mark_derived(subset, dataset, indices)
    declare_split(subset, split)
    return subset


def split_dataset(
    dataset: Dataset,
    selection_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[Dataset, Dataset, Dataset | None]:
    """Split a Dataset deterministically with a held-out selection gate."""

    total = len(dataset.examples)
    indices = deterministic_index_order(total, seed)

    selection_count = int(total * selection_fraction)
    test_count = int(total * test_fraction)
    if selection_count < 5:
        # Show the arithmetic. The caller controls `total`, not
        # `selection_count`, so reporting only the derived number leaves them
        # guessing at which input to change and by how much.
        min_examples = (
            math.ceil(5 / selection_fraction) if selection_fraction > 0 else 5
        )
        raise ValueError(
            f"selection split requires at least 5 examples; got {selection_count} "
            f"from total={total} x selection_fraction={selection_fraction}. "
            f"Provide at least {min_examples} examples or increase "
            f"selection_fraction."
        )
    if selection_count < 10:
        logger.warning(
            "Skill training selection split has only %d examples; gate may be noisy",
            selection_count,
        )
    if total - selection_count - test_count < 1:
        raise ValueError("skill training split leaves no training examples")

    selection_indices = indices[:selection_count]
    test_indices = indices[selection_count : selection_count + test_count]
    train_indices = indices[selection_count + test_count :]

    base_name = dataset.name or "dataset"
    train = _subset(dataset, train_indices, f"{base_name}__train", "train")
    selection = _subset(
        dataset, selection_indices, f"{base_name}__selection", "selection"
    )
    test = (
        _subset(dataset, test_indices, f"{base_name}__test", SPLIT_TEST)
        if test_indices
        else None
    )
    return train, selection, test


__all__ = ["split_dataset"]
