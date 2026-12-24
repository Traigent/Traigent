"""The Traigent API key formats: one definition for validation and detection."""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

__all__ = ["API_KEY_LENGTHS"]

#: Prefix to total key length. After the prefix: letters, digits, ``_`` and ``-``.
API_KEY_LENGTHS: Final = MappingProxyType(
    {
        "tg_": 64,  # Standard Traigent API keys
        "uk_": 46,  # User/utility keys from backend
        "sk_": 46,  # Service keys from backend
        "ak_": 46,  # Admin keys from backend
        "tk_": 46,  # Temporary keys from backend
    }
)
