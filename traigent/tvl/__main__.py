"""CLI entry point for TVL spec validation (G-2).

This module allows running TVL validation from the command line:
    python -m traigent.tvl [options] [files...]

Used by pre-commit hooks to validate TVL specification files.

Traceability: CONC-Quality-Reliability REQ-TVLSPEC-013
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from traigent.tvl.spec_loader import (
    TVLValidationError,
    _safe_load_yaml,
    load_tvl_spec,
    validate_tvl_schema,
)
from traigent.utils.logging import get_logger

logger = get_logger(__name__)

# Spec suffixes that directory discovery matches (and the empty-set error names).
_TVL_SUFFIXES = (".tvl.yml", ".tvl.yaml")


def _loads_cleanly(file_path: Path) -> bool:
    """Run the full loader; report and return False on any load failure."""
    try:
        load_tvl_spec(spec_path=str(file_path))
    except TVLValidationError as e:
        print(f"FAILED: {file_path}", file=sys.stderr)
        print(f"  - {e}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"FAILED: {file_path}", file=sys.stderr)
        print(f"  - Load error: {e}", file=sys.stderr)
        return False
    return True


def _validate_one_tvl_file(file_path: Path, *, strict: bool, verbose: bool) -> bool:
    """Validate a single TVL file, reporting to stderr/stdout; True when it passes."""
    # Resolve to absolute path for consistent handling
    resolved_path = file_path.resolve()

    if not resolved_path.exists():
        print(f"ERROR: File not found: {file_path}", file=sys.stderr)
        return False

    try:
        # First validate schema (early validation)
        import yaml

        # nosec - CLI tool intentionally reads user-specified files for
        # TVL validation; resolved_path is the user-provided argument.
        with open(resolved_path, encoding="utf-8") as f:
            raw_data = _safe_load_yaml(f.read())

        if raw_data is None:
            print(f"ERROR: Empty TVL spec: {file_path}", file=sys.stderr)
            return False

        # Schema errors fail in every mode: load_tvl_spec rejects the same
        # messages, so a spec the SDK cannot load must not pass the gate
        # (#2678). --strict additionally fails on warning-severity issues.
        issues = validate_tvl_schema(raw_data, include_warnings=strict)

        if issues:
            print(f"FAILED: {file_path}", file=sys.stderr)
            for issue in issues:
                print(f"  - {issue}", file=sys.stderr)
            return False

        # Try full loading to catch deeper issues
        if not _loads_cleanly(file_path):
            return False

        if verbose:
            print(f"OK: {file_path}")
        return True

    except TVLValidationError as e:
        print(f"FAILED: {file_path}", file=sys.stderr)
        print(f"  - {e}", file=sys.stderr)
        return False
    except yaml.YAMLError as e:
        print(f"FAILED: {file_path}", file=sys.stderr)
        print(f"  - Invalid YAML: {e}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"FAILED: {file_path}", file=sys.stderr)
        print(f"  - Unexpected error: {e}", file=sys.stderr)
        return False


def validate_tvl_files(
    files: list[Path],
    *,
    strict: bool = False,
    verbose: bool = False,
) -> tuple[int, int]:
    """Validate TVL specification files.

    Args:
        files: List of TVL file paths to validate.
        strict: If True, also fail on warning-severity schema issues
            (schema errors always fail).
        verbose: If True, print success messages.

    Returns:
        Tuple of (files_passed, files_failed).
    """
    passed = 0
    failed = 0

    for file_path in files:
        if _validate_one_tvl_file(file_path, strict=strict, verbose=verbose):
            passed += 1
        else:
            failed += 1

    return passed, failed


def find_tvl_files(directory: Path, recursive: bool = True) -> list[Path]:
    """Find TVL files in a directory.

    Args:
        directory: Directory to search.
        recursive: If True, search recursively.

    Returns:
        List of TVL file paths.
    """
    patterns = [f"*{suffix}" for suffix in _TVL_SUFFIXES]
    files: list[Path] = []

    for pattern in patterns:
        if recursive:
            files.extend(directory.rglob(pattern))
        else:
            files.extend(directory.glob(pattern))

    return sorted(files)


def _collect_files_to_validate(
    args: argparse.Namespace,
) -> tuple[list[Path], list[str]]:
    """Expand the CLI paths into the files to validate and the searched roots."""
    files_to_validate: list[Path] = []

    if not args.files:
        # Search current directory
        files_to_validate = find_tvl_files(Path.cwd(), recursive=args.recursive)
        return files_to_validate, [str(Path.cwd())]

    for file_path in args.files:
        if file_path.is_dir():
            files_to_validate.extend(
                find_tvl_files(file_path, recursive=args.recursive)
            )
        else:
            # A missing path is kept so validate_tvl_files() reports it
            # and counts it as a failure: a CI gate must not pass when
            # the input it was pointed at does not exist (#2414).
            files_to_validate.append(file_path)
    return files_to_validate, [str(p) for p in args.files]


def main() -> int:
    """Main entry point for TVL validation CLI.

    Returns:
        Exit code (0 for success, 1 for failures).
    """
    parser = argparse.ArgumentParser(
        description="Validate TVL (Traigent Variable Language) specification files.",
        prog="python -m traigent.tvl",
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="TVL files to validate. If none provided, searches current directory.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Also fail on warning-severity schema issues. Schema errors "
            "always fail, with or without this flag."
        ),
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print success messages and warnings.",
    )
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        default=True,
        help="Search directories recursively (default: True).",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_false",
        dest="recursive",
        help="Disable recursive directory search.",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help=(
            "Exit 0 when no TVL spec files are found. A missing path is still an error."
        ),
    )

    args = parser.parse_args()

    files_to_validate, searched = _collect_files_to_validate(args)

    if not files_to_validate:
        if args.allow_empty:
            if args.verbose:
                print("No TVL files found to validate.")
            return 0
        print(
            f"ERROR: no TVL spec files ({', '.join(_TVL_SUFFIXES)}) found under: "
            f"{', '.join(searched)}. Pass --allow-empty if an empty set is expected.",
            file=sys.stderr,
        )
        return 1

    # Validate files
    passed, failed = validate_tvl_files(
        files_to_validate,
        strict=args.strict,
        verbose=args.verbose,
    )

    # Print summary
    total = passed + failed
    if args.verbose or failed > 0:
        print(f"\nValidation complete: {passed}/{total} files passed")

    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
