"""Small intentionally-buggy parser used for TestFixer development."""

from __future__ import annotations


def parse_integer(value: str | int | None) -> int:
    """Convert a value to an integer; empty values are defined as zero."""
    return int(value)  # BUG: None and the empty string should map to zero.


def normalize_numbers(values: list[str | int]) -> list[int]:
    """Convert numeric strings to integers without losing numeric ordering."""
    return sorted(values)  # BUG: mixed str/int input raises TypeError.


def sort_scores(scores: list[int]) -> list[int]:
    """Return scores from highest to lowest."""
    return sorted(scores)  # BUG: ordering is reversed.


def require_name(record: dict[str, object]) -> str:
    """Return a required name, raising ValueError when it is absent."""
    try:
        return str(record["name"])
    except KeyError as exc:  # BUG: public contract requires ValueError.
        raise exc


def record_status(record: dict[str, object]) -> str:
    """Return status, defaulting to 'pending' when the field is absent."""
    return str(record["status"])  # BUG: missing status should default.
