"""Split barcode values into fields using data identifier prefixes (e.g. "Q500" -> quantity 500)."""

from __future__ import annotations

from typing import Iterable


def parse_value(value: str, identifiers: dict) -> tuple[str, str] | None:
    """Return (field, data) for the longest matching prefix, or None."""
    best = None
    for prefix, name in identifiers.items():
        if value.startswith(prefix) and len(value) > len(prefix):
            if best is None or len(prefix) > len(best[0]):
                best = (prefix, name)
    if best is None:
        return None
    data = value[len(best[0]):].strip()
    if best[1] == "quantity" and not data.isdigit():
        return None  # "QUALITY" is not a quantity
    return best[1], data


def parse_values(values: Iterable[str], identifiers: dict) -> dict:
    """Map field name -> data for every value that carries a known identifier.

    A field seen twice with different data keeps every distinct value as a list.
    """
    fields: dict = {}
    for v in sorted(values):
        parsed = parse_value(v, identifiers)
        if parsed is None:
            continue
        name, data = parsed
        if name not in fields:
            fields[name] = data
        elif isinstance(fields[name], list):
            if data not in fields[name]:
                fields[name].append(data)
        elif fields[name] != data:
            fields[name] = [fields[name], data]
    return fields


def unique_values(values: Iterable[str], prefixes: Iterable[str]) -> set[str]:
    """Values that start with one of the per-carton unique prefixes."""
    prefixes = tuple(prefixes)
    if not prefixes:
        return set()
    return {v for v in values if v.startswith(prefixes) and len(v) > 1}
