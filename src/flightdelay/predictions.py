"""Shared columns for saved flight probabilities and their display context."""
import re
from collections.abc import Iterable

FLIGHT_CONTEXT_COLUMNS = ("g1_carrier", "g1_dest", "g3_overdue_now")


def model_probability_columns(columns: Iterable[str]) -> dict[str, list[str]]:
    models: dict[str, list[str]] = {}
    for column in columns:
        match = re.fullmatch(r"p_(.+)_s\d+", column)
        if match:
            models.setdefault(match[1], []).append(column)
    return models
