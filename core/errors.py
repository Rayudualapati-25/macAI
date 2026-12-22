"""Errors shared by the stores, the CLI and the API."""
from __future__ import annotations


class NotFoundError(KeyError):
    """Nothing is saved under this id. The message can be shown to a person."""

    def __str__(self) -> str:
        return str(self.args[0])
