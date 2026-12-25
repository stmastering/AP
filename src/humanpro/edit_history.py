from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Generic, TypeVar


Snapshot = TypeVar("Snapshot")


@dataclass(frozen=True, slots=True)
class HistoryEntry(Generic[Snapshot]):
    label: str
    snapshots: tuple[Snapshot, ...]


class EditHistory(Generic[Snapshot]):
    """Bounded undo history for non-destructive document setting snapshots."""

    def __init__(self, limit: int = 50) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("history limit must be a positive integer")
        self.limit = limit
        self._undo: list[HistoryEntry[Snapshot]] = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    def __len__(self) -> int:
        return len(self._undo)

    def push(self, label: str, snapshots: list[Snapshot] | tuple[Snapshot, ...]) -> None:
        if not snapshots:
            return
        entry = HistoryEntry(label=label, snapshots=tuple(deepcopy(snapshots)))
        self._undo.append(entry)
        del self._undo[:-self.limit]

    def pop_undo(self) -> HistoryEntry[Snapshot] | None:
        if not self._undo:
            return None
        return self._undo.pop()

    def clear(self) -> None:
        self._undo.clear()
