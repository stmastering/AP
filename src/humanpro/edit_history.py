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
    """Bounded undo/redo history for non-destructive document snapshots."""

    def __init__(self, limit: int = 50) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("history limit must be a positive integer")
        self.limit = limit
        self._undo: list[HistoryEntry[Snapshot]] = []
        self._redo: list[HistoryEntry[Snapshot]] = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def __len__(self) -> int:
        return len(self._undo)

    def push(self, label: str, snapshots: list[Snapshot] | tuple[Snapshot, ...]) -> None:
        if not snapshots:
            return
        entry = HistoryEntry(label=label, snapshots=tuple(deepcopy(snapshots)))
        self._undo.append(entry)
        del self._undo[:-self.limit]
        self._redo.clear()

    def peek_undo(self) -> HistoryEntry[Snapshot] | None:
        return self._undo[-1] if self._undo else None

    def peek_redo(self) -> HistoryEntry[Snapshot] | None:
        return self._redo[-1] if self._redo else None

    def pop_undo(
        self, current_snapshots: list[Snapshot] | tuple[Snapshot, ...] = ()
    ) -> HistoryEntry[Snapshot] | None:
        if not self._undo:
            return None
        entry = self._undo.pop()
        if current_snapshots:
            self._redo.append(
                HistoryEntry(label=entry.label, snapshots=tuple(deepcopy(current_snapshots)))
            )
            del self._redo[:-self.limit]
        return entry

    def pop_redo(
        self, current_snapshots: list[Snapshot] | tuple[Snapshot, ...] = ()
    ) -> HistoryEntry[Snapshot] | None:
        if not self._redo:
            return None
        entry = self._redo.pop()
        if current_snapshots:
            self._undo.append(
                HistoryEntry(label=entry.label, snapshots=tuple(deepcopy(current_snapshots)))
            )
            del self._undo[:-self.limit]
        return entry

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
