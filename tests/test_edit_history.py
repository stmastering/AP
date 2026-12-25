from __future__ import annotations

import pytest

from humanpro.edit_history import EditHistory


def test_history_is_lifo_and_preserves_labels() -> None:
    history: EditHistory[dict[str, int]] = EditHistory()
    history.push("First", [{"strength": 20}])
    history.push("Second", [{"strength": 60}])

    second = history.pop_undo()
    first = history.pop_undo()

    assert second is not None and second.label == "Second"
    assert second.snapshots == ({"strength": 60},)
    assert first is not None and first.label == "First"
    assert not history.can_undo
    assert history.pop_undo() is None


def test_history_snapshots_are_isolated_from_caller_mutation() -> None:
    history: EditHistory[dict[str, int]] = EditHistory()
    snapshot = {"strength": 40}
    history.push("Edit", [snapshot])
    snapshot["strength"] = 90

    entry = history.pop_undo()
    assert entry is not None
    assert entry.snapshots == ({"strength": 40},)


def test_history_enforces_limit_and_ignores_empty_snapshots() -> None:
    history: EditHistory[int] = EditHistory(limit=2)
    history.push("ignored", [])
    for value in range(3):
        history.push(str(value), [value])

    assert len(history) == 2
    assert history.pop_undo().snapshots == (2,)
    assert history.pop_undo().snapshots == (1,)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_history_rejects_invalid_limit(limit: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        EditHistory(limit=limit)
