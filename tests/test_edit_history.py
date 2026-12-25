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


def test_undo_and_redo_exchange_current_snapshots() -> None:
    history: EditHistory[dict[str, int]] = EditHistory()
    history.push("Change", [{"strength": 20}])

    undo_entry = history.peek_undo()
    assert undo_entry is not None
    current = [{"strength": 80}]
    restored = history.pop_undo(current)

    assert restored is not None
    assert restored.snapshots == ({"strength": 20},)
    assert history.can_redo
    assert not history.can_undo

    redo_entry = history.peek_redo()
    assert redo_entry is not None
    current_after_undo = [{"strength": 20}]
    reapplied = history.pop_redo(current_after_undo)

    assert reapplied is not None
    assert reapplied.snapshots == ({"strength": 80},)
    assert history.can_undo
    assert not history.can_redo


def test_new_edit_clears_redo_branch() -> None:
    history: EditHistory[int] = EditHistory()
    history.push("first", [1])
    history.pop_undo([2])

    assert history.can_redo
    history.push("new branch", [3])

    assert not history.can_redo
    assert history.peek_undo().snapshots == (3,)


def test_redo_history_obeys_limit() -> None:
    history: EditHistory[int] = EditHistory(limit=2)
    history.push("first", [1])
    history.push("second", [2])
    history.push("third", [3])

    history.pop_undo([30])
    history.pop_undo([20])
    history.pop_undo([10])

    assert history.can_redo
    assert history.pop_redo([0]).snapshots == (10,)
    assert history.pop_redo([0]).snapshots == (20,)
    assert history.pop_redo([0]) is None
