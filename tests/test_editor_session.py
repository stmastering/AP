from __future__ import annotations

from pathlib import Path

from humanpro.editor_session import EditorSession


def test_activating_a_new_source_invalidates_previous_generation(tmp_path: Path) -> None:
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    session = EditorSession()

    first_generation = session.activate_source(first)
    assert session.accepts(first_generation, first)

    second_generation = session.activate_source(second)
    assert second_generation > first_generation
    assert not session.accepts(first_generation, first)
    assert session.accepts(second_generation, second)
    assert not session.accepts(second_generation, first)


def test_clear_source_invalidates_results_and_removes_identity(tmp_path: Path) -> None:
    source = tmp_path / "portrait.jpg"
    session = EditorSession()
    generation = session.activate_source(source)

    cleared_generation = session.clear_source()

    assert cleared_generation > generation
    assert session.source_key is None
    assert not session.accepts(generation)
    assert not session.accepts(cleared_generation, source)


def test_generation_can_advance_without_changing_source(tmp_path: Path) -> None:
    source = tmp_path / "portrait.jpg"
    session = EditorSession()
    session.activate_source(source)

    next_generation = session.advance_generation()

    assert session.source_key == str(source.resolve())
    assert session.accepts(next_generation, source)
