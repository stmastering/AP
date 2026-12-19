from __future__ import annotations

import numpy as np

from humanpro.session_cache import SessionPreviewCache


def test_session_cache_round_trip_and_cleanup(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("humanpro.session_cache._application_directory", lambda: tmp_path)
    cache = SessionPreviewCache()
    key = "/photos/example.jpg|123|456"
    mask = np.full((12, 16), 255, dtype=np.uint8)
    ai = np.full((12, 16, 3), 127, dtype=np.uint8)
    boxes = [(1.0, 2.0, 10.0, 11.0)]

    cache.save(key, mask, ai, boxes)
    loaded = cache.load(key)

    assert loaded is not None
    loaded_mask, loaded_ai, loaded_boxes = loaded
    np.testing.assert_array_equal(loaded_mask, mask)
    np.testing.assert_array_equal(loaded_ai, ai)
    assert loaded_boxes == boxes
    assert cache.root.is_dir()

    cache.close()
    assert not cache.root.exists()


def test_session_cache_rejects_different_source_key(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("humanpro.session_cache._application_directory", lambda: tmp_path)
    cache = SessionPreviewCache()
    cache.save("source-a", np.zeros((4, 4), dtype=np.uint8), None, [])

    assert cache.load("source-b") is None
    cache.close()


def test_session_cache_removes_stale_data_at_startup(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("humanpro.session_cache._application_directory", lambda: tmp_path)
    stale = tmp_path / ".ap_session_cache"
    stale.mkdir()
    (stale / "leftover").write_text("crashed session", encoding="utf-8")

    cache = SessionPreviewCache()

    assert list(cache.root.iterdir()) == []
    cache.close()
