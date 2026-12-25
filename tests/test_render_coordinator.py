from __future__ import annotations

import numpy as np
import pytest

from humanpro.render_contract import RenderRequest
from humanpro.render_coordinator import RenderCoordinator


def request(generation: int, *, recipe: str = "{}") -> RenderRequest:
    return RenderRequest(
        document_id="photo-1",
        generation=generation,
        source_key="/photos/one.jpg",
        recipe_json=recipe,
        output_size=(64, 48),
    )


def test_stale_generation_cannot_publish_or_replace_current() -> None:
    coordinator = RenderCoordinator()
    old = request(1)
    current = request(2)

    assert coordinator.begin(current)
    assert not coordinator.begin(old)
    assert not coordinator.begin(current)  # generations are single-use tokens
    assert not coordinator.publish(old, np.zeros((48, 64, 3), dtype=np.uint8))
    assert coordinator.is_current(current)
    assert coordinator.cached(old) is None


def test_identical_render_is_reused_across_generations() -> None:
    coordinator = RenderCoordinator()
    first = request(1)
    second = request(2)
    image = np.full((48, 64, 3), 127, dtype=np.uint8)

    assert coordinator.begin(first)
    assert coordinator.publish(first, image)
    assert coordinator.begin(second)
    cached = coordinator.cached(second)
    assert cached is not None
    np.testing.assert_array_equal(cached, image)
    assert not np.shares_memory(cached, image)
    assert not cached.flags.writeable


def test_cache_is_bounded_and_evicts_least_recently_used() -> None:
    coordinator = RenderCoordinator(max_cache_bytes=64 * 48 * 3 * 2)
    first = request(1)
    second = request(2, recipe='{"temperature":1}')
    third = request(3, recipe='{"temperature":2}')
    image = np.zeros((48, 64, 3), dtype=np.uint8)

    assert coordinator.begin(first)
    assert coordinator.publish(first, image)
    assert coordinator.begin(second)
    assert coordinator.publish(second, image)
    cached_first = coordinator.cached(first)
    assert cached_first is not None
    np.testing.assert_array_equal(cached_first, image)
    assert coordinator.begin(third)
    assert coordinator.publish(third, image)

    assert coordinator.cached(second) is None
    cached_first = coordinator.cached(first)
    assert cached_first is not None
    np.testing.assert_array_equal(cached_first, image)
    assert coordinator.cache_bytes == image.nbytes * 2


def test_invalidate_rejects_inflight_work() -> None:
    coordinator = RenderCoordinator()
    pending = request(4)
    assert coordinator.begin(pending)

    next_generation = coordinator.invalidate(pending.document_id)

    assert next_generation == 5
    assert not coordinator.is_current(pending)
    assert not coordinator.publish(pending, np.zeros((48, 64, 3), dtype=np.uint8))


def test_publish_rejects_dimensions_that_do_not_match_request() -> None:
    coordinator = RenderCoordinator()
    current = request(1)
    assert coordinator.begin(current)

    wrong_size = np.zeros((47, 64, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="dimensions must match"):
        coordinator.publish(current, wrong_size)
    assert coordinator.cache_bytes == 0




def test_cache_snapshot_isolated_from_source_and_read_only() -> None:
    coordinator = RenderCoordinator()
    current = request(1)
    source = np.full((48, 64, 3), 32, dtype=np.uint8)
    assert coordinator.begin(current)
    assert coordinator.publish(current, source)

    source[:] = 255
    cached = coordinator.cached(current)
    assert cached is not None
    assert np.all(cached == 32)
    assert not cached.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        cached[0, 0, 0] = 0
    with pytest.raises(ValueError):
        cached.setflags(write=True)
