from __future__ import annotations

import numpy as np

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
    assert coordinator.cached(second) is image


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
    assert coordinator.cached(first) is image
    assert coordinator.begin(third)
    assert coordinator.publish(third, image)

    assert coordinator.cached(second) is None
    assert coordinator.cached(first) is image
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
    import pytest

    with pytest.raises(ValueError, match="dimensions must match"):
        coordinator.publish(current, wrong_size)
    assert coordinator.cache_bytes == 0

