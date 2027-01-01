import numpy as np
import pytest

from area_mapping.atlas import AreaMap
from area_mapping.global_atlas import GlobalAtlas
from area_mapping.mapper import AreaMapper
from synthetic_world import SCREEN_SHAPE, make_world, walk


@pytest.fixture(scope="module")
def route():
    return make_world(height=144, width=960, seed=40)


def _patch(world, area_id, x0, x1, y0=0, y1=144, at=(0, 0)):
    """A fully known patch of world[y0:y1, x0:x1] placed at world coords at."""
    area = AreaMap(area_id)
    area.paint(at[0], at[1], world[y0:y1, x0:x1])
    return area.pop_patch()


# --- Happy path -----------------------------------------------------------

def test_two_workers_finding_the_same_town_share_one_area(route):
    """Covers AE4: each worker's local coordinates differ, but both pieces
    land in one global area at consistent positions."""
    atlas = GlobalAtlas(SCREEN_SHAPE)
    worker0 = [_patch(route, -1, 0, 320)]
    worker1 = [_patch(route, -1, 160, 480, at=(1000, 50))]

    updates, stats = atlas.merge([worker0, worker1])

    assert stats.areas_total == 1
    assert stats.areas_new == 1
    assert stats.known_pixels == 144 * 480
    global_id, dx, dy = updates[1].renames[-1]
    assert global_id == updates[0].renames[-1][0]
    assert (dx, dy) == (160 - 1000, -50)


def test_disjoint_areas_get_distinct_ids():
    atlas = GlobalAtlas(SCREEN_SHAPE)
    a = make_world(seed=41)
    b = make_world(seed=42)

    updates, stats = atlas.merge([[_patch(a, -1, 0, 160)], [_patch(b, -1, 0, 160)]])

    assert stats.areas_total == 2
    assert updates[0].renames[-1][0] != updates[1].renames[-1][0]


def test_route_entered_from_two_sides_fuses_once_pieces_overlap(route):
    """A route mapped as two separate pieces becomes one area once a patch
    bridging them arrives; the area total drops and an alias is issued."""
    atlas = GlobalAtlas(SCREEN_SHAPE)
    updates, stats = atlas.merge([[_patch(route, -1, 0, 320)], [_patch(route, -1, 640, 960)]])
    assert stats.areas_total == 2
    left_id = updates[0].renames[-1][0]
    right_id = updates[1].renames[-1][0]

    # Worker 0 keeps walking east in its area until it reaches the right piece.
    bridge = _patch(route, left_id, 320, 800, at=(320, 0))
    updates, stats = atlas.merge([[bridge], []])

    assert stats.areas_total == 1
    assert stats.areas_fused == 1
    assert right_id in updates[1].aliases or left_id in updates[1].aliases
    survivor = next(iter(atlas.areas.values()))
    assert survivor.known_pixels == 144 * 960


def test_areas_painted_below_a_hud_band_share_and_fuse(route):
    """Workers paint only the screen minus learned HUD bands: with a 16-row
    HUD removed and a camera that only scrolls horizontally, every patch is
    128 rows tall, shorter than the screen. Such pieces still share one
    area, and fuse once a bridging patch arrives."""
    atlas = GlobalAtlas(SCREEN_SHAPE)
    updates, stats = atlas.merge(
        [[_patch(route, -1, 0, 320, y0=16)], [_patch(route, -1, 160, 480, y0=16, at=(1000, 50))]]
    )
    left_id = updates[0].renames[-1][0]
    assert stats.areas_total == 1
    assert updates[1].renames[-1] == (left_id, 160 - 1000, -50)

    updates, stats = atlas.merge([[_patch(route, -1, 640, 960, y0=16)]])
    right_id = updates[0].renames[-1][0]
    assert stats.areas_total == 2

    bridge = _patch(route, left_id, 480, 800, y0=16, at=(480, 0))
    updates, stats = atlas.merge([[bridge]])

    assert stats.areas_total == 1
    assert stats.areas_fused == 1
    assert right_id in updates[0].aliases or left_id in updates[0].aliases
    assert next(iter(atlas.areas.values())).known_pixels == 128 * 960


# --- Edge cases -----------------------------------------------------------

def test_empty_merge_changes_nothing():
    atlas = GlobalAtlas(SCREEN_SHAPE)

    updates, stats = atlas.merge([[], []])

    assert stats.areas_total == 0
    assert all(not u.patches and not u.renames for u in updates)


def test_reapplying_a_known_patch_adds_no_pixels(route):
    atlas = GlobalAtlas(SCREEN_SHAPE)
    updates, _ = atlas.merge([[_patch(route, -1, 0, 320)]])
    global_id = updates[0].renames[-1][0]

    _, stats = atlas.merge([[_patch(route, global_id, 0, 320)]])

    assert stats.known_pixels == 144 * 320
    assert stats.areas_total == 1


def test_three_areas_bridged_by_one_patch_end_up_as_one():
    """One patch can connect more areas than a single sync fuses; walking the
    connected stretch again, with nothing new to reveal, finishes the job."""
    world = make_world(height=144, width=1280, seed=45)
    atlas = GlobalAtlas(SCREEN_SHAPE)
    updates, stats = atlas.merge(
        [[_patch(world, -1, 0, 320)], [_patch(world, -1, 480, 800)], [_patch(world, -1, 960, 1280)]]
    )
    assert stats.areas_total == 3
    left_id = updates[0].renames[-1][0]

    atlas.merge([[_patch(world, left_id, 160, 1120, at=(160, 0))]])
    _, stats = atlas.merge([[_patch(world, left_id, 480, 1120, at=(480, 0))]])

    assert stats.areas_total == 1
    assert stats.known_pixels == 144 * 1280


def test_fusion_that_failed_completes_when_the_patches_are_resent(route, monkeypatch):
    """Workers re-send their patches after a failed merge. By then the atlas
    already holds the pixels, but the areas they connect must still fuse."""
    atlas = GlobalAtlas(SCREEN_SHAPE)
    updates, stats = atlas.merge([[_patch(route, -1, 0, 320)], [_patch(route, -1, 640, 960)]])
    assert stats.areas_total == 2
    left_id = updates[0].renames[-1][0]
    bridge = _patch(route, left_id, 320, 800, at=(320, 0))

    def failing_find(*args, **kwargs):
        raise RuntimeError("search failed")

    with monkeypatch.context() as patched:
        patched.setattr(atlas.areas, "find", failing_find)
        with pytest.raises(RuntimeError, match="search failed"):
            atlas.merge([[bridge]])

    _, stats = atlas.merge([[bridge]])

    assert stats.areas_total == 1
    assert stats.areas_fused == 1
    assert stats.known_pixels == 144 * 960


def test_different_places_with_the_same_tileset_never_fuse():
    atlas = GlobalAtlas(SCREEN_SHAPE)
    a = make_world(seed=43, tileset_size=4)
    b = make_world(seed=44, tileset_size=4)

    _, stats = atlas.merge([[_patch(a, -1, 0, 320)], [_patch(b, -1, 0, 320)]])

    assert stats.areas_total == 2


def test_updates_share_no_arrays_with_internal_state(route):
    atlas = GlobalAtlas(SCREEN_SHAPE)
    updates, _ = atlas.merge([[_patch(route, -1, 0, 320)]])

    updates[0].patches[0].pixels[:] = 0

    area = next(iter(atlas.areas.values()))
    assert np.array_equal(area.crop_patch(0, 0, 320, 144).pixels, route[:, 0:320])


# --- Integration ----------------------------------------------------------

def test_workers_converge_on_the_global_atlas(route):
    """Two real mappers explore overlapping parts of one route; after a
    sync both hold the same global id and all of each other's territory,
    and later revealed-pixel counts exclude what the other worker found."""
    atlas = GlobalAtlas(SCREEN_SHAPE)
    mappers = [AreaMapper(), AreaMapper()]
    for mapper, start in zip(mappers, [0, 200]):
        frames, _ = walk(route, (start, 0), [(16, 0)] * 10)
        for f in frames:
            mapper.observe(f)

    updates, stats = atlas.merge([m.pending_patches() for m in mappers])
    for mapper, update in zip(mappers, updates):
        mapper.apply_update(update)

    assert stats.areas_total == 1
    global_id = next(iter(atlas.areas))
    for mapper in mappers:
        assert list(mapper.areas) == [global_id]
        assert mapper.areas[global_id].known_pixels == stats.known_pixels
        assert mapper.current_area_id == global_id

    # Worker 0 walks into territory worker 1 already mapped: nothing new.
    frames, _ = walk(route, (160, 0), [(16, 0)] * 5)
    revealed = sum(mappers[0].observe(f) for f in frames[1:])
    assert revealed == 0
