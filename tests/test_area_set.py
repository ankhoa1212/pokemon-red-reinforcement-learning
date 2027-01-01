import time

import numpy as np
import pytest

from area_mapping import area_set
from area_mapping.area_set import AreaSet, grid_squares, square_hashes
from area_mapping.atlas import AreaMap, best_unambiguous
from synthetic_world import make_field, make_world, window, with_sprite


@pytest.fixture(scope="module")
def world():
    return make_world(height=600, width=800, seed=2)


def _mapped(world, positions, area_id=0):
    area = AreaMap(area_id)
    for x, y in positions:
        area.paint(x, y, window(world, x, y))
    return area


def _set_of(*areas):
    areas_by_id = AreaSet()
    for area in areas:
        areas_by_id[area.area_id] = area
    return areas_by_id


# --- Finding a view ---------------------------------------------------------

def test_find_gives_the_exact_position_of_a_crop(world):
    areas = _set_of(_mapped(world, [(x, y) for x in range(0, 320, 16) for y in range(0, 240, 16)]))

    matches = areas.find(window(world, 128, 96))

    assert (matches[0].area_id, matches[0].x, matches[0].y) == (0, 128, 96)


def test_find_tolerates_moved_sprites(world):
    """Covers AE2: NPCs at new positions do not block re-identification."""
    areas = _set_of(_mapped(world, [(x, 0) for x in range(0, 320, 16)]))
    view = window(world, 64, 0)
    for sx, sy in [(10, 10), (60, 30), (110, 90), (30, 110), (130, 20), (80, 70)]:
        view = with_sprite(view, sx, sy)

    match = best_unambiguous(areas.find(view))

    assert (match.x, match.y) == (64, 0)


def test_find_rejects_content_from_an_unrelated_world(world):
    areas = _set_of(_mapped(world, [(0, 0), (160, 0)]))

    assert areas.find(window(make_world(seed=77), 0, 0)) == []


def test_find_rejects_a_similar_place_with_different_large_features(world):
    """A place sharing background tiles but with a different large feature
    (furniture, a building) must not match, unlike a moved sprite."""
    areas = _set_of(_mapped(world, [(0, 0)]))
    look_alike = window(world, 0, 0)
    look_alike[40:80, 50:110] = 0

    assert areas.find(look_alike) == []


def test_find_requires_half_the_frame_to_overlap_known_pixels(world):
    areas = _set_of(_mapped(world, [(0, 0)]))

    # Only the left quarter of this view overlaps the mapped region.
    assert areas.find(window(world, 120, 0)) == []


def test_find_in_an_empty_set_returns_no_match():
    assert AreaSet().find(np.zeros((144, 160), dtype=np.uint8)) == []


def test_find_ignores_a_view_with_no_texture(world):
    areas = _set_of(_mapped(world, [(0, 0)]))

    assert areas.find(np.full((144, 160), 85, dtype=np.uint8)) == []


def test_find_picks_the_right_area_among_many():
    worlds = [make_world(height=320, width=320, seed=100 + i) for i in range(12)]
    areas = _set_of(*(_mapped(w, [(0, 0), (160, 0), (0, 144), (160, 144)], area_id=i) for i, w in enumerate(worlds)))

    match = best_unambiguous(areas.find(window(worlds[7], 96, 80)))

    assert (match.area_id, match.x, match.y) == (7, 96, 80)


def test_find_near_restricts_the_search(world):
    areas = _set_of(_mapped(world, [(x, 0) for x in range(0, 640, 16)]))
    view = window(world, 400, 0)

    assert areas.find(view, area_id=0, near=(0, 0), radius=160) == []
    assert areas.find(view, area_id=0, near=(380, 0), radius=160)[0].x == 400


def test_find_skips_the_excluded_and_other_areas(world):
    first = _mapped(world, [(0, 0)], area_id=0)
    second = AreaMap(1)
    second.paint(500, 300, window(world, 0, 0))
    areas = _set_of(first, second)
    view = window(world, 0, 0)

    assert {m.area_id for m in areas.find(view)} == {0, 1}
    assert [m.area_id for m in areas.find(view, exclude=0)] == [1]
    assert [(m.area_id, m.x, m.y) for m in areas.find(view, area_id=1)] == [(1, 500, 300)]


def test_find_honours_the_valid_mask(world):
    areas = _set_of(_mapped(world, [(0, 0)]))
    view = window(world, 0, 0)
    valid = np.ones_like(view, dtype=bool)
    # Garbage where the view is marked invalid (e.g. pixels a patch never saw).
    view[:, 80:] = 0
    valid[:, 80:] = False

    assert areas.find(view) == []
    assert (areas.find(view, valid=valid)[0].x, areas.find(view, valid=valid)[0].y) == (0, 0)


def test_find_sees_territory_painted_after_the_area_was_added(world):
    area = _mapped(world, [(0, 0)])
    areas = _set_of(area)
    assert areas.find(window(world, 320, 0)) == []

    area.paint(320, 0, window(world, 320, 0))

    assert areas.find(window(world, 320, 0))[0].x == 320


def test_removed_areas_are_no_longer_found(world):
    areas = _set_of(_mapped(world, [(0, 0)], area_id=0), _mapped(world, [(0, 0)], area_id=1))

    del areas[0]
    assert areas.pop(5) is None
    popped = areas.pop(1)

    assert popped.area_id == 1 and len(areas) == 0
    assert areas.find(window(world, 0, 0)) == []


def test_replacing_an_area_reindexes_it_at_its_new_coordinates(world):
    area = _mapped(world, [(0, 0)], area_id=3)
    areas = _set_of(area)
    areas.find(window(world, 0, 0))

    areas[3] = area.shifted(40, -24)

    assert [(m.x, m.y) for m in areas.find(window(world, 0, 0))] == [(40, -24)]


def test_an_area_must_be_stored_under_its_own_id(world):
    with pytest.raises(ValueError):
        AreaSet()[1] = AreaMap(2)


def test_find_does_not_place_a_uniform_field_by_the_player_sprite():
    """In a uniform field only the squares around the player sprite are
    distinctive, and they point to where the sprite was first painted. That
    is not evidence of where the view is, so there must be no match."""
    field = make_field(480, 640)
    area = AreaMap(0)
    for x in range(0, 400, 16):
        for y in range(0, 200, 16):
            area.paint(x, y, with_sprite(window(field, x, y), 64, 60))
    areas = _set_of(area)
    view = with_sprite(window(field, 320, 160), 64, 60)
    assert area.verify(view, 0, 0) is not None
    assert area.verify(view, 320, 160) is not None

    assert best_unambiguous(areas.find(view)) is None


def _shared_tileset_areas(count):
    """Areas with different layouts of the same four tiles, like the many
    caves and routes of one game."""
    tiles = make_world(height=8, width=32, seed=1).reshape(8, 4, 8).transpose(1, 0, 2)
    areas = AreaSet()
    worlds = []
    for i in range(count):
        layout = np.random.RandomState(100 + i).randint(0, 4, size=(60, 60))
        worlds.append(tiles[layout].transpose(0, 2, 1, 3).reshape(480, 480))
        areas[i] = AreaMap(i)
        areas[i].paint(0, 0, worlds[i])
    return areas, worlds


def test_find_keeps_working_as_areas_with_a_shared_tileset_accumulate():
    """Every square of a small tileset is common once there are many areas;
    the search must use the rarest ones it has rather than skip them all."""
    areas, worlds = _shared_tileset_areas(20)

    for area_id, x, y in [(0, 37, 50), (7, 160, 8), (19, 300, 301)]:
        match = best_unambiguous(areas.find(with_sprite(window(worlds[area_id], x, y), 64, 60)))

        assert (match.area_id, match.x, match.y) == (area_id, x, y)


def test_find_near_does_not_depend_on_other_areas():
    areas, worlds = _shared_tileset_areas(20)
    view = with_sprite(window(worlds[3], 100, 90), 64, 60)
    alone = _set_of(_mapped(worlds[3], [(0, 0), (160, 0), (0, 144), (160, 144)], area_id=3))

    crowded = areas.find(view, area_id=3, near=(96, 96), radius=160)

    assert crowded and crowded == alone.find(view, area_id=3, near=(96, 96), radius=160)


@pytest.mark.parametrize("others", [8, 40])
def test_look_alike_areas_do_not_crowd_out_the_right_one(others):
    """Rooms sharing a background outvote the partly explored right one."""
    background = make_world(height=144, width=160, seed=3)

    def room(seed):
        pixels = background.copy()
        pixels[40:88, 48:112] = make_world(height=48, width=64, seed=seed)
        return pixels

    areas = AreaSet()
    for i in range(others):
        areas[i] = AreaMap(i)
        areas[i].paint(0, 0, room(50 + i))
    areas[others] = AreaMap(others)
    areas[others].paint(0, 0, room(999)[:, :100])

    match = best_unambiguous(areas.find(room(999)))

    assert (match.area_id, match.x, match.y) == (others, 0, 0)


@pytest.mark.parametrize("field_side", [480, 1600])
def test_find_does_not_place_a_uniform_field_by_two_sprites(field_side):
    """Two sprites cover enough of the view to be voted for, but the field
    fits as well elsewhere."""
    field = make_field(field_side, field_side)

    def with_sprites(frame):
        return with_sprite(with_sprite(frame, 64, 60), 100, 30)

    area = AreaMap(0)
    area.paint(0, 0, with_sprites(window(field, 0, 0)))
    area.paint(0, 0, field)

    assert best_unambiguous(_set_of(area).find(with_sprites(window(field, 320, 160)))) is None


def test_replacing_areas_over_and_over_does_not_grow_the_index(world):
    areas = _set_of(_mapped(world, [(0, 0)]))
    view = window(world, 0, 0)
    areas.find(view)
    indexed = sum(map(len, areas._postings.values()))

    for i in range(1, 20):
        areas[i] = areas.pop(i - 1).shifted(8, 0, area_id=i)
        assert [(m.area_id, m.x, m.y) for m in areas.find(view)] == [(i, 8 * i, 0)]

    assert sum(map(len, areas._postings.values())) <= 3 * indexed


# --- Volatile pixels --------------------------------------------------------

def _animation_phase(world, seed):
    """The view at (64, 0) with its bottom band in one animation phase."""
    view = window(world, 64, 0)
    view[120:144, :] = np.random.RandomState(seed).choice([0, 85, 153, 255], size=(24, 160))
    return view


def test_find_ignores_volatile_regions(world):
    """Covers AE2 outdoors: an animated region seen changing is excluded,
    so re-entry still matches whichever phase the animation is in."""
    area = _mapped(world, [(x, 0) for x in range(0, 320, 16)])
    areas = _set_of(area)
    assert best_unambiguous(areas.find(_animation_phase(world, 1))) is None
    area.note_changes(64, 0, _animation_phase(world, 1))
    area.note_changes(64, 0, _animation_phase(world, 2))

    match = best_unambiguous(areas.find(_animation_phase(world, 1)))

    assert (match.x, match.y) == (64, 0)


def test_find_locates_views_in_a_large_repetitive_map_with_volatile_regions():
    """Regression from the real run: on a big, repetitive outdoor map where
    animated water and baked-in sprites made a third of the pixels
    volatile, an earlier search missed the true placement."""
    world = make_world(height=480, width=480, seed=12, tileset_size=6)
    world[200:280, 40:440] = 255  # a long flat path
    area = AreaMap(0)
    area.paint(0, 0, world)
    rng = np.random.RandomState(0)
    for _ in range(60):
        y, x = rng.randint(0, 460), rng.randint(0, 460)
        area.volatile[y:y + 20, x:x + 20] = True
    area.volatile[300:400, :] = True
    areas = _set_of(area)

    found = 0
    for x, y in [(16, 16), (160, 40), (300, 120), (64, 170), (240, 300)]:
        match = best_unambiguous(areas.find(window(world, x, y)))
        found += match is not None and (match.x, match.y) == (x, y)

    assert found == 5


# --- Cost -------------------------------------------------------------------

def test_verification_work_does_not_grow_with_the_number_of_areas(monkeypatch):
    """Only the best-voted placements are checked pixel by pixel, however
    many areas there are; the old search ran a full template match in
    every area for every query."""
    worlds = [make_world(height=320, width=320, seed=200 + i) for i in range(60)]
    areas = _set_of(*(_mapped(w, [(0, 0), (160, 0), (0, 144), (160, 144)], area_id=i) for i, w in enumerate(worlds)))
    calls = []
    original = AreaMap.verify
    monkeypatch.setattr(AreaMap, "verify", lambda self, *a, **k: calls.append(self.area_id) or original(self, *a, **k))

    match = best_unambiguous(areas.find(window(worlds[41], 32, 48)))
    unseen = areas.find(window(make_world(seed=999), 0, 0))

    assert (match.area_id, match.x, match.y) == (41, 32, 48)
    assert unseen == []
    assert len(calls) <= 5


def test_find_on_a_large_map_stays_well_under_an_emulator_step():
    big_world = make_world(height=2000, width=2000, seed=4)
    area = AreaMap(0)
    area.paint(0, 0, big_world)
    areas = _set_of(area)
    view = window(big_world, 1200, 900)

    start = time.perf_counter()
    matches = areas.find(view)
    elapsed = time.perf_counter() - start

    assert (matches[0].x, matches[0].y) == (1200, 900)
    # Generous bound covering the first search, which also indexes the
    # whole 4-megapixel map; one search per segment start, not per step.
    assert elapsed < 1.0, f"find took {elapsed:.3f}s"


# --- Hashing ----------------------------------------------------------------

def test_grid_squares_match_square_hashes_on_the_grid():
    pixels = make_world(height=256, width=320, seed=3)
    pixels[0:16, 0:16] = 85
    known = np.ones_like(pixels, dtype=bool)
    known[40:50, 100:200] = False

    hashes, usable = grid_squares(pixels, known)

    expected = square_hashes(pixels)[::area_set.STRIDE, ::area_set.STRIDE]
    assert np.array_equal(hashes, expected)
    assert not usable[0, 0]  # a flat square
    assert not usable[5, 12]  # overlaps unknown pixels
    assert usable[20, 20]
