import time

import numpy as np
import pytest

from area_mapping.atlas import AreaMap, Match, best_unambiguous
from synthetic_world import make_world, window, with_sprite


@pytest.fixture(scope="module")
def world():
    return make_world(height=600, width=800, seed=2)


def _mapped(world, positions, area_id=0):
    area = AreaMap(area_id)
    for x, y in positions:
        area.paint(x, y, window(world, x, y))
    return area


# --- Painting -------------------------------------------------------------

def test_overlapping_paint_counts_only_newly_known_pixels(world):
    area = AreaMap(0)

    first = area.paint(0, 0, window(world, 0, 0))
    second = area.paint(16, 0, window(world, 16, 0))

    assert first == 144 * 160
    assert second == 144 * 16
    assert area.known_pixels == 144 * 176


def test_painting_at_negative_offsets_grows_without_moving_prior_content(world):
    area = AreaMap(0)
    area.paint(0, 0, window(world, 200, 200))

    area.paint(-300, -250, window(world, 0, 0))

    patch = area.crop_patch(0, 0, 160, 144)
    assert np.array_equal(patch.pixels, window(world, 200, 200))
    assert patch.known.all()


def test_first_write_wins(world):
    area = AreaMap(0)
    area.paint(0, 0, window(world, 0, 0))

    area.paint(0, 0, np.zeros((144, 160), dtype=np.uint8))

    assert np.array_equal(area.crop_patch(0, 0, 160, 144).pixels, window(world, 0, 0))


def test_pop_patch_covers_painted_region_once(world):
    area = AreaMap(5)
    area.paint(10, 20, window(world, 0, 0))

    patch = area.pop_patch()

    assert (patch.area_id, patch.x, patch.y, patch.pixels.shape) == (5, 10, 20, (144, 160))
    assert area.pop_patch() is None


def test_applied_patches_are_not_marked_dirty(world):
    source = _mapped(world, [(0, 0)])
    target = AreaMap(0)

    target.apply_patch(source.pop_patch())

    assert target.known_pixels == 144 * 160
    assert target.pop_patch() is None


# --- Locate ---------------------------------------------------------------

def test_locate_finds_exact_position_of_a_crop(world):
    area = _mapped(world, [(x, y) for x in range(0, 320, 16) for y in range(0, 240, 16)])

    matches = area.locate(window(world, 128, 96))

    assert matches[0].x == 128 and matches[0].y == 96


def test_locate_tolerates_moved_sprites(world):
    """Covers AE2: NPCs at new positions do not block re-identification."""
    area = _mapped(world, [(x, 0) for x in range(0, 320, 16)])
    view = window(world, 64, 0)
    for sx, sy in [(10, 10), (60, 30), (110, 90), (30, 110), (130, 20), (80, 70)]:
        view = with_sprite(view, sx, sy)

    match = best_unambiguous(area.locate(view))

    assert (match.x, match.y) == (64, 0)


def test_locate_rejects_content_from_an_unrelated_world(world):
    area = _mapped(world, [(0, 0), (160, 0)])
    other = make_world(seed=77)

    assert area.locate(window(other, 0, 0)) == []


def test_locate_rejects_a_similar_place_with_different_large_features(world):
    """A place sharing background tiles but with a different large feature
    (furniture, a building) must not match, unlike a moved sprite."""
    area = _mapped(world, [(0, 0)])
    look_alike = window(world, 0, 0)
    look_alike[40:80, 50:110] = 0

    assert area.locate(look_alike) == []


def test_locate_requires_half_the_frame_to_overlap_known_pixels(world):
    area = _mapped(world, [(0, 0)])

    # Only the left quarter of this view overlaps the mapped region.
    assert area.locate(window(world, 120, 0)) == []


def test_locate_on_an_empty_map_returns_no_match():
    assert AreaMap(0).locate(np.zeros((144, 160), dtype=np.uint8)) == []


def test_locate_near_restricts_the_search(world):
    area = _mapped(world, [(x, 0) for x in range(0, 640, 16)])
    view = window(world, 400, 0)

    assert area.locate(view, near=(0, 0), radius=160) == []
    assert area.locate(view, near=(380, 0), radius=160)[0].x == 400


def test_locate_on_a_large_map_stays_well_under_an_emulator_step():
    big_world = make_world(height=2000, width=2000, seed=4)
    area = AreaMap(0)
    area.paint(0, 0, big_world)
    view = window(big_world, 1200, 900)

    start = time.perf_counter()
    matches = area.locate(view)
    elapsed = time.perf_counter() - start

    assert (matches[0].x, matches[0].y) == (1200, 900)
    # Generous bound: one relocalization per segment start, not per step.
    assert elapsed < 1.0, f"locate took {elapsed:.3f}s"


# --- Ambiguity ------------------------------------------------------------

def test_two_close_candidates_at_different_positions_in_one_area_are_ambiguous():
    matches = [Match(0, 0, 0, 0.010), Match(0, 64, 0, 0.015)]

    assert best_unambiguous(matches) is None


def test_identical_places_in_different_areas_pick_the_best():
    matches = [Match(0, 0, 0, 0.010), Match(1, 64, 0, 0.011)]

    assert best_unambiguous(matches) == matches[0]


def test_a_clearly_best_candidate_is_unambiguous():
    matches = [Match(0, 0, 0, 0.001), Match(0, 64, 0, 0.12)]

    assert best_unambiguous(matches) == matches[0]


# --- Volatile pixels --------------------------------------------------------

def test_note_changes_marks_known_pixels_that_differ(world):
    area = _mapped(world, [(0, 0)])
    view = window(world, 0, 0)
    view[100:120, 20:40] = 255 - view[100:120, 20:40]

    area.note_changes(0, 0, view)

    patch = area.crop_patch(0, 0, 160, 144)
    changed = view != window(world, 0, 0)
    assert patch.volatile is not None
    assert np.array_equal(patch.volatile, changed & (np.abs(view.astype(int) - window(world, 0, 0)) > 16))


def test_note_changes_ignores_a_frame_that_does_not_fit_the_map(world):
    area = _mapped(world, [(0, 0)])

    area.note_changes(0, 0, window(make_world(seed=55), 0, 0))

    assert not area.volatile.any()


def _animation_phase(world, seed):
    """The view at (64, 0) with its bottom band in one animation phase."""
    view = window(world, 64, 0)
    view[120:144, :] = np.random.RandomState(seed).choice([0, 85, 153, 255], size=(24, 160))
    return view


def test_locate_ignores_volatile_regions(world):
    """Covers AE2 outdoors: an animated region seen changing is excluded,
    so re-entry still matches whichever phase the animation is in."""
    area = _mapped(world, [(x, 0) for x in range(0, 320, 16)])
    assert best_unambiguous(area.locate(_animation_phase(world, 1))) is None
    area.note_changes(64, 0, _animation_phase(world, 1))
    area.note_changes(64, 0, _animation_phase(world, 2))

    match = best_unambiguous(area.locate(_animation_phase(world, 1)))

    assert (match.x, match.y) == (64, 0)


def test_volatile_marks_travel_with_patches(world):
    area = _mapped(world, [(0, 0)])
    view = window(world, 0, 0)
    view[10:30, 10:30] = 255 - view[10:30, 10:30]
    area.note_changes(0, 0, view)
    copy = AreaMap(0)

    copy.apply_patch(area.pop_patch())

    assert copy.volatile.sum() == area.volatile.sum() > 0


def test_locate_finds_a_view_in_a_large_repetitive_map_with_volatile_regions():
    """Regression from the real run: on a big, repetitive outdoor map where
    animated water and baked-in sprites made a third of the pixels
    volatile, the coarse search ranked small flat overlaps above the true
    placement and missed it."""
    world = make_world(height=480, width=480, seed=12, tileset_size=6)
    world[200:280, 40:440] = 255  # a long flat path
    area = AreaMap(0)
    area.paint(0, 0, world)
    rng = np.random.RandomState(0)
    for _ in range(60):
        y, x = rng.randint(0, 460), rng.randint(0, 460)
        area.volatile[y:y + 20, x:x + 20] = True
    area.volatile[300:400, :] = True

    found = 0
    for x, y in [(16, 16), (160, 40), (300, 120), (64, 170), (240, 300)]:
        match = best_unambiguous(area.locate(window(world, x, y)))
        found += match is not None and (match.x, match.y) == (x, y)

    assert found == 5
