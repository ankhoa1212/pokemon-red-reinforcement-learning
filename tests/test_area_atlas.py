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


# --- Verify ---------------------------------------------------------------

def test_verify_accepts_the_true_position(world):
    area = _mapped(world, [(0, 0), (160, 0)])

    match = area.verify(window(world, 64, 0), 64, 0)

    assert (match.area_id, match.x, match.y, match.mismatch) == (0, 64, 0, 0.0)


def test_verify_rejects_a_shifted_position(world):
    area = _mapped(world, [(0, 0), (160, 0)])

    assert area.verify(window(world, 64, 0), 72, 0) is None


def test_verify_tolerates_moved_sprites(world):
    area = _mapped(world, [(0, 0)])
    view = with_sprite(with_sprite(window(world, 0, 0), 20, 20), 100, 80)

    assert area.verify(view, 0, 0).mismatch > 0


def test_verify_accepts_a_frame_hanging_off_the_map_by_less_than_half(world):
    area = _mapped(world, [(0, 0)])

    assert area.verify(window(world, 64, 0), 64, 0) is not None
    assert area.verify(window(world, 96, 0), 96, 0) is None


def test_verify_compares_only_valid_pixels(world):
    area = _mapped(world, [(0, 0)])
    view = window(world, 0, 0)
    view[:, 100:] = 0
    valid = np.ones_like(view, dtype=bool)
    valid[:, 100:] = False

    assert area.verify(view, 0, 0) is None
    assert area.verify(view, 0, 0, valid) is not None


def test_read_does_not_grow_the_canvas(world):
    area = _mapped(world, [(0, 0)])
    shape = area.pixels.shape

    pixels, known = area.read(-50, -50, 50, 50)

    assert area.pixels.shape == shape
    assert not known[:50].any() and known[50:, 50:].all()
    assert np.array_equal(pixels[50:, 50:], window(world, 0, 0)[:50, :50])


def test_shifted_copies_keep_unsynced_painting_dirty(world):
    area = _mapped(world, [(0, 0)])

    moved = area.shifted(10, -5, area_id=7)

    patch = moved.pending_patch()
    assert moved.has_unsynced and moved.known_pixels == area.known_pixels
    assert (patch.area_id, patch.x, patch.y) == (7, 10, -5)
    area.mark_synced()
    assert not area.shifted(1, 1).has_unsynced


# --- Ambiguity ------------------------------------------------------------

def test_two_close_candidates_at_different_positions_in_one_area_are_ambiguous():
    matches = [Match(0, 0, 0, 0.010), Match(0, 64, 0, 0.015)]

    assert best_unambiguous(matches) is None


def test_identical_places_in_different_areas_pick_the_best():
    """Look-alike places in different areas are not ambiguous: the atlas
    fuses areas that match, so the best match is taken."""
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


def test_volatile_marks_travel_with_patches(world):
    area = _mapped(world, [(0, 0)])
    view = window(world, 0, 0)
    view[10:30, 10:30] = 255 - view[10:30, 10:30]
    area.note_changes(0, 0, view)
    copy = AreaMap(0)

    copy.apply_patch(area.pop_patch())

    assert copy.volatile.sum() == area.volatile.sum() > 0
