import numpy as np
import pytest

import area_mapping.mapper as mapper_module
from area_mapping.global_atlas import AtlasUpdate
from area_mapping.mapper import AreaMapper
from synthetic_world import (
    battle_frame,
    load_bedroom_frames,
    make_field,
    make_world,
    walk,
    window,
    with_sprite,
)

EAST = (16, 0)
WEST = (-16, 0)
SOUTH = (0, 16)


@pytest.fixture(scope="module")
def town():
    return make_world(height=480, width=800, seed=10)


@pytest.fixture(scope="module")
def house():
    return make_world(height=320, width=320, seed=20)


def _feed(mapper, frames):
    return sum(mapper.observe(f) for f in frames)


def _covered(positions, shape=(144, 160)):
    """Pixel count of the union of screen windows at positions."""
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    mask = np.zeros((max(ys) - min(ys) + shape[0], max(xs) - min(xs) + shape[1]), dtype=bool)
    for x, y in positions:
        mask[y - min(ys):y - min(ys) + shape[0], x - min(xs):x - min(xs) + shape[1]] = True
    return int(mask.sum())


# --- Happy path -----------------------------------------------------------

def test_walking_one_world_builds_one_area_with_exact_territory(town):
    mapper = AreaMapper()
    frames, positions = walk(town, (0, 0), [EAST] * 10 + [SOUTH] * 5 + [WEST] * 4)

    revealed = _feed(mapper, frames)

    assert len(mapper.areas) == 1
    assert revealed == _covered(positions)
    assert next(iter(mapper.areas.values())).known_pixels == revealed


def test_new_areas_get_negative_local_ids(town):
    mapper = AreaMapper()
    frames, _ = walk(town, (0, 0), [EAST] * 3)

    _feed(mapper, frames)

    assert list(mapper.areas) == [-1]


# --- Acceptance examples --------------------------------------------------

def _menu_overlay(frame, item):
    out = frame.copy()
    out[8:136, 88:156] = 255
    out[8:10, 88:156] = 0
    out[134:136, 88:156] = 0
    out[20 + 16 * item:28 + 16 * item, 94:100] = 0  # cursor
    return out


def test_menu_frames_add_no_pixels_and_no_area(town):
    """Covers AE1."""
    mapper = AreaMapper()
    frames, _ = walk(town, (0, 0), [EAST] * 3)
    _feed(mapper, frames)
    known_before = mapper.areas[-1].known_pixels

    menu = [_menu_overlay(frames[-1], item) for item in [0, 1, 2, 3, 2, 1]]
    revealed = _feed(mapper, menu + [frames[-1]])

    assert revealed == 0
    assert len(mapper.areas) == 1
    assert mapper.areas[-1].known_pixels == known_before


def test_returning_through_a_door_resumes_the_known_area(town, house):
    """Covers AE2: re-entry is recognized even after an NPC moved."""
    mapper = AreaMapper()
    outside, _ = walk(town, (0, 0), [EAST] * 6)
    _feed(mapper, outside)
    inside, _ = walk(house, (0, 0), [EAST] * 4)
    _feed(mapper, inside)
    assert len(mapper.areas) == 2
    town_id = [a for a in mapper.areas if mapper.areas[a].known_pixels][0]

    back = [with_sprite(window(town, 48, 0), 20, 30)]
    back_walk, _ = walk(town, (48, 0), [EAST])
    revealed = _feed(mapper, back + [with_sprite(back_walk[1], 4, 30)])

    assert len(mapper.areas) == 2
    assert mapper.current_area_id == town_id
    assert revealed == 0


def test_battle_screen_shake_never_creates_an_area(town):
    """Covers AE3."""
    mapper = AreaMapper()
    frames, _ = walk(town, (0, 0), [EAST] * 3)
    _feed(mapper, frames)
    battle = make_world(height=200, width=240, seed=30)
    shake = [window(battle, 40 + dx, 20) for dx in [0, 4, 0, -4, 0, 4, 0, -4, 0, 2, 0]]

    revealed = _feed(mapper, shake)

    assert revealed == 0
    assert len(mapper.areas) == 1


def test_battle_intro_slides_and_hit_shakes_never_create_an_area(town):
    """Covers AE3: sprites sliding in from both sides, then whole-screen
    hit shakes, add up to more than the promotion displacement, but a
    battle screen is not a place. The town resumes after the battle."""
    mapper = AreaMapper()
    frames, _ = walk(town, (0, 0), [EAST] * 3)
    _feed(mapper, frames)
    black = np.zeros((144, 160), dtype=np.uint8)
    battle = [battle_frame(slide=s) for s in (0, 48, 96)]
    battle += [battle_frame(slide=96, shake=dx) for dx in (0, 3, 0, -3, 0, 3, 6, 9, 12, 15, 18)]

    revealed = _feed(mapper, [black] + battle + [black, frames[-1]])
    back, _ = walk(town, (48, 0), [EAST])
    revealed += _feed(mapper, back[1:])

    assert revealed == 144 * 16
    assert len(mapper.areas) == 1
    assert mapper.current_area_id == -1


def test_still_camera_with_moving_npc_keeps_the_segment(town, monkeypatch):
    """Covers AE5: no break, no relocalization."""
    mapper = AreaMapper()
    frames, _ = walk(town, (0, 0), [EAST] * 3)
    _feed(mapper, frames)
    calls = []
    monkeypatch.setattr(mapper, "_relocalize", lambda view: calls.append(view))

    still = [with_sprite(frames[-1], 10 + 4 * i, 40) for i in range(8)]
    _feed(mapper, still)

    assert mapper.current_area_id == -1
    assert calls == []


def test_resuming_in_a_uniform_field_never_misplaces_the_land_beyond_it():
    """A battle interrupts a walk through a uniform field. The view after it
    fits the field anywhere, so the mapper must not rejoin its area at the
    wrong place and paint the land beyond the field there."""
    world = make_world(height=144, width=1120, seed=51)
    world[:, :640] = make_field(144, 640)
    frames, _ = walk(world, (0, 0), [(4, 0)] * 240)
    frames = [with_sprite(f, 64, 60) for f in frames]
    mapper = AreaMapper()

    _feed(mapper, frames[:61])
    assert mapper.areas[-1].known_pixels == 144 * (240 + 160)
    _feed(mapper, [battle_frame(slide=96)] + frames[60:])

    assert mapper.current_area_id == -2
    assert mapper.areas[-1].known_pixels == 144 * (240 + 160)
    assert mapper.areas[-2].known_pixels == 144 * (1120 - 240)


# --- Edge cases -----------------------------------------------------------

def test_short_segment_after_a_break_is_discarded(town, house):
    mapper = AreaMapper()
    _feed(mapper, walk(town, (0, 0), [EAST] * 3)[0])

    # One 8-pixel move is 5% of the screen width, below promotion.
    short, _ = walk(house, (0, 0), [(8, 0)])
    revealed = _feed(mapper, short + [window(town, 300, 300)])

    assert revealed == 0
    assert len(mapper.areas) == 1


def test_new_area_first_screen_counts_once_at_promotion(house):
    mapper = AreaMapper()
    frames, positions = walk(house, (0, 0), [EAST, EAST])

    per_step = [mapper.observe(f) for f in frames]

    assert per_step[0] == 0
    assert per_step[1] == _covered(positions[:2])
    assert per_step[2] == 144 * 16


def test_areas_survive_start_segment(town):
    mapper = AreaMapper()
    _feed(mapper, walk(town, (0, 0), [EAST] * 3)[0])

    mapper.start_segment()

    assert len(mapper.areas) == 1
    assert mapper.current_area_id is None


# --- Error path -----------------------------------------------------------

def test_internal_failure_is_contained(town, monkeypatch):
    mapper = AreaMapper()
    frames, _ = walk(town, (0, 0), [EAST] * 3)
    mapper.observe(frames[0])

    def boom(*args, **kwargs):
        raise RuntimeError("classifier failure")

    monkeypatch.setattr(mapper_module, "classify_motion", boom)
    assert mapper.observe(frames[1]) == 0
    monkeypatch.undo()

    assert _feed(mapper, frames[1:]) > 0


# --- Sync -----------------------------------------------------------------

def test_pending_patches_repeat_until_an_update_marks_them_synced(town):
    mapper = AreaMapper()
    _feed(mapper, walk(town, (0, 0), [EAST] * 3)[0])

    patches = mapper.pending_patches()

    assert len(patches) == 1
    assert patches[0].known.sum() == 144 * (160 + 48)
    # Not yet acknowledged (e.g. the merge failed): offered again.
    again = mapper.pending_patches()
    assert len(again) == 1
    assert again[0].known.sum() == patches[0].known.sum()

    mapper.apply_update(AtlasUpdate())

    assert mapper.pending_patches() == []


def test_territory_painted_after_the_offer_is_still_sent(town):
    mapper = AreaMapper()
    _feed(mapper, walk(town, (0, 0), [EAST] * 3)[0])
    mapper.pending_patches()
    # The worker keeps exploring before the update for that offer arrives.
    _feed(mapper, walk(town, (48, 0), [EAST] * 3)[0])

    mapper.apply_update(AtlasUpdate())

    patches = mapper.pending_patches()
    assert len(patches) == 1
    assert patches[0].known.sum() == 144 * (160 + 96)


# --- Real frames ----------------------------------------------------------

def test_real_bedroom_run_maps_two_rooms_without_merging_them():
    """Regression: the player's bedroom and the room downstairs share
    floor, walls, and void, but are distinct areas."""
    mapper = AreaMapper()

    _feed(mapper, load_bedroom_frames())

    assert len(mapper.areas) == 2
