import numpy as np
import pytest

from area_mapping.motion import FixedBandDetector, Motion, Region, classify_motion
from synthetic_world import battle_frame, load_bedroom_frames, make_world, window, with_sprite


@pytest.fixture(scope="module")
def world():
    return make_world(seed=1)


# --- Happy path ---------------------------------------------------------

@pytest.mark.parametrize("step", [8, 12, 16])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_camera_moves_of_any_step_size_are_exact_shifts(world, step, axis):
    prev = window(world, 100, 100)
    cx, cy = (100 + step, 100) if axis == "x" else (100, 100 + step)
    cur = window(world, cx, cy)

    motion = classify_motion(prev, cur)

    assert motion.kind == Motion.SHIFT
    # Camera moved +step, so content moved -step.
    assert (motion.dx, motion.dy) == ((-step, 0) if axis == "x" else (0, -step))


def test_shift_tolerates_a_fixed_player_sprite(world):
    prev = with_sprite(window(world, 100, 100), 72, 64)
    cur = with_sprite(window(world, 116, 100), 72, 64)

    motion = classify_motion(prev, cur)

    assert (motion.kind, motion.dx, motion.dy) == (Motion.SHIFT, -16, 0)


def test_identical_frames_are_still(world):
    frame = window(world, 50, 50)

    assert classify_motion(frame, frame.copy()).kind == Motion.STILL


# --- Edge cases ---------------------------------------------------------

def test_moving_npc_is_a_local_change(world):
    prev = with_sprite(window(world, 50, 50), 20, 20)
    cur = with_sprite(window(world, 50, 50), 36, 20)

    assert classify_motion(prev, cur).kind == Motion.LOCAL_CHANGE


@pytest.mark.parametrize("shade", [0, 255])
def test_uniform_fade_frames_are_breaks(world, shade):
    frame = window(world, 50, 50)
    fade = np.full_like(frame, shade)

    assert classify_motion(frame, fade).kind == Motion.BREAK
    assert classify_motion(fade, frame).kind == Motion.BREAK


def test_scene_cut_is_a_break(world):
    other = make_world(seed=99)

    assert classify_motion(window(world, 0, 0), window(other, 0, 0)).kind == Motion.BREAK


def _menu_frame(background, list_texture, offset):
    """Background with a bordered box whose inner list scrolls by offset."""
    frame = background.copy()
    frame[16:128, 72:152] = 255
    frame[16:18, 72:152] = 0
    frame[126:128, 72:152] = 0
    frame[16:128, 72:74] = 0
    frame[16:128, 150:152] = 0
    frame[20:124, 78:146] = list_texture[offset:offset + 104, :68]
    return frame


@pytest.mark.parametrize("background_kind", ["varied", "repetitive"])
def test_list_scrolling_inside_a_static_menu_is_never_a_shift(world, background_kind):
    """Covers AE6: a scrolling list moves too little of the screen to count
    as camera motion, even over a background whose tiles repeat."""
    if background_kind == "varied":
        background = window(world, 0, 0)
    else:
        background = np.tile(window(world, 0, 0)[:16, :16], (9, 10))
    list_texture = make_world(height=200, width=80, seed=7)
    prev = _menu_frame(background, list_texture, 0)
    cur = _menu_frame(background, list_texture, 16)

    assert classify_motion(prev, cur).kind != Motion.SHIFT


# --- Fixed bands ---------------------------------------------------------

def _with_hud(frame, hud):
    out = frame.copy()
    out[-hud.shape[0]:] = hud
    return out


def test_hud_band_present_from_the_first_frame_is_learned_and_excluded(world):
    """Covers AE7: a fixed status bar is learned without prior knowledge,
    after which camera shifts are measured exactly from the world."""
    rng = np.random.RandomState(3)
    hud = make_world(height=16, width=160, seed=11)
    detector = FixedBandDetector((144, 160))
    x, y = 200, 160
    prev = _with_hud(window(world, x, y), hud)
    shifts = []
    for _ in range(200):
        dx, dy = [(16, 0), (-16, 0), (0, 16), (0, -16)][rng.randint(4)]
        nx = int(np.clip(x + dx, 0, world.shape[1] - 160))
        ny = int(np.clip(y + dy, 0, world.shape[0] - 144))
        camera_move = (nx - x, ny - y)
        x, y = nx, ny
        cur = _with_hud(window(world, x, y), hud)
        motion = classify_motion(prev, cur, detector.region)
        detector.observe(prev, cur, motion)
        if detector.region != Region.full((144, 160)) and motion.kind == Motion.SHIFT:
            shifts.append(((-motion.dx, -motion.dy), camera_move))
        prev = cur

    assert detector.region == Region(0, 128, 0, 160)
    assert shifts, "shifts should be accepted once the band is excluded"
    assert all(measured == actual for measured, actual in shifts)


def test_real_pokemon_frames_learn_no_band():
    frames = load_bedroom_frames()
    detector = FixedBandDetector(frames[0].shape)
    for prev, cur in zip(frames, frames[1:]):
        detector.observe(prev, cur, classify_motion(prev, cur, detector.region))

    assert detector.observations >= 50
    assert detector.region == Region.full(frames[0].shape)


def test_real_pokemon_walking_steps_are_recovered_without_knowing_the_step_size():
    frames = load_bedroom_frames()
    shifts = {
        (m.dx, m.dy)
        for m in (classify_motion(a, b) for a, b in zip(frames, frames[1:]))
        if m.kind == Motion.SHIFT
    }

    assert shifts == {(16, 0), (-16, 0), (0, 16), (0, -16)}


# --- Animated regions and independent motion -------------------------------

def _with_water(world, phase):
    """world with a band of animated 'water': a repeating tile pattern that
    scrolls sideways by phase pixels, anchored to the world like real water."""
    tile = make_world(height=8, width=8, seed=9)
    out = world.copy()
    out[232:256] = np.tile(np.roll(tile, phase, axis=1), (3, world.shape[1] // 8))
    return out


def test_shift_is_found_beside_an_animated_region(world):
    """Animated tiles plus a sprite fixed on screen change many pixels that
    say nothing about camera motion; the camera step must still be found."""
    prev = with_sprite(window(_with_water(world, 0), 100, 100), 72, 56)
    cur = with_sprite(window(_with_water(world, 2), 100, 116), 72, 56)

    motion = classify_motion(prev, cur)

    assert (motion.kind, motion.dx, motion.dy) == (Motion.SHIFT, 0, -16)


def test_global_brightness_change_is_never_a_shift(world):
    """A mid-fade palette step changes most pixels under every hypothesis."""
    frame = window(world, 50, 50)
    darker = (frame.astype(np.int16) * 2 // 3).astype(np.uint8)

    assert classify_motion(frame, darker).kind != Motion.SHIFT


def test_sprites_sliding_in_from_both_sides_are_mixed_not_a_shift():
    """Covers AE3: a battle intro slides two sprites opposite ways over a
    flat background; that is not a camera move."""
    motion = classify_motion(battle_frame(slide=0), battle_frame(slide=48))

    assert motion.kind == Motion.MIXED
