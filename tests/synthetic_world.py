"""
Synthetic 2D tile worlds and camera walks for area-mapping tests.

Worlds are built from a small random tileset, like a tile-based game, so
they have repetition and texture without depending on any real ROM.
Frames are screen-sized windows of a world; moving the camera moves the
window.
"""

from pathlib import Path

import numpy as np

SCREEN_SHAPE = (144, 160)
PALETTE = np.array([0, 85, 153, 255], dtype=np.uint8)
TILE = 8

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def make_world(height=480, width=640, seed=0, tileset_size=48):
    """A world of TILE x TILE tiles drawn from a seeded random tileset."""
    rng = np.random.RandomState(seed)
    tiles = PALETTE[rng.randint(0, 4, size=(tileset_size, TILE, TILE))]
    layout = rng.randint(0, tileset_size, size=(height // TILE, width // TILE))
    return tiles[layout].transpose(0, 2, 1, 3).reshape(height, width)


def make_field(height, width, seed=50):
    """A uniform field (grass, water): one 16 x 16 pattern repeated throughout."""
    return np.tile(make_world(height=16, width=16, seed=seed), (height // 16, width // 16))


def window(world, x, y, shape=SCREEN_SHAPE):
    """The screen-sized view whose top-left corner is world (x, y)."""
    h, w = shape
    return world[y:y + h, x:x + w].copy()


def with_sprite(frame, x, y, size=16, shade=0):
    """Frame with a solid size x size sprite at screen (x, y)."""
    out = frame.copy()
    out[y:y + size, x:x + size] = shade
    out[y + 4:y + size - 4, x + 4:x + size - 4] = 255 - shade
    return out


def walk(world, start, moves, shape=SCREEN_SHAPE):
    """
    Frames from starting at world position start and moving the camera by
    each (dx, dy) in moves. Returns (frames, positions).
    """
    x, y = start
    frames = [window(world, x, y, shape)]
    positions = [(x, y)]
    for dx, dy in moves:
        x += dx
        y += dy
        frames.append(window(world, x, y, shape))
        positions.append((x, y))
    return frames, positions


def _battle_sprite(seed):
    """A 48x48 sprite: mostly white with dark detail, like a battle sprite."""
    sprite = make_world(height=48, width=48, seed=seed).copy()
    sprite[np.random.RandomState(seed).rand(48, 48) < 0.6] = 255
    return sprite


def battle_frame(slide=0, shake=0):
    """
    A battle-like screen: two sprites over a flat background that slide in
    from opposite sides as slide grows, above a bordered text box. shake
    translates the whole screen sideways, like a hit animation.
    """
    frame = np.full(SCREEN_SHAPE, 255, dtype=np.uint8)
    frame[10:58, 100 - slide:148 - slide] = _battle_sprite(3)
    frame[70:118, 10 + slide:58 + slide] = _battle_sprite(4)
    frame[124:144, :] = 0
    frame[126:142, 2:158] = 255
    return np.roll(frame, shake, axis=1)


def load_bedroom_frames():
    """
    1,500 consecutive real Pokemon Red frames (random walk through the
    player's bedroom, the room downstairs, and the bedroom PC menu),
    stored 2 bits per pixel. Two look-alike rooms make this the regression
    fixture for false merges.
    """
    data = np.load(FIXTURES / "bedroom_frames.npz")
    packed = data["packed"]
    palette = data["palette"]
    idx = np.empty(packed.shape[:-1] + (packed.shape[-1] * 4,), dtype=np.uint8)
    for k in range(4):
        idx[..., k::4] = (packed >> (6 - 2 * k)) & 3
    return palette[idx]
