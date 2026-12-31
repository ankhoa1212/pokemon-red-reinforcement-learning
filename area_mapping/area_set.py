"""
A set of area maps with a translation-invariant index that finds where a
view sits among them, at a cost that does not grow with the number of
areas.

Every area's map is cut into PATCH x PATCH squares on a world grid with a
STRIDE pixel step, and each fully known square is hashed into one table
shared by all areas. To find a view, the same hash is computed for the
square at every pixel offset of the view; each offset whose hash is in the
table votes for the placement (area, x, y) that would line it up with the
indexed square. Only the few placements with the most votes are verified
pixel by pixel (AreaMap.verify), with the same sprite-tolerant thresholds
as before.

Exact hashes need exact pixels, which emulator output provides. Moved
sprites, animated tiles and menus only remove votes, so a view still finds
its place as long as enough of it shows unchanged map. Squares with no
texture, and squares so common that they vote everywhere (grass, water),
are skipped.

The squares that voted for a placement must also cover enough of the view
(MIN_VOTE_COVERAGE). In a uniform field every terrain square is skipped as
too common, and the only votes left come from the few squares around the
player sprite, which point to wherever that sprite was first painted
rather than to where the view is. Such a view gets no match.

The map's own pixels never change once known (first write wins), so index
entries are only ever added. Painting just records which region is not yet
indexed; indexing runs when a search needs it.
"""

from collections import defaultdict
from collections.abc import Mapping

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Side of an indexed square, in pixels: 2 x 2 blocks of 8 x 8, so a square spans
# more than one repeating tile and its hash says where it is.
PATCH = 16

# Squares are indexed at world positions that are multiples of this: the
# block size, so neighbouring indexed squares share whole blocks.
STRIDE = PATCH // 2

# A hash whose (offsets in the view) x (indexed squares) exceeds this casts
# too many votes to say anything about where the view is, and is skipped.
MAX_VOTES_PER_HASH = 64

# Placements with fewer votes than this are not verified.
MIN_VOTES = 3

# At most this many placements (the ones with the most votes) are verified.
CANDIDATES = 8

# The squares that voted for a placement must together cover at least this
# fraction of the view's valid pixels, or the placement is not verified. The
# indexed squares touching one 16 x 16 sprite cover at most 40 x 40 pixels, 7%
# of a screen. Correct placements in real rooms, which are mostly flat floor
# and void, start near 9% with a median of 22%, so a much higher bound loses
# them: from 20% on, the real bedroom run splits its two rooms into seven.
MIN_VOTE_COVERAGE = 0.10

_BLOCK = STRIDE
_ROW_KEYS = np.array(
    [0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93,
     0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53, 0x2545F4914F6CDD1D, 0x9FB21C651E98DF25],
    dtype=np.uint64,
)
_QUAD_KEYS = np.array(
    [0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x8CB92BA72F3D8DD7, 0xA0761D6478BD642F],
    dtype=np.uint64,
)


def _mix(z):
    """splitmix64 finalizer, so combined hashes stay well spread."""
    z = z ^ (z >> np.uint64(30))
    z = z * np.uint64(0xBF58476D1CE4E5B9)
    z = z ^ (z >> np.uint64(27))
    z = z * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _row_words(pixels):
    """Each run of 8 consecutive pixels in a row packed into one uint64:
    shape (h, w - 7)."""
    runs = np.ascontiguousarray(sliding_window_view(pixels, _BLOCK, axis=1))
    return runs.view("<u8")[..., 0]


def _block_hashes(words):
    """Hash of the 8x8 block whose top row starts at each word position."""
    h = np.zeros((words.shape[0] - _BLOCK + 1, words.shape[1]), dtype=np.uint64)
    for r in range(_BLOCK):
        h += words[r:r + h.shape[0]] * _ROW_KEYS[r]
    return _mix(h)


def square_hashes(pixels):
    """
    Hash of the PATCH x PATCH square at every top-left position of a
    uint8 image: shape (h - PATCH + 1, w - PATCH + 1). The same square has
    the same hash wherever it appears.
    """
    return _quad(_block_hashes(_row_words(np.ascontiguousarray(pixels, dtype=np.uint8))), _BLOCK)


def _quad(blocks, step):
    """Combines the four blocks of each square: blocks is a grid of 8x8
    block hashes whose neighbours are step entries apart."""
    h0 = blocks.shape[0] - step
    w0 = blocks.shape[1] - step
    return _mix(
        blocks[:h0, :w0] * _QUAD_KEYS[0]
        + blocks[:h0, step:] * _QUAD_KEYS[1]
        + blocks[step:, :w0] * _QUAD_KEYS[2]
        + blocks[step:, step:] * _QUAD_KEYS[3]
    )


def grid_squares(pixels, known):
    """
    Hashes of the squares whose top-left corners lie on a STRIDE grid
    starting at (0, 0), as square_hashes(pixels)[::STRIDE, ::STRIDE]
    would give them but without hashing every offset, plus whether each
    square is usable (fully known and textured). pixels' sides must be
    multiples of STRIDE.
    """
    h, w = pixels.shape
    b = _BLOCK
    rows = np.ascontiguousarray(pixels, dtype=np.uint8).reshape(h, w // b, b).view("<u8")[..., 0]
    rows = rows.reshape(h // b, b, w // b)
    blocks = np.zeros((h // b, w // b), dtype=np.uint64)
    for r in range(b):
        blocks += rows[:, r, :] * _ROW_KEYS[r]
    hashes = _quad(_mix(blocks), 1)

    def per_block(array):
        return array.reshape(h // b, b, w // b, b)

    full = per_block(known).all(axis=(1, 3))
    low = per_block(pixels).min(axis=(1, 3))
    high = per_block(pixels).max(axis=(1, 3))
    usable = full[:-1, :-1] & full[:-1, 1:] & full[1:, :-1] & full[1:, 1:]
    square_low = np.minimum(np.minimum(low[:-1, :-1], low[:-1, 1:]), np.minimum(low[1:, :-1], low[1:, 1:]))
    square_high = np.maximum(np.maximum(high[:-1, :-1], high[:-1, 1:]), np.maximum(high[1:, :-1], high[1:, 1:]))
    return hashes, usable & (square_low != square_high)


def _all_true(mask):
    """Whether the PATCH x PATCH square at every position is all True."""
    counts = np.pad(mask.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    p = PATCH
    inside = counts[p:, p:] - counts[:-p, p:] - counts[p:, :-p] + counts[:-p, :-p]
    return inside == p * p


def _textured(pixels):
    """Whether the square at every position holds more than one value."""
    kernel = np.ones((PATCH, PATCH), dtype=np.uint8)
    low = cv2.erode(pixels, kernel, anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
    high = cv2.dilate(pixels, kernel, anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
    h, w = pixels.shape
    return (low != high)[: h - PATCH + 1, : w - PATCH + 1]


def _covered_pixels(offsets, shape):
    """How many pixels of a view the squares at offsets (x, y) cover together."""
    covered = np.zeros(shape, dtype=bool)
    for x, y in offsets:
        covered[y:y + PATCH, x:x + PATCH] = True
    return np.count_nonzero(covered)


class AreaSet(Mapping):
    """
    Areas by id (a read-only mapping, plus item assignment, del and pop),
    and find(), which locates a view among them.
    """

    def __init__(self):
        self._areas = {}
        # hash -> set of (area_id, world x, world y) of indexed squares.
        self._postings = {}
        # area_id -> {(world x, world y): hash} of its indexed squares.
        self._entries = {}

    # -- mapping ----------------------------------------------------------

    def __getitem__(self, area_id):
        return self._areas[area_id]

    def __iter__(self):
        return iter(self._areas)

    def __len__(self):
        return len(self._areas)

    def __setitem__(self, area_id, area):
        if area.area_id != area_id:
            raise ValueError(f"area {area.area_id} stored under id {area_id}")
        if area_id in self._areas:
            del self[area_id]
        self._areas[area_id] = area
        self._entries[area_id] = {}
        area.mark_unindexed()

    def __delitem__(self, area_id):
        del self._areas[area_id]
        for key, h in self._entries.pop(area_id).items():
            posting = self._postings[h]
            posting.discard((area_id, *key))
            if not posting:
                del self._postings[h]

    def pop(self, area_id, default=None):
        area = self._areas.get(area_id)
        if area is None:
            return default
        del self[area_id]
        return area

    # -- search -----------------------------------------------------------

    def find(self, view, valid=None, exclude=None, area_id=None, near=None, radius=None):
        """
        Where view fits among the areas, tolerating moved sprites and
        animated tiles.

        Args:
            view: single-channel uint8 image.
            valid: optional bool mask of the view's pixels to use (others
                are ignored).
            exclude: area id to skip.
            area_id: only search this area.
            near, radius: only placements within radius pixels (per axis)
                of world position near.

        Returns:
            Passing Match candidates, best first (possibly empty).
        """
        self._catch_up()
        votes = self._votes(view, valid)
        ranked = []
        for (aid, x, y), offsets in votes.items():
            if len(offsets) < MIN_VOTES or aid == exclude or (area_id is not None and aid != area_id):
                continue
            if near is not None and (abs(x - near[0]) > radius or abs(y - near[1]) > radius):
                continue
            ranked.append((-len(offsets), aid, x, y))
        ranked.sort()
        min_covered = MIN_VOTE_COVERAGE * (view.size if valid is None else np.count_nonzero(valid))
        matches = []
        for _, aid, x, y in ranked[:CANDIDATES]:
            if _covered_pixels(votes[(aid, x, y)], view.shape) < min_covered:
                continue
            match = self._areas[aid].verify(view, x, y, valid)
            if match is not None:
                matches.append(match)
        matches.sort(key=lambda m: m.mismatch)
        deduped = []
        for m in matches:
            if all(m.area_id != d.area_id or abs(m.x - d.x) > 2 or abs(m.y - d.y) > 2 for d in deduped):
                deduped.append(m)
        return deduped

    def _votes(self, view, valid):
        """Placement (area_id, x, y) -> the view offsets (qx, qy) of the
        squares that voted for it."""
        votes = defaultdict(list)
        if view.shape[0] < PATCH or view.shape[1] < PATCH:
            return votes
        hashes = square_hashes(view)
        usable = _textured(view)
        if valid is not None:
            usable &= _all_true(valid)
        ys, xs = np.nonzero(usable)
        flat = hashes[ys, xs]
        order = np.argsort(flat, kind="stable")
        unique, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
        postings = self._postings
        for h, start, count in zip(unique.tolist(), starts.tolist(), counts.tolist()):
            posting = postings.get(h)
            if not posting or count * len(posting) > MAX_VOTES_PER_HASH:
                continue
            picked = order[start:start + count]
            for offset in zip(xs[picked].tolist(), ys[picked].tolist()):
                qx, qy = offset
                for aid, wx, wy in posting:
                    votes[(aid, wx - qx, wy - qy)].append(offset)
        return votes

    # -- indexing ---------------------------------------------------------

    def _catch_up(self):
        for area_id, area in self._areas.items():
            region = area.take_unindexed()
            if region is not None:
                self._index(area_id, area, region)

    def _index(self, area_id, area, region):
        """Indexes every fully known square of area that overlaps the world
        rectangle region and is not indexed yet."""
        x0, y0, x1, y1 = region
        # Grid-aligned squares that overlap the region.
        gx0 = (x0 - PATCH + 1) // STRIDE * STRIDE
        gy0 = (y0 - PATCH + 1) // STRIDE * STRIDE
        gx1 = x1 // STRIDE * STRIDE + PATCH
        gy1 = y1 // STRIDE * STRIDE + PATCH
        hashes, usable = grid_squares(*area.read(gx0, gy0, gx1, gy1))
        entries = self._entries[area_id]
        postings = self._postings
        ys, xs = np.nonzero(usable)
        for iy, ix, h in zip(ys.tolist(), xs.tolist(), hashes[ys, xs].tolist()):
            key = (gx0 + ix * STRIDE, gy0 + iy * STRIDE)
            if key in entries:
                continue
            entries[key] = h
            postings.setdefault(h, set()).add((area_id, *key))
