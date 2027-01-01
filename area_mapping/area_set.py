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
texture are skipped. Votes are bounded per search by a budget spent on the
view's rarest squares first, so squares that are everywhere (grass, water)
are left out only when rarer ones already use the budget up, and a search
always uses the best evidence the view has.

The squares that voted for a placement must also cover enough of the view
(MIN_VOTE_COVERAGE). In a uniform field where every terrain square was left
out, the only votes come from the few squares around the sprites, which
point to wherever those were first painted rather than to where the view
is. For the same reason, a match found while squares were left out is
compared with other places where those squares fit too (see
AreaSet._decoys), so repeating ground is recognized as ambiguous.

The map's own pixels never change once known (first write wins), so index
entries are only ever added. Painting just records which region is not yet
indexed; indexing runs when a search needs it.
"""

from array import array
from collections import Counter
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

# At most this many votes are cast per search, rarest squares of the view
# first. Bounds the search's cost however large and repetitive the maps are.
MAX_VOTES = 60_000

# Placements with fewer votes than this are not verified.
MIN_VOTES = 3

# At most this many placements (the ones with the most votes) are verified,
# and at most this many of them in one area, so that neither look-alike areas
# nor one repetitive area can crowd out the right placement.
CANDIDATES = 48
CANDIDATES_PER_AREA = 6

# How many alternative placements are checked per area matched while common
# squares were left out of the vote.
DECOYS = 12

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


# A square's place is packed into one int64 as slot | x | y, so that moving a
# whole array of places by an offset is one subtraction. Coordinates are
# biased to stay positive in their 20 bits.
_COORD_BITS = 20
_BIAS = 1 << (_COORD_BITS - 1)
_COORD_MASK = (1 << _COORD_BITS) - 1


def _pack(slot, x, y):
    return (slot << (2 * _COORD_BITS)) + ((x + _BIAS) << _COORD_BITS) + (y + _BIAS)


def _unpack(place):
    place = int(place)
    return (
        place >> (2 * _COORD_BITS),
        ((place >> _COORD_BITS) & _COORD_MASK) - _BIAS,
        (place & _COORD_MASK) - _BIAS,
    )


def _covered_pixels(offsets):
    """
    How many pixels the squares at packed view offsets cover together. The
    squares must share one alignment to the STRIDE grid, as all votes for one
    placement do, so they are unions of whole blocks.
    """
    right, down = _BLOCK << _COORD_BITS, _BLOCK
    blocks = np.concatenate([offsets, offsets + right, offsets + down, offsets + right + down])
    return len(np.unique(blocks)) * _BLOCK * _BLOCK


class _ViewSquares:
    """The usable squares of a view, grouped by hash."""

    def __init__(self, view, valid):
        self.hashes = []
        if view.shape[0] < PATCH or view.shape[1] < PATCH:
            return
        usable = _textured(view)
        if valid is not None:
            usable &= _all_true(valid)
        ys, xs = np.nonzero(usable)
        flat = square_hashes(view)[ys, xs]
        order = np.argsort(flat, kind="stable")
        unique, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
        self.hashes = unique.tolist()
        self.counts = counts
        self._starts = starts
        # View offsets (x, y) packed like places, without slot or bias.
        self._offsets = (xs[order].astype(np.int64) << _COORD_BITS) + ys[order]

    def offsets(self, i):
        """Packed view offsets of the squares with the i-th hash."""
        return self._offsets[self._starts[i]:self._starts[i] + self.counts[i]]


class AreaSet(Mapping):
    """
    Areas by id (a read-only mapping, plus item assignment, del and pop),
    and find(), which locates a view among them.
    """

    def __init__(self):
        self._areas = {}
        # hash -> packed places (slot, world x, world y) of indexed squares.
        self._postings = {}
        # area_id -> {(world x, world y)} of its indexed squares.
        self._entries = {}
        # Every stored area gets its own slot number. Removing an area only
        # retires its slot; its places stay in the postings, ignored, until
        # they outnumber the live ones and the index is rebuilt.
        self._slots = {}
        self._slot_areas = {}
        self._next_slot = 0
        self._retired = 0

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
        self._entries[area_id] = set()
        self._slots[area_id] = self._next_slot
        self._slot_areas[self._next_slot] = area_id
        self._next_slot += 1
        area.mark_unindexed()

    def __delitem__(self, area_id):
        del self._areas[area_id]
        self._retired += len(self._entries.pop(area_id))
        del self._slot_areas[self._slots.pop(area_id)]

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
        squares = _ViewSquares(view, valid)
        if area_id is not None and near is not None:
            area = self._areas.get(area_id)
            if area is None or area_id == exclude:
                return []
            postings = self._window_postings(area_id, area, view.shape, near, radius)
        else:
            self._catch_up()
            postings = self._postings

        def allowed(aid, x, y):
            return (
                aid is not None
                and aid != exclude
                and (area_id is None or aid == area_id)
                and (near is None or (abs(x - near[0]) <= radius and abs(y - near[1]) <= radius))
            )

        found = [(i, postings[h]) for i, h in enumerate(squares.hashes) if h in postings]
        found.sort(key=lambda item: int(squares.counts[item[0]]) * len(item[1]))
        placements, offsets, skipped = self._cast_votes(squares, found)
        min_covered = MIN_VOTE_COVERAGE * (view.size if valid is None else np.count_nonzero(valid))
        matches = []
        for aid, x, y in self._candidates(placements, offsets, min_covered, allowed):
            match = self._areas[aid].verify(view, x, y, valid)
            if match is not None:
                matches.append(match)
        if matches and skipped:
            for aid, x, y in self._decoys(squares, skipped, {m.area_id for m in matches}, allowed):
                match = self._areas[aid].verify(view, x, y, valid)
                if match is not None:
                    matches.append(match)
        matches.sort(key=lambda m: m.mismatch)
        deduped = []
        for m in matches:
            if all(m.area_id != d.area_id or abs(m.x - d.x) > 2 or abs(m.y - d.y) > 2 for d in deduped):
                deduped.append(m)
        return deduped

    @staticmethod
    def _cast_votes(squares, found):
        """
        Every vote of the rarest squares that fit in MAX_VOTES.

        Args:
            squares: the view's _ViewSquares.
            found: (hash number in squares, its postings), rarest first.

        Returns:
            (placements, offsets, skipped): parallel arrays of each vote's
            packed placement and the packed view offset that cast it, sorted
            by placement, and the entries of found that did not fit.
        """
        placements, offsets = [], []
        total = 0
        used = 0
        for i, posting in found:
            total += int(squares.counts[i]) * len(posting)
            if total > MAX_VOTES:
                break
            used += 1
            places = np.array(posting, dtype=np.int64)
            own = squares.offsets(i)
            placements.append((places[:, None] - own[None, :]).ravel())
            offsets.append(np.tile(own, len(places)))
        if not used:
            return np.empty(0, np.int64), np.empty(0, np.int64), found
        placements = np.concatenate(placements)
        order = np.argsort(placements, kind="stable")
        return placements[order], np.concatenate(offsets)[order], found[used:]

    def _candidates(self, placements, offsets, min_covered, allowed):
        """The placements (area_id, x, y) worth verifying, most votes first."""
        if not len(placements):
            return
        starts = np.flatnonzero(np.r_[True, placements[1:] != placements[:-1]])
        counts = np.diff(np.r_[starts, len(placements)])
        # Too few squares to reach the coverage even without overlapping.
        enough = counts >= max(MIN_VOTES, min_covered / (PATCH * PATCH))
        starts, counts = starts[enough], counts[enough]
        per_area = Counter()
        yielded = 0
        for k in np.argsort(-counts, kind="stable").tolist():
            slot, x, y = _unpack(placements[starts[k]])
            aid = self._slot_areas.get(slot)
            if not allowed(aid, x, y) or per_area[aid] >= CANDIDATES_PER_AREA:
                continue
            if _covered_pixels(offsets[starts[k]:starts[k] + counts[k]]) < min_covered:
                continue
            yield aid, x, y
            per_area[aid] += 1
            yielded += 1
            if yielded >= CANDIDATES:
                return

    def _decoys(self, squares, skipped, area_ids, allowed):
        """
        Up to DECOYS placements (area_id, x, y) in each of area_ids that line
        up the view's most frequent left-out square with one of its places.

        On repeating ground the vote never proposes these, although they fit
        as well as the match that was found. Verifying a spread of them lets
        best_unambiguous see that the match is a guess.
        """
        i, posting = max(skipped, key=lambda item: int(squares.counts[item[0]]))
        own = squares.offsets(i)
        places = np.array(posting, dtype=np.int64) - own[len(own) // 2]
        slots = places >> (2 * _COORD_BITS)
        for area_id in sorted(area_ids):
            choices = [_unpack(p)[1:] for p in places[slots == self._slots[area_id]]]
            choices = [(x, y) for x, y in choices if allowed(area_id, x, y)]
            step = max(1, len(choices) // DECOYS)
            for x, y in choices[step // 2::step][:DECOYS]:
                yield area_id, x, y

    def _window_postings(self, area_id, area, view_shape, near, radius):
        """Postings of only the squares a view placed within radius of near
        could cover, hashed on the spot, so that a search around a known
        position does not depend on what else is indexed."""
        bx0, by0, bx1, by1 = area.world_bounds()
        x0 = max(bx0, near[0] - radius) // STRIDE * STRIDE
        y0 = max(by0, near[1] - radius) // STRIDE * STRIDE
        x1 = -(-min(bx1, near[0] + radius + view_shape[1]) // STRIDE) * STRIDE
        y1 = -(-min(by1, near[1] + radius + view_shape[0]) // STRIDE) * STRIDE
        postings = {}
        if x1 - x0 < PATCH or y1 - y0 < PATCH:
            return postings
        slot = self._slots[area_id]
        hashes, usable = grid_squares(*area.read(x0, y0, x1, y1))
        ys, xs = np.nonzero(usable)
        for iy, ix, h in zip(ys.tolist(), xs.tolist(), hashes[ys, xs].tolist()):
            postings.setdefault(h, array("q")).append(_pack(slot, x0 + ix * STRIDE, y0 + iy * STRIDE))
        return postings

    # -- indexing ---------------------------------------------------------

    def _catch_up(self):
        if self._retired > sum(map(len, self._entries.values())):
            self._postings = {}
            self._retired = 0
            for area_id, area in self._areas.items():
                self._entries[area_id] = set()
                area.mark_unindexed()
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
        slot = self._slots[area_id]
        ys, xs = np.nonzero(usable)
        for iy, ix, h in zip(ys.tolist(), xs.tolist(), hashes[ys, xs].tolist()):
            key = (gx0 + ix * STRIDE, gy0 + iy * STRIDE)
            if key in entries:
                continue
            entries.add(key)
            postings.setdefault(h, array("q")).append(_pack(slot, *key))
