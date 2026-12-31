"""
Growable per-area maps with exact territory counting, dirty-region
patches for cross-worker sync, and a sprite-tolerant check of whether a
frame fits at a given position (finding candidate positions is
area_set.AreaSet's job).

Coordinates are "world" coordinates local to one area: an integer grid
whose origin is wherever the area's first frame was placed. A canvas
grows in any direction as the camera explores, and world coordinates stay
stable across that growth (only the canvas's internal offset changes).
"""

from dataclasses import dataclass

import cv2
import numpy as np

# Canvases grow by at least this many pixels per side at a time, so a long
# walk in one direction does not reallocate on every step.
GROWTH_CHUNK = 256

# A frame placed on a map must overlap known map pixels on at least this
# fraction of the frame...
MIN_LOCATE_OVERLAP = 0.5

# ...and at most this fraction of those overlapping pixels may disagree.
# Moved sprites and animated tiles account for the residue; validated on
# real frames by the prototype (correct area counts, no duplicates).
MAX_LOCATE_MISMATCH = 0.15

# Moved sprites and animated tiles leave small, compact mismatch blobs; a
# different place that merely shares background tiles leaves large ones
# (different furniture, walls, terrain). The largest connected mismatch
# blob may cover at most this fraction of the frame. On real frames true
# re-entries peaked near 1% and look-alike rooms started above 6%.
MAX_MISMATCH_BLOB_FRACTION = 0.03

# A placement also needs at least this fraction of the frame on
# stable (known, non-volatile) map pixels, so a view that is mostly
# animated water or wandering sprites is never matched on too little.
MIN_MATCHABLE_FRACTION = 0.25

# Two passing candidates in one area at clearly different positions whose
# mismatch is within this margin make the match ambiguous (repetitive
# terrain), and the search reports no match rather than guess.
AMBIGUITY_MARGIN = 0.02

# Two intensities closer than this count as equal when verifying a match.
VERIFY_TOLERANCE = 16


@dataclass
class Patch:
    """
    A rectangle of one area's map: world position (x, y) of its top-left
    corner, its pixels, which of them are known, and which known pixels
    were seen to change (see AreaMap.note_changes). volatile may be None
    when nothing in the rectangle is volatile.
    """

    area_id: int
    x: int
    y: int
    pixels: np.ndarray
    known: np.ndarray
    volatile: np.ndarray = None


@dataclass(frozen=True)
class Match:
    """Where a frame was found: world position of its top-left corner."""

    area_id: int
    x: int
    y: int
    mismatch: float


def _largest_blob_fraction(mismatch):
    """Area of the largest connected mismatch region (after merging pixels
    one apart) as a fraction of the frame."""
    if not mismatch.any():
        return 0.0
    merged = cv2.dilate(mismatch.astype(np.uint8), np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(merged)
    if count <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max()) / mismatch.size


class AreaMap:
    """
    One area's map: uint8 pixels plus a known mask, first write wins.

    A volatile mask marks known pixels that were later seen with different
    content at the same world position: animated tiles (water, flowers),
    wandering sprites, and the player sprite left behind by first-write-wins.
    Volatile pixels still count as territory but are ignored when matching.
    """

    def __init__(self, area_id):
        self.area_id = area_id
        self.pixels = np.zeros((0, 0), dtype=np.uint8)
        self.known = np.zeros((0, 0), dtype=bool)
        self.volatile = np.zeros((0, 0), dtype=bool)
        self._known_count = 0
        # Canvas index of world (0, 0).
        self.origin_x = 0
        self.origin_y = 0
        # World rectangle [x0, y0, x1, y1) holding pixels that became known
        # since an AreaSet last indexed this map, or None.
        self._unindexed = None
        # Dirty rectangle in world coordinates since the last mark_synced,
        # as [x0, y0, x1, y1) or None.
        self._dirty = None
        # Counts every change to the dirty region, including paints that
        # fall inside it, so a sync can tell whether anything was painted
        # after it took its patch (see mark_synced).
        self.dirty_version = 0

    # -- geometry ---------------------------------------------------------

    @property
    def known_pixels(self):
        return self._known_count

    def world_bounds(self):
        """[x0, y0, x1, y1) of the canvas in world coordinates."""
        h, w = self.pixels.shape
        return (-self.origin_x, -self.origin_y, w - self.origin_x, h - self.origin_y)

    def _ensure(self, x0, y0, x1, y1):
        """Grows the canvas so the world rectangle [x0, x1) x [y0, y1) fits."""
        h, w = self.pixels.shape
        if h == 0:
            self.pixels = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            self.known = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            self.volatile = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            self.origin_x, self.origin_y = -x0, -y0
            return
        cx0, cy0 = x0 + self.origin_x, y0 + self.origin_y
        cx1, cy1 = x1 + self.origin_x, y1 + self.origin_y
        left = max(0, -cx0)
        top = max(0, -cy0)
        right = max(0, cx1 - w)
        bottom = max(0, cy1 - h)
        if not (left or top or right or bottom):
            return
        left = max(left, GROWTH_CHUNK) if left else 0
        top = max(top, GROWTH_CHUNK) if top else 0
        right = max(right, GROWTH_CHUNK) if right else 0
        bottom = max(bottom, GROWTH_CHUNK) if bottom else 0
        pad = ((top, bottom), (left, right))
        self.pixels = np.pad(self.pixels, pad)
        self.known = np.pad(self.known, pad)
        self.volatile = np.pad(self.volatile, pad)
        self.origin_x += left
        self.origin_y += top

    def _grow_unindexed(self, x0, y0, x1, y1):
        if self._unindexed is None:
            self._unindexed = [x0, y0, x1, y1]
        else:
            u = self._unindexed
            self._unindexed = [min(u[0], x0), min(u[1], y0), max(u[2], x1), max(u[3], y1)]

    def mark_unindexed(self):
        """Marks the whole map as not yet indexed (see area_set.AreaSet)."""
        self._unindexed = list(self.world_bounds()) if self._known_count else None

    def take_unindexed(self):
        """Returns the world rectangle painted since the last call (or since
        mark_unindexed), or None, and clears it."""
        region, self._unindexed = self._unindexed, None
        return region

    def _mark_dirty(self, x0, y0, x1, y1):
        self.dirty_version += 1
        if self._dirty is None:
            self._dirty = [x0, y0, x1, y1]
        else:
            d = self._dirty
            self._dirty = [min(d[0], x0), min(d[1], y0), max(d[2], x1), max(d[3], y1)]

    # -- writing ----------------------------------------------------------

    def _region(self, x, y, h, w):
        cx, cy = x + self.origin_x, y + self.origin_y
        return (slice(cy, cy + h), slice(cx, cx + w))

    def paint(self, x, y, pixels, known=None, mark_dirty=True, volatile=None):
        """
        Writes pixels with their top-left at world (x, y), filling only
        pixels not yet known, and adopts any volatile marks given. Returns
        how many pixels became known.
        """
        h, w = pixels.shape
        self._ensure(x, y, x + w, y + h)
        region = self._region(x, y, h, w)
        fill = ~self.known[region]
        if known is not None:
            fill &= known
        new = int(fill.sum())
        if new:
            self.pixels[region][fill] = pixels[fill]
            self.known[region] |= fill
            self._known_count += new
            self._grow_unindexed(x, y, x + w, y + h)
        newly_volatile = False
        if volatile is not None:
            marks = volatile & self.known[region] & ~self.volatile[region]
            if marks.any():
                self.volatile[region] |= marks
                newly_volatile = True
        if mark_dirty and (new or newly_volatile):
            self._mark_dirty(x, y, x + w, y + h)
        return new

    def note_changes(self, x, y, pixels, mark_dirty=True):
        """
        Compares pixels placed at world (x, y) with the known map and marks
        known pixels that differ as volatile. Skipped when the frame
        disagrees with the map too much to trust its placement.
        """
        h, w = pixels.shape
        self._ensure(x, y, x + w, y + h)
        region = self._region(x, y, h, w)
        known = self.known[region]
        count = int(known.sum())
        if count == 0:
            return
        differs = known & (
            np.abs(self.pixels[region].astype(np.int16) - pixels.astype(np.int16)) > VERIFY_TOLERANCE
        )
        if differs.sum() > MAX_LOCATE_MISMATCH * count:
            return
        marks = differs & ~self.volatile[region]
        if marks.any():
            self.volatile[region] |= marks
            if mark_dirty:
                self._mark_dirty(x, y, x + w, y + h)

    def paint_area(self, other, dx, dy, mark_dirty=True):
        """Paints every known pixel of other, translated by (dx, dy)."""
        if other.known_pixels == 0:
            return 0
        x0, y0, _, _ = other.world_bounds()
        return self.paint(x0 + dx, y0 + dy, other.pixels, other.known, mark_dirty, other.volatile)

    def apply_patch(self, patch, dx=0, dy=0, mark_dirty=False):
        return self.paint(
            patch.x + dx, patch.y + dy, patch.pixels, patch.known, mark_dirty, patch.volatile
        )

    def pending_patch(self):
        """
        Returns a Patch covering everything painted since the last
        mark_synced, or None. Leaves the dirty rectangle in place, so the
        same territory is offered again until it is marked synced.
        """
        if self._dirty is None:
            return None
        return self.crop_patch(*self._dirty)

    def mark_synced(self, version=None):
        """
        Clears the dirty rectangle: everything painted so far is synced.
        With a version (dirty_version when the synced patch was taken), it
        is cleared only if nothing was painted since, so later painting is
        never marked synced along with it.
        """
        if version is None or version == self.dirty_version:
            self._dirty = None

    def pop_patch(self):
        """
        Returns a Patch covering everything painted since the last call, or
        None, and clears the dirty rectangle.
        """
        patch = self.pending_patch()
        self.mark_synced()
        return patch

    def crop_patch(self, x0, y0, x1, y1):
        self._ensure(x0, y0, x1, y1)
        region = self._region(x0, y0, y1 - y0, x1 - x0)
        volatile = self.volatile[region]
        return Patch(
            self.area_id,
            x0,
            y0,
            self.pixels[region].copy(),
            self.known[region].copy(),
            volatile.copy() if volatile.any() else None,
        )

    def full_patch(self):
        if self.known_pixels == 0:
            return None
        return self.crop_patch(*self.world_bounds())

    def shifted(self, dx, dy, area_id=None):
        """
        A copy whose world coordinates are translated by (dx, dy). Unsynced
        painting stays dirty (moved along), so it is still sent upstream.
        """
        copy = AreaMap(self.area_id if area_id is None else area_id)
        copy.pixels = self.pixels.copy()
        copy.known = self.known.copy()
        copy.volatile = self.volatile.copy()
        copy._known_count = self._known_count
        copy.origin_x = self.origin_x - dx
        copy.origin_y = self.origin_y - dy
        if self._dirty is not None:
            d = self._dirty
            copy._dirty = [d[0] + dx, d[1] + dy, d[2] + dx, d[3] + dy]
            copy.dirty_version = self.dirty_version
        return copy

    @property
    def has_unsynced(self):
        """Whether anything was painted since the last mark_synced."""
        return self._dirty is not None

    # -- reading ----------------------------------------------------------

    def read(self, x0, y0, x1, y1):
        """
        (pixels, known) of the world rectangle [x0, x1) x [y0, y1), without
        growing the canvas: anything outside it reads as unknown.
        """
        return self._read(x0, y0, x1, y1)[:2]

    def _read(self, x0, y0, x1, y1):
        h, w = y1 - y0, x1 - x0
        pixels = np.zeros((h, w), dtype=np.uint8)
        known = np.zeros((h, w), dtype=bool)
        volatile = np.zeros((h, w), dtype=bool)
        ch, cw = self.pixels.shape
        cx0, cy0 = x0 + self.origin_x, y0 + self.origin_y
        sx0, sy0 = max(0, cx0), max(0, cy0)
        sx1, sy1 = min(cw, cx0 + w), min(ch, cy0 + h)
        if sx1 > sx0 and sy1 > sy0:
            dst = (slice(sy0 - cy0, sy1 - cy0), slice(sx0 - cx0, sx1 - cx0))
            src = (slice(sy0, sy1), slice(sx0, sx1))
            pixels[dst] = self.pixels[src]
            known[dst] = self.known[src]
            volatile[dst] = self.volatile[src]
        return pixels, known, volatile

    def verify(self, frame, x, y, valid=None):
        """
        Whether frame fits this map with its top-left at world (x, y),
        tolerating moved sprites and animated tiles: the frame must overlap
        known pixels on at least MIN_LOCATE_OVERLAP of its area and stable
        ones on at least MIN_MATCHABLE_FRACTION, and the pixels that
        disagree must be few (MAX_LOCATE_MISMATCH) and small blobs
        (MAX_MISMATCH_BLOB_FRACTION). The frame may hang off the known
        region by up to half its size.

        Args:
            frame: single-channel uint8 frame.
            x, y: world position of the frame's top-left corner.
            valid: optional bool mask of the frame pixels to compare.

        Returns:
            A Match, or None.
        """
        fh, fw = frame.shape
        pixels, known, volatile = self._read(x, y, x + fw, y + fh)
        if valid is not None:
            known = known & valid
        matchable = known & ~volatile
        if known.sum() < MIN_LOCATE_OVERLAP * frame.size or matchable.sum() < MIN_MATCHABLE_FRACTION * frame.size:
            return None
        diff = matchable & (np.abs(pixels.astype(np.int16) - frame.astype(np.int16)) > VERIFY_TOLERANCE)
        mismatch = float(diff.sum()) / float(matchable.sum())
        if mismatch > MAX_LOCATE_MISMATCH or _largest_blob_fraction(diff) > MAX_MISMATCH_BLOB_FRACTION:
            return None
        return Match(self.area_id, int(x), int(y), mismatch)


def best_unambiguous(matches):
    """
    The best match if no other match in the same area, at a clearly
    different position, comes within AMBIGUITY_MARGIN of it (repetitive
    terrain), else None. Matches in other areas never make it ambiguous:
    look-alike places in different areas (two identical Pokemon Centers)
    are one place to a pixel-only mapper, and the atlas fuses areas that
    match. matches must be sorted best first.
    """
    if not matches:
        return None
    best = matches[0]
    for other in matches[1:]:
        same_place = (
            other.area_id == best.area_id
            and abs(other.x - best.x) <= 2
            and abs(other.y - best.y) <= 2
        )
        if not same_place and other.area_id == best.area_id and other.mismatch - best.mismatch < AMBIGUITY_MARGIN:
            return None
    return best
