"""
Growable per-area maps with exact territory counting, dirty-region
patches for cross-worker sync, and a sprite-tolerant locate.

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

# A locate candidate must overlap known map pixels on at least this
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

# Two passing candidates at clearly different positions whose mismatch is
# within this margin make the match ambiguous (repetitive terrain), and
# the locate reports no match rather than guess.
AMBIGUITY_MARGIN = 0.02

# The coarse search runs on maps downsampled by this factor.
COARSE_FACTOR = 4

# How many coarse candidates are refined at full resolution.
COARSE_CANDIDATES = 6

# Two intensities closer than this count as equal when verifying a match.
VERIFY_TOLERANCE = 16


@dataclass
class Patch:
    """
    A rectangle of one area's map: world position (x, y) of its top-left
    corner, its pixels, and which of them are known.
    """

    area_id: int
    x: int
    y: int
    pixels: np.ndarray
    known: np.ndarray


@dataclass(frozen=True)
class Match:
    """Where a frame was found: world position of its top-left corner."""

    area_id: int
    x: int
    y: int
    mismatch: float


def _masked_mse(pixels, known, template):
    """
    Mean squared error of template against every placement inside
    (pixels, known), counting only known pixels, plus the known-pixel
    count per placement. Uses correlation identities so the whole search
    runs as three cv2.matchTemplate calls.
    """
    weight = known.astype(np.float32)
    image = pixels.astype(np.float32) * weight
    tmpl = template.astype(np.float32)
    ones = np.ones_like(tmpl)
    overlap = cv2.matchTemplate(weight, ones, cv2.TM_CCORR)
    ssd = (
        cv2.matchTemplate(image * image, ones, cv2.TM_CCORR)
        - 2 * cv2.matchTemplate(image, tmpl, cv2.TM_CCORR)
        + cv2.matchTemplate(weight, tmpl * tmpl, cv2.TM_CCORR)
    )
    mse = np.where(overlap > 0, ssd / np.maximum(overlap, 1e-6), np.inf)
    return mse, overlap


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
    """One area's map: uint8 pixels plus a known mask, first write wins."""

    def __init__(self, area_id):
        self.area_id = area_id
        self.pixels = np.zeros((0, 0), dtype=np.uint8)
        self.known = np.zeros((0, 0), dtype=bool)
        # Canvas index of world (0, 0).
        self.origin_x = 0
        self.origin_y = 0
        # Dirty rectangle in world coordinates since the last pop_patch,
        # as [x0, y0, x1, y1) or None.
        self._dirty = None

    # -- geometry ---------------------------------------------------------

    @property
    def known_pixels(self):
        return int(self.known.sum())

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
        self.origin_x += left
        self.origin_y += top

    def _mark_dirty(self, x0, y0, x1, y1):
        if self._dirty is None:
            self._dirty = [x0, y0, x1, y1]
        else:
            d = self._dirty
            self._dirty = [min(d[0], x0), min(d[1], y0), max(d[2], x1), max(d[3], y1)]

    # -- writing ----------------------------------------------------------

    def paint(self, x, y, pixels, known=None, mark_dirty=True):
        """
        Writes pixels with their top-left at world (x, y), filling only
        pixels not yet known. Returns how many pixels became known.
        """
        h, w = pixels.shape
        self._ensure(x, y, x + w, y + h)
        cx, cy = x + self.origin_x, y + self.origin_y
        region = (slice(cy, cy + h), slice(cx, cx + w))
        fill = ~self.known[region]
        if known is not None:
            fill &= known
        new = int(fill.sum())
        if new:
            self.pixels[region][fill] = pixels[fill]
            self.known[region] |= fill
            if mark_dirty:
                self._mark_dirty(x, y, x + w, y + h)
        return new

    def paint_area(self, other, dx, dy, mark_dirty=True):
        """Paints every known pixel of other, translated by (dx, dy)."""
        if other.known_pixels == 0:
            return 0
        x0, y0, _, _ = other.world_bounds()
        return self.paint(x0 + dx, y0 + dy, other.pixels, other.known, mark_dirty)

    def apply_patch(self, patch, dx=0, dy=0, mark_dirty=False):
        return self.paint(patch.x + dx, patch.y + dy, patch.pixels, patch.known, mark_dirty)

    def pop_patch(self):
        """
        Returns a Patch covering everything painted since the last call, or
        None, and clears the dirty rectangle.
        """
        if self._dirty is None:
            return None
        x0, y0, x1, y1 = self._dirty
        self._dirty = None
        return self.crop_patch(x0, y0, x1, y1)

    def crop_patch(self, x0, y0, x1, y1):
        cx0, cy0 = x0 + self.origin_x, y0 + self.origin_y
        region = (slice(cy0, cy0 + (y1 - y0)), slice(cx0, cx0 + (x1 - x0)))
        return Patch(self.area_id, x0, y0, self.pixels[region].copy(), self.known[region].copy())

    def full_patch(self):
        if self.known_pixels == 0:
            return None
        return self.crop_patch(*self.world_bounds())

    def shifted(self, dx, dy, area_id=None):
        """A copy whose world coordinates are translated by (dx, dy)."""
        copy = AreaMap(self.area_id if area_id is None else area_id)
        copy.pixels = self.pixels.copy()
        copy.known = self.known.copy()
        copy.origin_x = self.origin_x - dx
        copy.origin_y = self.origin_y - dy
        return copy

    # -- reading ----------------------------------------------------------

    def locate(self, frame, near=None, radius=None):
        """
        Finds where frame best fits this map, tolerating moved sprites and
        animated tiles. The frame may hang off the known region by up to
        half its size.

        Args:
            frame: single-channel uint8 frame.
            near: optional world (x, y) to restrict the search around.
            radius: search radius in pixels around near.

        Returns:
            A list of passing Match candidates, best first (possibly empty).
        """
        if self.known_pixels == 0:
            return []
        fh, fw = frame.shape
        pad_y, pad_x = fh // 2, fw // 2
        pixels = np.pad(self.pixels, ((pad_y, pad_y), (pad_x, pad_x)))
        known = np.pad(self.known, ((pad_y, pad_y), (pad_x, pad_x)))
        # World position of padded-canvas index (0, 0).
        base_x = -self.origin_x - pad_x
        base_y = -self.origin_y - pad_y
        if near is not None:
            cx0 = max(0, near[0] - radius - base_x)
            cy0 = max(0, near[1] - radius - base_y)
            cx1 = min(pixels.shape[1], near[0] + radius + fw - base_x)
            cy1 = min(pixels.shape[0], near[1] + radius + fh - base_y)
            if cx1 - cx0 < fw or cy1 - cy0 < fh:
                return []
            pixels = pixels[cy0:cy1, cx0:cx1]
            known = known[cy0:cy1, cx0:cx1]
            base_x += cx0
            base_y += cy0
        if pixels.shape[0] < fh or pixels.shape[1] < fw:
            return []

        candidates = self._coarse_candidates(pixels, known, frame)
        matches = []
        for cx, cy in candidates:
            refined = self._refine(pixels, known, frame, cx, cy)
            if refined is not None:
                x, y, mismatch = refined
                matches.append(Match(self.area_id, x + base_x, y + base_y, mismatch))
        matches.sort(key=lambda m: m.mismatch)
        deduped = []
        for m in matches:
            if all(abs(m.x - d.x) > 2 or abs(m.y - d.y) > 2 for d in deduped):
                deduped.append(m)
        return deduped

    def _coarse_candidates(self, pixels, known, frame):
        fh, fw = frame.shape
        f = COARSE_FACTOR
        if pixels.shape[0] < fh * 2 and pixels.shape[1] < fw * 2:
            f = 1
        if f > 1:
            weight = cv2.resize(known.astype(np.float32), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
            weighted = cv2.resize(pixels.astype(np.float32) * known, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
            small_pixels = np.where(weight > 0, weighted / np.maximum(weight, 1e-6), 0)
            small_known = weight
            small_frame = cv2.resize(frame.astype(np.float32), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
        else:
            small_pixels, small_known, small_frame = pixels, known, frame
        if small_pixels.shape[0] < small_frame.shape[0] or small_pixels.shape[1] < small_frame.shape[1]:
            return []
        mse, overlap = _masked_mse(small_pixels, small_known, small_frame)
        min_overlap = MIN_LOCATE_OVERLAP * small_frame.size * 0.9
        mse = np.where(overlap >= min_overlap, mse, np.inf)
        order = np.argsort(mse, axis=None)[: COARSE_CANDIDATES * 4]
        picks = []
        for idx in order:
            y, x = np.unravel_index(idx, mse.shape)
            if not np.isfinite(mse[y, x]):
                break
            if all(abs(x - px) > 1 or abs(y - py) > 1 for px, py in picks):
                picks.append((x, y))
            if len(picks) == COARSE_CANDIDATES:
                break
        return [(x * f, y * f) for x, y in picks]

    def _refine(self, pixels, known, frame, cx, cy):
        """Exact full-resolution placement near a coarse candidate."""
        fh, fw = frame.shape
        r = COARSE_FACTOR
        x0, y0 = max(0, cx - r), max(0, cy - r)
        x1 = min(pixels.shape[1], cx + r + fw)
        y1 = min(pixels.shape[0], cy + r + fh)
        if x1 - x0 < fw or y1 - y0 < fh:
            return None
        mse, overlap = _masked_mse(pixels[y0:y1, x0:x1], known[y0:y1, x0:x1], frame)
        mse = np.where(overlap >= MIN_LOCATE_OVERLAP * frame.size, mse, np.inf)
        idx = int(np.argmin(mse))
        y, x = np.unravel_index(idx, mse.shape)
        if not np.isfinite(mse[y, x]):
            return None
        x += x0
        y += y0
        region_known = known[y:y + fh, x:x + fw]
        diff = np.abs(pixels[y:y + fh, x:x + fw].astype(np.int16) - frame.astype(np.int16)) > VERIFY_TOLERANCE
        diff &= region_known
        mismatch = float(diff[region_known].mean())
        if mismatch > MAX_LOCATE_MISMATCH or _largest_blob_fraction(diff) > MAX_MISMATCH_BLOB_FRACTION:
            return None
        return int(x), int(y), mismatch


def best_unambiguous(matches):
    """
    The best match if it is clearly better than any match at a different
    position, else None. matches must be sorted best first.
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
