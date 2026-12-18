"""
Frame-pair motion classification and fixed-band (HUD) detection.

Every consecutive pair of frames is classified as one of:

- STILL: nothing changed.
- SHIFT: one integer translation explains the change across the screen,
  i.e. the camera moved.
- LOCAL_CHANGE: most of the screen is unchanged and only a small part
  changed (a sprite stepped, a tile animated, a dialog advanced).
- BREAK: anything else (a door, a fade, a battle, a full-screen menu).

All thresholds are fractions of the screen or of pixel intensity, never
pixel counts tied to one game, so the classifier works unchanged for any
2D game whose camera scrolls by translation.
"""

from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

# Two pixels whose intensities differ by at most this much count as equal.
# Small enough that distinct palette shades never match, large enough to
# tolerate minor rendering noise in non-palette games.
PIXEL_TOLERANCE = 8

# Frames flatter than this (standard deviation of intensity) carry too
# little structure to register reliably, e.g. a fade to black or white.
MIN_TEXTURE_STD = 8.0

# A candidate shift is accepted only if, after applying it, at most this
# fraction of the overlapping pixels still disagree (moving sprites and the
# player's walk animation account for the residue).
MAX_SHIFT_MISMATCH = 0.05

# The shifted mismatch must also be clearly better than doing nothing:
# below this fraction of the unshifted mismatch.
SHIFT_ADVANTAGE = 0.5

# An unshifted mismatch at or below this fraction is a local change that
# keeps the current segment alive; above it the frame is a break.
MAX_LOCAL_CHANGE = 0.25

# The screen is split into this many cells per axis to check that a shift
# moves the screen as a whole rather than one window inside it.
CELL_GRID = 8

# A camera move leaves almost no textured cell explained only by "nothing
# moved" (the always-centered player sprite is the usual exception). A
# list scrolling inside a static menu leaves many. Shifts with more static
# textured cells than this fraction are rejected.
MAX_STATIC_CELL_FRACTION = 0.15

# Shifts at or beyond this fraction of the screen leave too little overlap
# to verify and are treated as breaks.
MAX_SHIFT_SCREEN_FRACTION = 0.5

# A frame pair whose unshifted mismatch exceeds this fraction counts as a
# "big change" observation for fixed-band learning.
BIG_CHANGE_FRACTION = 0.25

# A full row or column becomes part of a fixed band once it stayed
# unchanged in at least this fraction of big-change observations...
BAND_STATIC_RATE = 0.98

# ...over at least this many observations.
BAND_MIN_OBSERVATIONS = 50

# A fixed band never covers more than this fraction of either dimension.
MAX_BAND_FRACTION = 0.25


class Motion(Enum):
    STILL = "still"
    SHIFT = "shift"
    LOCAL_CHANGE = "local_change"
    BREAK = "break"


@dataclass(frozen=True)
class FrameMotion:
    """
    The classification of one frame pair.

    dx, dy follow cv2.phaseCorrelate's convention: content at (x, y) in
    the previous frame appears at (x + dx, y + dy) in the current frame,
    so the camera moved by (-dx, -dy). They are 0 unless kind is SHIFT.

    unshifted_mismatch is the fraction of pixels that differ between the
    two frames without any shift; FixedBandDetector uses it to pick
    big-change observations.
    """

    kind: Motion
    dx: int = 0
    dy: int = 0
    unshifted_mismatch: float = 0.0


@dataclass(frozen=True)
class Region:
    """A half-open rectangle [top, bottom) x [left, right) of the screen."""

    top: int
    bottom: int
    left: int
    right: int

    @staticmethod
    def full(shape):
        return Region(0, shape[0], 0, shape[1])

    def crop(self, frame):
        return frame[self.top:self.bottom, self.left:self.right]

    @property
    def height(self):
        return self.bottom - self.top

    @property
    def width(self):
        return self.right - self.left


def _mismatch_mask(a, b):
    return np.abs(a.astype(np.int16) - b.astype(np.int16)) > PIXEL_TOLERANCE


def _overlap_slices(shape, dx, dy):
    """
    Slices (prev_slice, cur_slice) selecting the pixels that overlap when
    content moves by (dx, dy) from prev to cur.
    """
    height, width = shape
    prev_rows = slice(max(0, -dy), height - max(0, dy))
    prev_cols = slice(max(0, -dx), width - max(0, dx))
    cur_rows = slice(max(0, dy), height - max(0, -dy))
    cur_cols = slice(max(0, dx), width - max(0, -dx))
    return (prev_rows, prev_cols), (cur_rows, cur_cols)


def _static_cell_fraction(cur, shifted_mismatch, unshifted_mismatch):
    """
    Fraction of textured cells that "nothing moved" explains but the shift
    does not. All three arrays cover the same overlap region.
    """
    height, width = cur.shape
    cell_h = max(1, height // CELL_GRID)
    cell_w = max(1, width // CELL_GRID)
    textured = 0
    static = 0
    for top in range(0, height - cell_h + 1, cell_h):
        for left in range(0, width - cell_w + 1, cell_w):
            cell = (slice(top, top + cell_h), slice(left, left + cell_w))
            if cur[cell].std() < MIN_TEXTURE_STD:
                continue
            textured += 1
            if shifted_mismatch[cell].mean() > 0.3 and unshifted_mismatch[cell].mean() < 0.05:
                static += 1
    if textured == 0:
        return 0.0
    return static / textured


def classify_motion(prev, cur, region=None):
    """
    Classifies how cur differs from prev within region.

    Args:
        prev, cur: single-channel uint8 frames of the same shape.
        region: the part of the screen to compare (excluding fixed bands).
            Defaults to the whole frame.

    Returns:
        A FrameMotion.
    """
    if region is None:
        region = Region.full(prev.shape)
    a = region.crop(prev)
    b = region.crop(cur)

    if a.std() < MIN_TEXTURE_STD or b.std() < MIN_TEXTURE_STD:
        return FrameMotion(Motion.BREAK, unshifted_mismatch=1.0)

    unshifted = _mismatch_mask(a, b)
    unshifted_fraction = float(unshifted.mean())
    if unshifted_fraction == 0.0:
        return FrameMotion(Motion.STILL)

    (dx, dy), _ = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
    dx, dy = int(round(dx)), int(round(dy))
    height, width = a.shape
    in_range = (
        abs(dx) < width * MAX_SHIFT_SCREEN_FRACTION
        and abs(dy) < height * MAX_SHIFT_SCREEN_FRACTION
    )
    if (dx, dy) != (0, 0) and in_range:
        prev_slice, cur_slice = _overlap_slices(a.shape, dx, dy)
        shifted = _mismatch_mask(a[prev_slice], b[cur_slice])
        shifted_fraction = float(shifted.mean())
        if (
            shifted_fraction <= MAX_SHIFT_MISMATCH
            and shifted_fraction < SHIFT_ADVANTAGE * unshifted_fraction
            and _static_cell_fraction(b[cur_slice], shifted, unshifted[cur_slice])
            <= MAX_STATIC_CELL_FRACTION
        ):
            return FrameMotion(Motion.SHIFT, dx, dy, unshifted_fraction)

    if unshifted_fraction <= MAX_LOCAL_CHANGE:
        return FrameMotion(Motion.LOCAL_CHANGE, unshifted_mismatch=unshifted_fraction)
    return FrameMotion(Motion.BREAK, unshifted_mismatch=unshifted_fraction)


class FixedBandDetector:
    """
    Learns full-width rows and full-height columns at the screen edges that
    stay fixed while the rest of the screen changes, such as a HUD or
    status bar, and reports the inner region that excludes them.

    Learning uses "big change" frame pairs (most of the screen changed)
    rather than accepted shifts: while a HUD is still unknown it makes every
    shift fail verification, so learning from shifts alone could never
    start. A band must be textured to count, so a uniformly black margin
    is never mistaken for a HUD.
    """

    def __init__(self, shape):
        self.shape = tuple(shape)
        self.observations = 0
        self._row_static = np.zeros(self.shape[0], dtype=np.int64)
        self._col_static = np.zeros(self.shape[1], dtype=np.int64)
        self._row_textured = np.zeros(self.shape[0], dtype=np.int64)
        self._col_textured = np.zeros(self.shape[1], dtype=np.int64)
        self.region = Region.full(self.shape)

    def observe(self, prev, cur, motion):
        """Records one frame pair if it is a big change."""
        if motion.unshifted_mismatch <= BIG_CHANGE_FRACTION or motion.unshifted_mismatch >= 1.0:
            return
        changed = _mismatch_mask(prev, cur)
        self.observations += 1
        self._row_static += ~changed.any(axis=1)
        self._col_static += ~changed.any(axis=0)
        self._row_textured += cur.std(axis=1) >= MIN_TEXTURE_STD
        self._col_textured += cur.std(axis=0) >= MIN_TEXTURE_STD
        if self.observations >= BAND_MIN_OBSERVATIONS:
            self.region = self._compute_region()

    def _band_lines(self, static_counts, textured_counts, length):
        fixed = (static_counts >= BAND_STATIC_RATE * self.observations) & (
            textured_counts >= 0.5 * self.observations
        )
        limit = int(length * MAX_BAND_FRACTION)
        leading = 0
        while leading < limit and fixed[leading]:
            leading += 1
        trailing = 0
        while trailing < limit and fixed[length - 1 - trailing]:
            trailing += 1
        return leading, trailing

    def _compute_region(self):
        top, bottom = self._band_lines(self._row_static, self._row_textured, self.shape[0])
        left, right = self._band_lines(self._col_static, self._col_textured, self.shape[1])
        return Region(top, self.shape[0] - bottom, left, self.shape[1] - right)
