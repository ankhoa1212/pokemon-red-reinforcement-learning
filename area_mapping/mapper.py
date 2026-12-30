"""
Per-worker area mapper: turns a frame stream into area maps and reports
how much new territory each frame revealed.

State machine (see the plan's High-Level Technical Design):

- Pending: the current segment is not tied to an area yet. Frames are
  painted into a scratch map. On the first camera shift the screen is
  relocalized against known areas; if that fails, the scratch segment is
  promoted to a new area once the camera has moved far enough.
- Tracking: the segment belongs to an area; every camera shift paints the
  new frame into it and counts newly known pixels.

A break (door, fade, battle, full-screen menu) or an episode reset returns
to Pending. A MIXED frame also ends the segment and blocks promotion until
the next break, because a scene where objects move independently (a battle
screen) is not a place. Still frames and local changes never paint and
never end a segment; at a still camera they only teach the current area
which of its pixels change (animated tiles, moving sprites).
"""

import logging

from area_mapping.atlas import AreaMap, best_unambiguous
from area_mapping.motion import FixedBandDetector, Motion, classify_motion

logger = logging.getLogger(__name__)

# A pending segment becomes a new area only after its net camera
# displacement reaches this fraction of the screen along either axis.
# Walking accumulates displacement; screen-shake effects oscillate around
# zero and never get there.
PROMOTION_DISPLACEMENT = 0.10

# After a break, the screen is first searched within this many screens of
# the last known position in the last area before a full search.
NEAR_SEARCH_SCREENS = 1


class AreaMapper:
    def __init__(self):
        self.areas = {}
        self._next_local_id = -1
        self._bands = None
        self._prev = None
        # Tracking state.
        self._area_id = None
        self._x = 0
        self._y = 0
        # Last tracked position, for the near search after a break.
        self._last_area_id = None
        self._last_x = 0
        self._last_y = 0
        # Pending state.
        self._scratch = None
        self._relocalize_tried = False
        self._displacement_x = 0
        self._displacement_y = 0
        # Set by a MIXED frame: the scene is not a scrolling place (e.g. a
        # battle screen), so nothing is promoted until the next BREAK.
        self._no_promotion = False
        self._failed = False
        # dirty_version of each area offered by the last pending_patches
        # call, marked synced once the update merged from it is applied.
        self._offered = {}

    # -- public API -------------------------------------------------------

    @property
    def current_area_id(self):
        return self._area_id

    def start_segment(self):
        """Ends the current segment, e.g. because the episode was reset."""
        self._prev = None
        self._no_promotion = False
        self._end_segment()

    def observe(self, frame):
        """
        Processes the next frame. Returns how many pixels it revealed that
        were not known to this worker before. Never raises: any internal
        failure is logged once, the segment is reset, and 0 is returned.
        """
        try:
            return self._observe(frame)
        except Exception:
            if not self._failed:
                logger.exception("Area mapping failed; continuing without this frame")
                self._failed = True
            self.start_segment()
            return 0

    def pending_patches(self):
        """
        Patches for everything painted into an area and not yet synced.

        The same territory is offered again by every call until an update
        merged from it is applied (see apply_update), so a merge that fails
        loses nothing: the next sync simply sends it again. Re-sending is
        harmless because applying a patch only fills pixels not yet known.
        """
        patches = []
        self._offered = {}
        for area_id, area in self.areas.items():
            patch = area.pending_patch()
            if patch is not None:
                patches.append(patch)
                self._offered[area_id] = area.dirty_version
        return patches

    def apply_update(self, update):
        """
        Adopts a global atlas update: renames local areas to global ids,
        follows fusion aliases, and fills in other workers' territory.

        The update must be the one merged from the last pending_patches
        call, and applying it marks the territory offered there as synced.
        An area painted again in between keeps its dirty region and is
        offered again in full. Never raises.
        """
        try:
            self._mark_offered_synced()
            self._apply_update(update)
        except Exception:
            logger.exception("Applying the global atlas update failed")

    def _mark_offered_synced(self):
        offered, self._offered = self._offered, {}
        for area_id, version in offered.items():
            area = self.areas.get(area_id)
            if area is not None:
                area.mark_synced(version)

    # -- frame processing -------------------------------------------------

    def _observe(self, frame):
        if self._bands is None:
            self._bands = FixedBandDetector(frame.shape)
        prev, self._prev = self._prev, frame
        if prev is None:
            return 0
        region = self._bands.region
        motion = classify_motion(prev, frame, region)
        self._bands.observe(prev, frame, motion)
        if motion.kind == Motion.LOCAL_CHANGE and self._area_id is not None:
            # Animated tiles and moving sprites at a still camera: remember
            # which map pixels change so matching can ignore them.
            self.areas[self._area_id].note_changes(
                self._x + region.left, self._y + region.top, region.crop(frame)
            )
        if motion.kind in (Motion.STILL, Motion.LOCAL_CHANGE):
            return 0
        if motion.kind == Motion.MIXED:
            self._end_segment()
            self._no_promotion = True
            return 0
        if motion.kind == Motion.BREAK:
            self._no_promotion = False
            self._end_segment()
            return 0
        if self._area_id is None:
            if self._no_promotion:
                return 0
            return self._pending_shift(prev, frame, motion, region)
        self._x -= motion.dx
        self._y -= motion.dy
        return self._paint(self.areas[self._area_id], frame, region)

    def _paint(self, area, frame, region):
        x, y, view = self._x + region.left, self._y + region.top, region.crop(frame)
        area.note_changes(x, y, view)
        return area.paint(x, y, view)

    def _end_segment(self):
        if self._area_id is not None:
            self._last_area_id, self._last_x, self._last_y = self._area_id, self._x, self._y
        self._area_id = None
        self._scratch = None
        self._relocalize_tried = False
        self._displacement_x = 0
        self._displacement_y = 0

    def _pending_shift(self, prev, frame, motion, region):
        if not self._relocalize_tried:
            self._relocalize_tried = True
            match = self._relocalize(region.crop(prev))
            if match is not None:
                self._area_id = match.area_id
                self._x = match.x - region.left
                self._y = match.y - region.top
                area = self.areas[self._area_id]
                revealed = self._paint(area, prev, region)
                self._x -= motion.dx
                self._y -= motion.dy
                return revealed + self._paint(area, frame, region)
            self._scratch = AreaMap(None)
            self._x, self._y = 0, 0
            self._paint(self._scratch, prev, region)

        self._x -= motion.dx
        self._y -= motion.dy
        self._displacement_x -= motion.dx
        self._displacement_y -= motion.dy
        self._paint(self._scratch, frame, region)
        if (
            abs(self._displacement_x) >= PROMOTION_DISPLACEMENT * region.width
            or abs(self._displacement_y) >= PROMOTION_DISPLACEMENT * region.height
        ):
            return self._promote(frame, region)
        return 0

    def _promote(self, frame, region):
        """Turns the scratch segment into an area, joining a known one if the
        current view now overlaps it."""
        scratch = self._scratch
        self._scratch = None
        match = self._relocalize(region.crop(frame))
        if match is not None:
            # World offset from scratch coordinates to the matched area's.
            dx = match.x - (self._x + region.left)
            dy = match.y - (self._y + region.top)
            self._area_id = match.area_id
            self._x += dx
            self._y += dy
            return self.areas[match.area_id].paint_area(scratch, dx, dy)
        area_id = self._next_local_id
        self._next_local_id -= 1
        area = AreaMap(area_id)
        revealed = area.paint_area(scratch, 0, 0)
        self.areas[area_id] = area
        self._area_id = area_id
        return revealed

    def _relocalize(self, view):
        if not self.areas:
            return None
        last = self.areas.get(self._last_area_id)
        if last is not None:
            radius = NEAR_SEARCH_SCREENS * max(view.shape)
            match = best_unambiguous(
                last.locate(view, near=(self._last_x, self._last_y), radius=radius)
            )
            if match is not None:
                return match
        matches = []
        for area in self.areas.values():
            matches.extend(area.locate(view))
        matches.sort(key=lambda m: m.mismatch)
        return best_unambiguous(matches)

    # -- global sync ------------------------------------------------------

    def _apply_update(self, update):
        for local_id, (global_id, dx, dy) in update.renames.items():
            self._move_area(local_id, global_id, dx, dy)
        for old_id, (new_id, dx, dy) in update.aliases.items():
            self._move_area(old_id, new_id, dx, dy)
        for patch in update.patches:
            area = self.areas.get(patch.area_id)
            if area is None:
                area = AreaMap(patch.area_id)
                self.areas[patch.area_id] = area
            area.apply_patch(patch)

    def _move_area(self, old_id, new_id, dx, dy):
        """Re-keys area old_id as new_id with world coords shifted by (dx, dy),
        merging into new_id if this worker already has it."""
        area = self.areas.pop(old_id, None)
        if area is not None:
            target = self.areas.get(new_id)
            if target is None:
                moved = area.shifted(dx, dy, area_id=new_id)
                # Unsynced painting stays dirty so it is still sent upstream.
                moved._dirty = None if area._dirty is None else [
                    area._dirty[0] + dx, area._dirty[1] + dy, area._dirty[2] + dx, area._dirty[3] + dy
                ]
                self.areas[new_id] = moved
            else:
                target.paint_area(area, dx, dy, mark_dirty=area._dirty is not None)
        if self._area_id == old_id:
            self._area_id = new_id
            self._x += dx
            self._y += dy
        if self._last_area_id == old_id:
            self._last_area_id = new_id
            self._last_x += dx
            self._last_y += dy
