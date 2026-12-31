"""
Global per-run atlas: merges every worker's area patches, assigns stable
global area ids, fuses areas that turn out to be one place, and builds
the update each worker applies to stay in step.

Mirrors the visit-count sync in tensorboard_callback.py: workers send
only what changed since the last sync, the main process merges, and the
merged view is pushed back. Inputs and outputs are plain data (no shared
mutable objects), so the merge behaves the same whether workers run in
subprocesses (SubprocVecEnv pickles everything) or in-process
(DummyVecEnv shares memory).
"""

from dataclasses import dataclass, field

from area_mapping.area_set import AreaSet
from area_mapping.atlas import AreaMap, Patch, best_unambiguous


@dataclass
class AtlasUpdate:
    """
    What one worker applies after a sync.

    renames: worker-local area id -> (global id, dx, dy); the worker's
        world coordinates for that area shift by (dx, dy).
    aliases: global id absorbed by a fusion -> (surviving id, dx, dy).
    patches: global-id patches to fill into the worker's maps.
    """

    renames: dict = field(default_factory=dict)
    aliases: dict = field(default_factory=dict)
    patches: list = field(default_factory=list)


@dataclass(frozen=True)
class MergeStats:
    areas_total: int
    areas_new: int
    areas_fused: int
    known_pixels: int


# At most this many screen-sized windows of a newly touched region are
# matched against other areas per sync, bounding merge cost.
MAX_PROBE_WINDOWS = 16

# A probe window needs at least this fraction of known pixels.
MIN_PROBE_KNOWN = 0.9

# A probe window must span at least this fraction of the screen along each
# axis, so small windows cannot match by coincidence.
MIN_PROBE_SIDE = 0.5


def _probe_windows(patch, size):
    """
    Windows tiled across a patch, most-known first, as (pixels, known,
    x_offset, y_offset) tuples. Used as search views to find where a
    region overlaps another area. Windows are screen-sized, or as large as
    the patch along an axis where it is smaller than the screen: workers
    paint only the screen minus any learned HUD bands.
    """
    ph, pw = patch.known.shape
    fh, fw = min(size[0], ph), min(size[1], pw)
    if fh < MIN_PROBE_SIDE * size[0] or fw < MIN_PROBE_SIDE * size[1]:
        return []
    ys = sorted(set(list(range(0, ph - fh + 1, fh)) + [ph - fh]))
    xs = sorted(set(list(range(0, pw - fw + 1, fw)) + [pw - fw]))
    windows = []
    for y in ys:
        for x in xs:
            known = patch.known[y:y + fh, x:x + fw]
            fraction = known.mean()
            if fraction >= MIN_PROBE_KNOWN:
                windows.append((fraction, patch.pixels[y:y + fh, x:x + fw], known, x, y))
    windows.sort(key=lambda w: -w[0])
    return [w[1:] for w in windows[:MAX_PROBE_WINDOWS]]


class GlobalAtlas:
    def __init__(self, frame_shape):
        self.frame_shape = tuple(frame_shape)
        self.areas = AreaSet()
        self._next_id = 0
        # Global ids absorbed by fusions -> (surviving id, dx, dy).
        self._aliases = {}

    @property
    def known_pixels(self):
        return sum(area.known_pixels for area in self.areas.values())

    def resolve(self, area_id):
        """Follows fusion aliases to a live global id and its offset."""
        dx = dy = 0
        while area_id in self._aliases:
            area_id, ddx, ddy = self._aliases[area_id]
            dx += ddx
            dy += ddy
        return area_id, dx, dy

    def merge(self, worker_patches):
        """
        Merges one sync's patches.

        Args:
            worker_patches: one list of Patch per worker, as returned by
                AreaMapper.pending_patches. Patches with negative area ids are
                worker-local areas not yet known globally.

        Returns:
            (updates, stats): one AtlasUpdate per worker, and MergeStats.
        """
        renames = [{} for _ in worker_patches]
        applied = []
        new_ids = set()
        touched = {}
        for worker, patches in enumerate(worker_patches):
            for patch in patches:
                if patch.area_id < 0:
                    if patch.area_id not in renames[worker]:
                        renames[worker][patch.area_id] = self._map_local(patch, new_ids)
                    global_id, dx, dy = renames[worker][patch.area_id]
                else:
                    global_id, dx, dy = self.resolve(patch.area_id)
                area = self.areas.get(global_id)
                if area is None:
                    area = AreaMap(global_id)
                    self.areas[global_id] = area
                revealed = area.apply_patch(patch, dx, dy)
                moved = Patch(
                    global_id,
                    patch.x + dx,
                    patch.y + dy,
                    patch.pixels.copy(),
                    patch.known.copy(),
                    None if patch.volatile is None else patch.volatile.copy(),
                )
                applied.append(moved)
                if revealed:
                    # Only new territory can overlap another area: a region
                    # already known was checked when it first arrived.
                    self._touch(touched, moved)

        aliases_this_sync, fusion_patches = self._fuse(touched)
        stats = MergeStats(
            areas_total=len(self.areas),
            areas_new=len(new_ids - set(aliases_this_sync)),
            areas_fused=len(aliases_this_sync),
            known_pixels=self.known_pixels,
        )
        patches = [self._resolved_patch(p) for p in applied] + fusion_patches
        updates = [
            AtlasUpdate(
                renames={k: self._chain(v) for k, v in worker_renames.items()},
                aliases=dict(aliases_this_sync),
                patches=patches,
            )
            for worker_renames in renames
        ]
        return updates, stats

    # -- internals --------------------------------------------------------

    def _map_local(self, patch, new_ids):
        """Global id and offset for a worker-local area seen for the first time."""
        for pixels, known, wx, wy in _probe_windows(patch, self.frame_shape):
            match = self._locate(pixels, known, exclude=None)
            if match is not None:
                return match.area_id, match.x - (patch.x + wx), match.y - (patch.y + wy)
        global_id = self._next_id
        self._next_id += 1
        new_ids.add(global_id)
        return global_id, 0, 0

    def _locate(self, pixels, known, exclude):
        return best_unambiguous(self.areas.find(pixels, valid=known, exclude=exclude))

    def _touch(self, touched, patch):
        x0, y0 = patch.x, patch.y
        x1, y1 = x0 + patch.pixels.shape[1], y0 + patch.pixels.shape[0]
        if patch.area_id in touched:
            t = touched[patch.area_id]
            touched[patch.area_id] = (min(t[0], x0), min(t[1], y0), max(t[2], x1), max(t[3], y1))
        else:
            touched[patch.area_id] = (x0, y0, x1, y1)

    def _fuse(self, touched):
        """
        Checks each touched area's new region against the other areas and
        fuses matches into one area. Returns (aliases, fusion patches).
        """
        aliases = {}
        fusion_patches = []
        for area_id, (x0, y0, x1, y1) in sorted(touched.items()):
            live_id, dx, dy = self.resolve(area_id)
            area = self.areas.get(live_id)
            if area is None or live_id != area_id:
                continue
            match = None
            for pixels, known, wx, wy in _probe_windows(area.crop_patch(x0, y0, x1, y1), self.frame_shape):
                match = self._locate(pixels, known, exclude=area_id)
                if match is not None:
                    break
            if match is None:
                continue
            survivor = self.areas[match.area_id]
            dx = match.x - (x0 + wx)
            dy = match.y - (y0 + wy)
            survivor.paint_area(area, dx, dy, mark_dirty=False)
            del self.areas[area_id]
            self._aliases[area_id] = (match.area_id, dx, dy)
            aliases[area_id] = (match.area_id, dx, dy)
            full = survivor.full_patch()
            if full is not None:
                fusion_patches.append(full)
        return {k: self._chain(v) for k, v in aliases.items()}, fusion_patches

    def _chain(self, target):
        """Resolves a (global id, dx, dy) target through later fusions."""
        global_id, dx, dy = target
        live_id, ddx, ddy = self.resolve(global_id)
        return live_id, dx + ddx, dy + ddy

    def _resolved_patch(self, patch):
        live_id, dx, dy = self.resolve(patch.area_id)
        if (live_id, dx, dy) == (patch.area_id, 0, 0):
            return patch
        return Patch(live_id, patch.x + dx, patch.y + dy, patch.pixels, patch.known, patch.volatile)
