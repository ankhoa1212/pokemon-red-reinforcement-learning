---
title: "feat: Identify New Areas with Translation-Registered Area Maps"
type: feat
date: 2026-12-18
origin: docs/brainstorms/2026-12-18-new-area-identification-requirements.md
---

# feat: Identify New Areas with Translation-Registered Area Maps

## Summary

Add an `area_mapping` package that turns each worker's frames into undistorted per-area maps by measuring whole-screen camera shifts. It recognizes revisited areas with sprite-tolerant template matching and reports newly revealed territory every step. The training callback merges every worker's maps into one global per-run atlas, pushes it back, logs it, and saves it. The `cv2.Stitcher` master map is removed.

---

## Problem Frame

The `cv2.Stitcher` master map is warped, drops rooms, takes minutes per sync, and can raise `cv2.error` into training (see origin). Pixel-only area identification needs a map built from exact camera translations instead. A prototype of that approach produced the correct area count indoors at about 0.5 ms per step. This plan turns it into production code that works across workers, outdoors, and without Pokemon-specific constants.

---

## Requirements

Carried from origin; R-IDs match `docs/brainstorms/2026-12-18-new-area-identification-requirements.md`.

- R1-R5 map building: confident translation over most of the non-HUD screen, integer placement without warping, fades rejected, HUD bands masked automatically, no game constants.
- R6-R9 area identification: local changes keep the segment, breaks end it, relocalize at the last position then globally, promote a new area only after real camera motion.
- R10-R15 global atlas and signal: merge plus push-back, fusion of overlapping pieces, per-step revealed pixels in info, TensorBoard scalars and image, per-run start and save.
- R16-R19 replacement and safety: remove stitching, never raise into training, small per-step cost, no effect on reward, termination, or observations.

Success criteria (origin): RAM-scored E2E run with zero false splits and zero false merges of dissimilar places, two-sided route entry fused, synthetic non-16-pixel and HUD sequences recovered exactly, no measurable throughput loss, recognizable atlas image.

---

## Key Technical Decisions

- **New `area_mapping/` package, pure numpy and OpenCV, no env or SB3 imports.** The mechanism is game-agnostic by requirement, so it must be testable on synthetic frames without PyBoy. The env and callback are thin adapters.
- **Motion is classified per frame pair into still, shift, local change, or break.** A shift is accepted when phase correlation's integer offset leaves at most 5% of overlapping non-HUD pixels mismatched, and that is less than half the zero-shift mismatch. Local change means the zero-shift mismatch is at most 25%. Anything else is a break. Near-uniform frames (low standard deviation) are breaks. Mismatch is measured over all overlapping pixels, not only changed ones, so a list scrolling inside a static menu fails because the static frame misaligns (R1, AE6).
- **HUD bands are learned as edge-touching full rows or columns that stay unchanged across shift frames.** A row or column becomes static after it is unchanged in at least 98% of at least 50 confident shifts. Shift measurement and painting then use the remaining inner rectangle (R4). Bootstrapping uses whole-screen measurement until the band is learned; synthetic tests cover a HUD present from frame one.
- **A new segment is promoted to an area only after its net camera displacement reaches 10% of the screen in either axis.** Walking accumulates displacement, while battle screen-shake oscillates around zero, so no game-specific battle detection is needed (R9, AE3). Frames of an unpromoted segment go to a scratch canvas and are discarded on break.
- **Maps are uint8 canvases with a separate known mask, grown by padding, first-write-wins.** Game palettes can use any value, so no sentinel value is reserved. First-write-wins satisfies R2 and makes territory counting exact (new pixels are mask flips).
- **Relocalization checks the current area near the last position first, then runs a coarse-to-fine masked search over all areas.** The coarse pass runs masked SSD on 4x-downsampled maps; the top candidates are verified at full resolution by mismatch fraction at most 15% (proto2's validated threshold) with at least 50% overlap. This bounds cost as the overworld map grows (R7, R18).
- **Workers send dirty-rectangle patches, not whole maps.** Each sync, a worker returns patches (area id, offset, pixels, mask) for regions painted since the last sync. The main process merges them into the global atlas and returns every worker's patches plus an id remap, so data volume scales with new territory, not atlas size (R10).
- **The global atlas assigns ids and owns fusion.** A worker-local area seen for the first time is located against global areas by its patch; a match maps it with an offset, otherwise it gets a new global id. After applying patches, each touched global area's new patch region is located against other global areas; a match fuses them and records an alias (old id to new id plus offset) (R11, AE4).
- **Workers adopt global ids on push-back and re-base their current area and position through the alias table.** The territory signal then counts only pixels new to both the worker's local maps and its latest global copy (R12).
- **Info carries `new_territory_px` per step and `territory_px_episode` cumulative.** The callback only aggregates final-step info at truncation (`calculate_values`), so the cumulative key gives a meaningful episode value without changing the aggregation.
- **The atlas sync reuses `sync_interval` and `_on_rollout_end`; the atlas image logs on its own interval.** Patch merging is cheap, matching the visit-count cadence. Rendering an image of every area is heavier, so it keeps the old stitching cadence, default 10.
- **Discovered-state screenshots in `calculate_fitness` stay.** They predate stitching and serve debugging; removing them is out of scope.

---

## High-Level Technical Design

Per-worker segment state machine. Directional; prose is authoritative.

```mermaid
stateDiagram-v2
  [*] --> Pending: reset or break
  Pending --> Tracking: relocalized into known area
  Pending --> Pending: still or local change (no paint)
  Pending --> Pending: shift, net displacement < 10% (scratch canvas)
  Pending --> Tracking: shift, net displacement >= 10% (new area)
  Pending --> Pending: break (discard scratch)
  Tracking --> Tracking: still or local change (no paint)
  Tracking --> Tracking: shift (paint, count new pixels)
  Tracking --> Pending: break
```

Cross-worker sync, every `sync_interval` rollouts:

```mermaid
sequenceDiagram
  participant W as Each worker (AreaMapper)
  participant C as TensorBoardCallback
  participant G as GlobalAtlas
  C->>W: env_method pop_atlas_patches
  W-->>C: patches since last sync (local or global ids)
  C->>G: merge(patches per worker)
  G->>G: map new local areas, apply patches, fuse overlaps
  G-->>C: global patches + id remap + counts
  C->>W: env_method apply_atlas_update (per worker copy)
  W->>W: adopt global ids, re-base current position, apply patches
  C->>C: log areas_total, areas_new, territory_px_total
```

---

## Implementation Units

### U1. Motion classification and HUD band detection

**Goal:** Classify each consecutive frame pair as still, shift (dx, dy), local change, or break, and learn static edge bands.

**Requirements:** R1, R3, R4, R5, R6

**Dependencies:** None

**Files:**
- Create: `area_mapping/__init__.py`, `area_mapping/motion.py`
- Test: `tests/test_area_motion.py`

**Approach:**
- Phase correlation on float32 frames restricted to the current non-HUD rectangle; round to integers; validate by direct mismatch over the overlap with a small intensity tolerance.
- Thresholds are module constants expressed as fractions of the screen, never pixel counts tied to a game.
- Band learner keeps per-row and per-column unchanged counts over accepted shifts and exposes the inner rectangle.

**Patterns to follow:** `image_checker.py` style (pure function, module constants with rationale comments).

**Test scenarios:**
- Happy path: windows cropped from a random-textured synthetic world at steps of 8, 12, and 16 pixels are classified as shifts with exact offsets.
- Happy path: identical frames classify as still.
- Edge case: a frame differing in a 16x16 block (simulated NPC) classifies as local change.
- Edge case: uniform black and uniform white frames classify as break.
- Edge case: a frame pair with a scrolling list inside a static bordered box classifies as local change or break, never shift. Covers AE6.
- Edge case: a full scene cut classifies as break.
- Integration: with a static 16-pixel band at the bottom present from frame one, after 50 shifts the band is learned, later shifts are exact, and the band rows are excluded. Covers AE7.
- Edge case: on real Pokemon frames (small fixture saved from the prototype), no band is learned.

**Verification:** Every synthetic and fixture scenario classifies as specified with no Pokemon constants in the module.

---

### U2. Area maps, painting, and relocalization search

**Goal:** Growable per-area canvases with exact territory counting and a bounded-cost locate.

**Requirements:** R2, R7, R8, R18

**Dependencies:** None

**Files:**
- Create: `area_mapping/atlas.py`
- Test: `tests/test_area_atlas.py`

**Approach:**
- `AreaMap` holds uint8 pixels, a bool known mask, an origin offset, and a dirty rectangle since the last patch pop.
- Painting pads as needed, fills only unknown pixels, and returns the count of newly known pixels.
- Locate: masked SSD via correlation identities (as in the prototype) on 4x-downsampled pixel and mask arrays, top candidates verified at full resolution by mismatch fraction and overlap.
- Patch extraction and application use the dirty rectangle in area coordinates.

**Patterns to follow:** Prototype `Atlas.locate` in the scratch experiment; keep it as a pure method over arrays.

**Test scenarios:**
- Happy path: painting two overlapping frames counts only the non-overlapping pixels as new.
- Happy path: painting at negative offsets grows the canvas and keeps prior content in place.
- Happy path: locating a crop of a painted map returns its exact position.
- Edge case: locate tolerates a 10% sprite overlay and still returns the exact position. Covers AE2.
- Edge case: locate returns no match for content from an unrelated synthetic world.
- Edge case: locate requires at least 50% overlap; a crop hanging mostly off the map returns no match.
- Error path: locate on an empty atlas returns no match without raising.
- Performance: locate against a 2000x2000 map completes well under one emulator step (assert a generous bound to avoid flakiness).

**Verification:** Scenarios pass; locate cost is measured and recorded in the test output.

---

### U3. Per-worker AreaMapper state machine

**Goal:** Drive segments, promotion, relocalization, painting, and the per-step territory count.

**Requirements:** R6, R7, R8, R9, R12, R15, R17

**Dependencies:** U1, U2

**Files:**
- Create: `area_mapping/mapper.py`
- Test: `tests/test_area_mapper.py`

**Approach:**
- `observe(frame)` returns newly revealed pixels for that step; `start_segment()` forces pending (called on env reset).
- Pending segments buffer into a scratch canvas until promoted or discarded; promotion runs one relocalization attempt using the segment's first frame before creating a new area.
- `pop_patches()` and `apply_update(update)` implement the worker half of the sync, including id adoption and current-position re-basing through aliases.
- All internal failures are caught at `observe` and `apply_update` boundaries, logged once, and return zero territory.

**Test scenarios:**
- Happy path: walking a synthetic world produces one area and a territory total equal to the union of visited windows.
- Covers AE1: interleaving menu-like overlay frames adds no pixels and no area.
- Covers AE2: leaving to a different synthetic world and returning with a moved sprite resumes the original area with no new area.
- Covers AE3: oscillating 2-4 pixel shifts on a battle-like frame never create an area.
- Covers AE5: still camera with a moving block and animated tiles causes no segment break and no relocalization call.
- Edge case: a break followed by fewer than 10% net displacement discards the scratch segment and its pixels.
- Edge case: territory from a new area's first screen counts once, at promotion.
- Error path: an exception inside locate is contained; `observe` returns 0 and the next frame proceeds.
- Integration: `pop_patches` after painting returns patches covering exactly the painted region; a second pop returns nothing.

**Verification:** Scenarios pass; mapper keeps its state across `start_segment` calls (maps persist across episodes).

---

### U4. Global atlas merge, fusion, and push-back

**Goal:** Combine worker patches into one global atlas with stable ids, fuse overlapping areas, and build per-worker updates.

**Requirements:** R10, R11, R13

**Dependencies:** U2

**Files:**
- Create: `area_mapping/global_atlas.py`
- Test: `tests/test_global_atlas.py`

**Approach:**
- `merge(worker_patches)` maps new local areas, applies patches, runs fusion for touched areas, and returns the update (global patches, alias table) plus counts (areas total, newly created, fused, total known pixels).
- Fusion re-bases the absorbed area's pixels into the survivor at the matched offset, first-write-wins.
- Pure data in and out so it behaves the same under `SubprocVecEnv` pickling and in-process `DummyVecEnv` (no shared mutable objects returned; mirror the copy discipline of `sync_visit_counts`).

**Patterns to follow:** `merge_visit_count_deltas` and `sync_visit_counts` in `tensorboard_callback.py` (pure merge, per-worker copies on push).

**Test scenarios:**
- Covers AE4: two workers' patches for the same synthetic town map to one global area.
- Happy path: disjoint areas from two workers become two global areas with distinct ids.
- Happy path: a route mapped as two pieces fuses into one area once a patch overlapping both arrives; the area total drops by one and the alias is reported.
- Edge case: an empty merge returns an empty update and unchanged counts.
- Edge case: re-applying a worker's own patch is a no-op for pixel counts.
- Edge case: dissimilar areas with similar textures (two different random worlds) never fuse.
- Integration: the update applied to a fresh `AreaMapper` reproduces the global atlas pixels and ids.

**Verification:** Scenarios pass; returned updates share no arrays with internal state.

---

### U5. Env integration

**Goal:** Every `PokemonRedEnv` worker runs an `AreaMapper` and exposes the territory signal and sync methods.

**Requirements:** R12, R15, R17, R19

**Dependencies:** U3

**Files:**
- Modify: `pokemon_red_env.py`
- Test: `tests/test_pokemon_red_env.py`

**Approach:**
- Construct the mapper in `__init__` (persists across resets); call `start_segment` in `reset`; call `observe` in `step` after the action, using the same single-channel screen as observations.
- Add `new_territory_px` and `territory_px_episode` to info; reset the episode counter in `reset`.
- Add `pop_atlas_patches` and `apply_atlas_update` methods reached through `env_method`, matching `pop_visit_count_delta` and `set_visit_counts`.
- Reward, termination, and observation code paths stay untouched.

**Patterns to follow:** `pop_visit_count_delta` / `set_visit_counts` docstrings and wrapper-resolution notes.

**Test scenarios:**
- Happy path: with a stubbed screen sequence, `step` info contains both territory keys with expected values.
- Edge case: `reset` zeroes `territory_px_episode` but keeps the mapper's areas.
- Integration: reward returned by `step` is identical with the mapper active and with `observe` stubbed to raise. Covers R17, R19.
- Integration: `pop_atlas_patches` and `apply_atlas_update` work through a `gym.make` wrapper via `env_method`.

**Verification:** Existing env tests still pass; new scenarios pass without a ROM (stubbed PyBoy as existing tests do).

---

### U6. Callback integration and stitching removal

**Goal:** Replace master-map stitching with atlas sync, logging, and per-run saving.

**Requirements:** R10, R13, R14, R15, R16, R17

**Dependencies:** U4, U5

**Files:**
- Modify: `tensorboard_callback.py`, `main.py`, `test.py`, `.gitignore`, `README.md`
- Create: `area_mapping/render.py`
- Delete: `stitching/stitch.py`, `tests/test_stitching.py`, `tests/test_map_stitching_sync.py`
- Test: `tests/test_tensorboard_metrics.py`, `tests/test_wire_entry_points.py`

**Approach:**
- On each visit-count sync, also pull patches, merge in `GlobalAtlas`, push per-worker update copies, and record `env_stats/areas_total`, `env_stats/areas_new`, `env_stats/territory_px_total`.
- Every `atlas_image_interval` rollouts (default 10) and at training end, render all areas into one labeled grid image, log it as `env_stats/atlas`, and save area PNGs plus the grid to `<env_data_directory>/atlas/`.
- Wrap the whole atlas sync in a guard that logs and skips on any exception (R17).
- Remove master-map constructor arguments, constants, helpers, and gitignore entries; update the README roadmap and usage text.

**Patterns to follow:** existing `_on_rollout_end` sync structure and `self.logger.record` with SB3 `Image`.

**Test scenarios:**
- Happy path: a fake vec env returning canned patches produces logged scalars and, on the image interval, one logged image and saved files.
- Edge case: a sync with no patches logs unchanged totals and pushes nothing.
- Error path: a worker raising inside `pop_atlas_patches` is logged and training continues.
- Integration: `_on_training_end` saves the final atlas to the run directory.
- Integration: entry points construct the callback without master-map arguments.

**Verification:** Full suite passes; repo-wide search finds no `cv2.Stitcher`, `stitch_images`, or `master_map` references outside docs.

---

### U7. RAM-scored E2E evaluation harness and real-ROM verification

**Goal:** Measure false splits and false merges on the real game with an oracle the mechanism never sees.

**Requirements:** Success criteria; R18

**Dependencies:** U5, U6

**Files:**
- Create: `tools/evaluate_area_mapping.py`
- Modify: `README.md` (usage note)

**Approach:**
- Runs `PokemonRedEnv` with the env's own action space, from bundled start states, with a harness-only walk out of Oak's lab to reach Pallet Town and Route 1.
- After each step reads the ROM's current map id and player coordinates, harness-side only, and records (mapper area id, map id).
- Reports: false splits (one map id spread over multiple final areas), merges (one area spanning multiple map ids, listed for review against identical-interior expectations), per-step mapper cost, and an atlas image.
- Runs on the pinned PyBoy version and the local ROM path passed by argument; nothing ROM-derived is committed.

**Test expectation:** none -- this unit is the E2E verification tool itself; its run results are the evidence.

**Verification:** A run of several thousand steps across indoor and outdoor maps reports zero false splits, no merges of dissimilar places, and mapper cost well below an emulator step. Results go in the PR description.

---

## System-Wide Impact

- **Training throughput:** one phase correlation per worker step plus occasional relocalization. Measured in U2 and U7 against the success criterion.
- **Cross-process traffic:** patch volume per sync scales with new territory; first syncs of a run carry the most.
- **Parallel PR:** `feat/save-agent-run-videos` edits `main.py`, `test.py`, and `pokemon_red_env.py`. Whichever lands second rebases; conflicts are expected around callback construction and env `__init__`.

---

## Risks & Dependencies

- **Outdoor repetitive terrain may cause false merges or splits.** Mitigation: U7's oracle quantifies both; thresholds are tuned against it, never against Pokemon constants.
- **Fusion correctness across workers is the most complex logic.** Mitigation: U4 is pure and fully unit-tested on synthetic worlds before wiring.
- **PyBoy 2.7+ cannot load the bundled start states.** E2E uses PyBoy 2.6.1, matching the pin the video PR adds.

---

## Scope Boundaries

**Deferred for later (from origin):**
- Reward shaping from territory or new areas.
- Restoring the atlas on checkpoint resume.

**Outside this feature (from origin):**
- 3D, flip-screen without scrolling, and parallax games.
- A single atlas shared across runs.

### Deferred to Follow-Up Work

- Removing discovered-state screenshots from `calculate_fitness` once no consumer remains.
- Upgrading the stale no-mistakes tool version noted during the video PR.

---

## Sources & Research

- `tensorboard_callback.py`: `sync_visit_counts`, `_sync_master_map`, `calculate_values` (final-step aggregation).
- `pokemon_red_env.py`: `calculate_fitness`, `pop_visit_count_delta`, `set_visit_counts`.
- Prototype results: proto v2 produced 2 areas for the 2-room run and 1 for the lab run at about 0.5 ms per step; naive v1 produced 8 maps for 2 rooms.
- Pokemon Red RAM addresses used by the harness only: current map id 0xD35E, player y 0xD361, player x 0xD362 (verified on bundled start states: bedroom 38, Oak's lab 40).
