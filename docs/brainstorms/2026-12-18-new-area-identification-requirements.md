---
date: 2026-12-18
topic: new-area-identification
---

# New Area Identification via Translation-Registered Area Maps

## Summary

Build a game-agnostic area mapper for 2D scrolling-camera games. Each worker registers frames where the whole screen shifted into undistorted per-area maps, and after any discontinuity uses template matching to tell a revisited area from a new one. The main process merges every worker's maps into one global per-run atlas and pushes it back to workers. It logs total areas, newly identified areas, and total covered territory to TensorBoard. The atlas replaces the `cv2.Stitcher` master map.

---

## Problem Frame

The roadmap's next step after map stitching is identifying new areas, then rewarding exploration with it. The plan was to template-match screens against `images/master_map.png`, the mosaic `cv2.Stitcher` builds from discovered-state screenshots.

Experiments on 3,000 real frames from two start states showed that mosaic cannot carry this:

- `cv2.Stitcher` reports success while returning a perspective-warped, blended image of one room. It silently drops the other rooms.
- One sync over 136 screenshots took 100 seconds. A real 12-worker run spent about 5.5 minutes stitching at training end and produced no map.
- On one screenshot set `cv2.Stitcher` raised `cv2.error`. `_sync_master_map` does not catch it, so it would crash training.

The same experiments showed what does work. Walking scrolls the camera by a pure integer translation, which phase correlation recovers in about 0.2 ms per step. Pasting frames at those offsets yields clean room maps. A generic test ("one whole-screen shift explains over 95% of the change") recovered Pokemon Red's 16-pixel walking steps without being told the step size. Menu, dialog, and NPC-only changes never passed it. Re-identification is the hard part. Naive exact-pixel matching after a door or fade failed when sprites had moved, producing 8 maps for 2 rooms. A second prototype that matched only over known map pixels and accepted up to 15% mismatching pixels produced the correct 2 rooms and 1 lab, at about 0.5 ms per step. Those runs stayed indoors.

---

## Key Decisions

- **Uncovered map territory is the unit of exploration.** Walking further along a known route counts, not only entering a new map. This gives the reward phase a signal that grows with spatial coverage.
- **Scope is 2D scrolling-camera games, with no game-specific constants.** No tile size, step size, text-box detector, or palette assumption. On 3D or flip-screen games the mapper reports nothing, and the existing visit-count reward still covers them. This is narrower than the visit-count hash, which works on any game with a screen, and is accepted as the price of a geographic signal.
- **Only confidently shifted frames build maps.** A frame contributes pixels, or confirms an area, only when one translation moves most of the screen. Menus, dialogs, battles, and fades rarely produce such a shift, so they almost never create areas or paint into maps, with no per-game detection. Small local changes at a still camera, such as an NPC stepping, keep the current segment alive.
- **Visually identical places count as one area.** Pokemon Centers and Marts look the same in every town. A pixel-only mechanism cannot tell them apart, and this is accepted. Places that do not look alike must never merge.
- **Replace `cv2.Stitcher` entirely.** Running both would keep a slow, crash-prone, misleading picture alongside a correct one.
- **Observability only in this phase.** Reward, termination, and observations stay unchanged. The per-step territory signal is exposed so the reward phase can consume it without rework.
- **Global atlas per run, saved per run.** All workers explore the same world, so their maps merge into one atlas and the merged atlas is pushed back to every worker, mirroring the visit-count pull, merge, and push. Each run starts empty, matching visit counts, so a fresh policy is never denied credit for territory a previous run covered. Each run's final atlas is saved in its own run directory, never into a shared file.

---

## Requirements

**Map building**

- R1. A frame contributes pixels to the current area map only when a single translation explains its change from the previous frame and moves the large majority of the non-HUD screen.
- R2. Frames are placed at their measured integer offset with no warping, scaling, or blending of already-mapped pixels.
- R3. Near-uniform frames, such as fades, never count as a confident translation.
- R4. Screen regions that stay fixed while the rest of the screen scrolls, such as a HUD, are detected automatically from frames that pass R1 and are excluded from shift measurement and from maps.
- R5. No game-specific constant (tile size, step size, screen layout, text-box shape) is used anywhere in the mechanism.

**Area identification**

- R6. A frame whose change is confined to a small part of an otherwise unchanged screen keeps the current segment and contributes no pixels. Only a frame that neither a still camera nor a confident translation explains ends the segment.
- R7. When a new segment begins, the screen is first checked against the last known position, then template-matched against every known area map, tolerating sprite and tile-animation differences.
- R8. A matched segment resumes mapping in that area at the matched position.
- R9. An unmatched segment becomes a new area only after its first confident translation, so a screen that never scrolls, such as a menu or battle, never becomes an area. Non-camera whole-screen shifts, such as battle screen-shake, must not promote a segment to an area.

**Global atlas and signal**

- R10. Every worker's area maps merge into one global per-run atlas in the main process on a periodic sync, and the merged atlas is pushed back to every worker, as the visit-count sync does.
- R11. An area found independently by two workers, or entered from two sides by one worker, ends up as one area once the explored pieces overlap.
- R12. Each step reports, in the step's info, how many screen pixels it revealed that are in neither the worker's local maps nor its latest copy of the global atlas. A new area's first screen counts as revealed.
- R13. TensorBoard logs total areas, newly identified areas, and total covered territory at each sync. The area total can drop when pieces fuse.
- R14. TensorBoard logs an image of the global atlas at each sync.
- R15. Each run starts with an empty atlas, a worker's maps persist across episode resets within the run, and the final atlas is saved in that run's own directory.

**Replacement and safety**

- R16. `cv2.Stitcher`-based stitching, its master-map file handling, and its TensorBoard image are removed.
- R17. No failure in mapping, matching, merging, or saving raises into training or halts it.
- R18. Per-step mapping cost stays small relative to an emulator step.
- R19. Reward, termination, and observations from `PokemonRedEnv.step` and `reset` are unaffected by the atlas.

---

## Acceptance Examples

- AE1. **Covers R1, R9.** Given the player opens the start menu and scrolls through items, when the menu frames arrive, then no pixels are added to any map and no area is created.
- AE2. **Covers R6, R7, R8.** Given the player walks out of a room and back in, when the area's first frame arrives after the fade, then mapping resumes in the existing area map and the area count does not change, even if an NPC has moved.
- AE3. **Covers R9.** Given a wild battle starts and ends, when the battle screens arrive, then no area is created, and when the overworld returns the existing area resumes.
- AE4. **Covers R11.** Given two workers each enter the same town in the same sync interval, when the sync runs, then the global atlas holds one area for that town.
- AE5. **Covers R6.** Given the player stands still while an NPC walks and tiles animate, when those frames arrive, then the segment does not end and no re-identification runs.
- AE6. **Covers R1.** Given the player scrolls a list inside a static menu frame, when the list moves, then the shift moves too little of the screen to count, and no area or territory is created.
- AE7. **Covers R4.** Given a game with a fixed status bar and a scrolling world, when the player walks, then shifts are measured from the world and the status bar never appears in a map.

---

## Success Criteria

- A real-ROM E2E run, driven by the env's own action set, is scored against the ROM's current map ID and player coordinates. Only the test harness reads them, never the mechanism.
- In that run, every re-entry into a visited place is recognized, with zero false splits.
- In that run, no two places that do not look alike are merged, with zero false merges.
- A route or town entered from two sides ends up as one area once the explored pieces overlap.
- The unchanged mapper recovers exact shifts on synthetic scrolling sequences that use a step size other than 16 pixels and a fixed overlay band, and the band never appears in a map.
- Training throughput with the mapper enabled is not measurably lower than without it.
- The logged atlas image shows undistorted rooms and routes a human can recognize.

---

## Scope Boundaries

**Deferred for later:**
- Reward shaping from new areas or territory. That is the next roadmap item and consumes R12.
- Restoring an atlas when resuming training from a checkpoint. This waits on the same resume feature `initial_visit_counts` already anticipates.

**Outside this feature:**
- 3D games and flip-screen games without scrolling transitions.
- Parallax or multi-layer scrolling, where one translation cannot explain the frame.
- A single atlas shared across runs.

---

## Dependencies / Assumptions

- Camera motion in target games is a pure integer translation of most of the screen. Verified on Pokemon Red only; R4 assumes HUD games keep the HUD static.
- Sprite-tolerant template matching can reach the re-identification success criteria outdoors as well as indoors. The second prototype passed indoors only, so outdoor and repetitive-terrain matching is the main technical risk.
- The prototype frames came from a walk-biased script without the START action. Thresholds are re-checked against the env's own action set during E2E verification.
- E2E verification uses the locally available ROM with PyBoy pinned below 2.7, which the bundled start states require.

---

## Outstanding Questions

**Deferred to Planning:**
- How sprite tolerance in matching is achieved: masking pixels that changed across visits, a mismatch-ratio threshold, or another method.
- How partially overlapping maps of one area, built by different workers or segments, are recognized and fused during merge, and how area IDs and a worker's current position are re-based when that happens.
- How battle screen-shake and similar non-camera shifts are kept from promoting a segment, for example a minimum count of consistent shifts.
- How R12's per-step value is aggregated for logging, since the callback currently logs only the final step's info at truncation.
- Sync cadence for the atlas merge and how much map data crosses process boundaries per sync.
- Whether discovered-state screenshots are still needed once `cv2.Stitcher` is gone.

---

## Sources / Research

- `tensorboard_callback.py` (`_sync_master_map`, `sync_visit_counts`): the stitching path being replaced and the cross-worker sync pattern to mirror.
- `stitching/stitch.py`: `stitch_images`, the unguarded `cv2.Stitcher` call.
- `pokemon_red_env.py` (`calculate_fitness`, `step`): where per-step mapping and the info signal attach.
- `main.py` (`initial_visit_counts`): the per-run reset precedent and future resume hook.
- `docs/brainstorms/2026-09-09-persistent-exploration-reward-requirements.md`: the pixel-only, no-RAM principle.
- `docs/brainstorms/2026-09-10-map-stitching-observability-requirements.md`: the master map this replaces.
