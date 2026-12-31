"""
Pixel-only area mapping for 2D scrolling-camera games.

Turns a stream of rendered frames into undistorted per-area maps by
measuring whole-screen camera translations, recognizes revisited areas
with a sprite-tolerant search over all known areas (area_set.py), and
merges every worker's maps into one global atlas. Nothing here reads
emulator memory or uses game-specific constants (tile size, step size,
screen layout), so the same mechanism applies to any game whose camera
scrolls by translation.

See docs/plans/2026-12-18-001-feat-new-area-identification-plan.md.
"""
