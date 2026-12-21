"""
Renders a global atlas as images: one PNG per area plus a labeled grid of
every area for TensorBoard.
"""

from pathlib import Path

import cv2
import numpy as np

# Unknown map pixels render as this mid gray, distinct from the black and
# white that games commonly use for void and walls.
UNKNOWN_SHADE = 96

# Space between areas in the grid image, and its color.
GRID_GAP = 8
GRID_BACKGROUND = 200

# Rows of the grid wrap once they would exceed this width.
GRID_MAX_ROW_WIDTH = 2048

# The logged grid image is downscaled to fit within this size per side;
# saved per-area PNGs always keep full resolution.
MAX_LOGGED_SIDE = 2048


def render_area(area):
    """The area's known bounding box as a uint8 image, unknown pixels gray."""
    if area.known_pixels == 0:
        return None
    rows = np.flatnonzero(area.known.any(axis=1))
    cols = np.flatnonzero(area.known.any(axis=0))
    region = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    return np.where(area.known[region], area.pixels[region], UNKNOWN_SHADE).astype(np.uint8)


def render_grid(areas):
    """
    All areas packed into rows, largest first, each labeled with its id.
    Returns a single-channel uint8 image, or None if no area has pixels.
    """
    tiles = []
    for area_id, area in sorted(areas.items()):
        image = render_area(area)
        if image is not None:
            labeled = cv2.copyMakeBorder(image, 14, 0, 0, 0, cv2.BORDER_CONSTANT, value=GRID_BACKGROUND)
            cv2.putText(labeled, str(area_id), (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1, cv2.LINE_AA)
            tiles.append(labeled)
    if not tiles:
        return None
    tiles.sort(key=lambda t: t.shape[0], reverse=True)

    rows, row, row_width = [], [], 0
    for tile in tiles:
        if row and row_width + tile.shape[1] > GRID_MAX_ROW_WIDTH:
            rows.append(row)
            row, row_width = [], 0
        row.append(tile)
        row_width += tile.shape[1] + GRID_GAP
    rows.append(row)

    width = max(sum(t.shape[1] + GRID_GAP for t in r) for r in rows) + GRID_GAP
    height = sum(max(t.shape[0] for t in r) + GRID_GAP for r in rows) + GRID_GAP
    grid = np.full((height, width), GRID_BACKGROUND, dtype=np.uint8)
    y = GRID_GAP
    for r in rows:
        x = GRID_GAP
        for tile in r:
            grid[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
            x += tile.shape[1] + GRID_GAP
        y += max(t.shape[0] for t in r) + GRID_GAP
    return grid


def fit_for_logging(image):
    """Downscales image so neither side exceeds MAX_LOGGED_SIDE."""
    scale = MAX_LOGGED_SIDE / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def save_atlas(areas, directory):
    """
    Writes area_<id>.png for every area and atlas.png (the grid) into
    directory. Returns the grid image, or None if the atlas is empty.
    Raises OSError if a file cannot be written.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for area_id, area in areas.items():
        image = render_area(area)
        if image is not None and not cv2.imwrite(str(directory / f"area_{area_id}.png"), image):
            raise OSError(f"Could not write {directory / f'area_{area_id}.png'}")
    grid = render_grid(areas)
    if grid is not None and not cv2.imwrite(str(directory / "atlas.png"), grid):
        raise OSError(f"Could not write {directory / 'atlas.png'}")
    return grid
