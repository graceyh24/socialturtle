"""Visual coverage and viewpoint selection on a static occupancy grid."""

from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np


UNSEEN = 0
SEARCHED = 50
BLOCKED = 100
UNKNOWN = -1


def yaw_of(rotation):
    return math.atan2(
        2 * (rotation.w * rotation.z + rotation.x * rotation.y),
        1 - 2 * (rotation.y ** 2 + rotation.z ** 2),
    )


def angle_error(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class Viewpoint:
    row: int
    col: int
    heading: int
    yaw: float
    gain: int

    @property
    def key(self):
        return self.row, self.col, self.heading


@lru_cache(maxsize=4)
def ray_offsets(radius):
    """Sample rays at half-cell intervals in grid coordinates."""
    angles = np.linspace(-math.pi, math.pi, math.ceil(4 * math.pi * radius),
                         endpoint=False)
    steps = np.arange(1, math.ceil(2 * radius) + 1) / 2
    rows = np.floor(0.5 + np.sin(angles[:, None]) * steps).astype(np.int32)
    cols = np.floor(0.5 + np.cos(angles[:, None]) * steps).astype(np.int32)
    previous_rows = np.column_stack((np.zeros(len(angles), dtype=np.int32), rows[:, :-1]))
    previous_cols = np.column_stack((np.zeros(len(angles), dtype=np.int32), cols[:, :-1]))
    in_range = (rows * rows + cols * cols <= radius ** 2) & ((rows != 0) | (cols != 0))
    return rows, cols, previous_rows, previous_cols, in_range


class RoomGrid:
    def __init__(self, cells, resolution, origin, view_range, fov):
        if (not math.isfinite(resolution) or resolution <= 0 or not cells.size
                or not math.isfinite(view_range) or view_range < resolution
                or not 0 < fov < math.pi):
            raise ValueError("Invalid map resolution, camera range, or field of view")
        self.cells = cells
        self.resolution = resolution
        self.x, self.y, self.yaw = origin
        self.cos = math.cos(self.yaw)
        self.sin = math.sin(self.yaw)
        self.fov = fov
        self.radius = view_range / resolution
        self.free = (cells == UNSEEN) | (cells == SEARCHED)
        _, self.rooms = cv2.connectedComponents(self.free.astype(np.uint8), connectivity=4)

    @classmethod
    def from_message(cls, msg, view_range, fov, static_map=False):
        info = msg.info
        position = info.origin.position
        cells = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
        if static_map:
            cells = np.where(cells == UNSEEN, UNSEEN,
                             np.where(cells < 0, UNKNOWN, BLOCKED)).astype(np.int8)
        return cls(cells, info.resolution,
                   (position.x, position.y, yaw_of(info.origin.orientation)),
                   view_range, fov)

    def cell_at(self, x, y):
        dx, dy = x - self.x, y - self.y
        col = math.floor((self.cos * dx + self.sin * dy) / self.resolution)
        row = math.floor((-self.sin * dx + self.cos * dy) / self.resolution)
        if 0 <= row < self.cells.shape[0] and 0 <= col < self.cells.shape[1]:
            return row, col
        return None

    def center(self, row, col):
        x = (col + 0.5) * self.resolution
        y = (row + 0.5) * self.resolution
        return self.x + self.cos * x - self.sin * y, self.y + self.sin * x + self.cos * y

    def room_at(self, cell):
        if cell is None or self.rooms[cell] == 0:
            return None
        return self.rooms == self.rooms[cell]

    def visible(self, cell):
        """Return visible free cells and their world bearings from a grid cell."""
        row, col = cell
        dr, dc, previous_dr, previous_dc, in_range = ray_offsets(self.radius)
        rows, cols = row + dr, col + dc
        height, width = self.cells.shape
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        rows = np.clip(rows, 0, height - 1)
        cols = np.clip(cols, 0, width - 1)
        previous_rows = np.clip(row + previous_dr, 0, height - 1)
        previous_cols = np.clip(col + previous_dc, 0, width - 1)
        # Require both side cells at diagonal crossings to block corner leaks.
        clear = (inside & self.free[rows, cols]
                 & self.free[previous_rows, cols] & self.free[rows, previous_cols])
        reached = np.logical_and.accumulate(clear, axis=1)
        reached &= in_range
        indices = np.flatnonzero(np.bincount((rows * width + cols)[reached]))
        rows, cols = np.divmod(indices, width)
        return rows, cols, np.arctan2(rows - row, cols - col) + self.yaw

    def observe(self, cell, camera_yaw):
        if cell is not None and self.free[cell]:
            rows, cols, bearings = self.visible(cell)
            in_view = np.abs(angle_error(bearings - camera_yaw)) <= self.fov / 2
            self.cells[rows[in_view], cols[in_view]] = SEARCHED

    def view_gain(self, viewpoint):
        rows, cols, bearings = self.visible((viewpoint.row, viewpoint.col))
        in_view = np.abs(angle_error(bearings - viewpoint.yaw)) <= self.fov / 2
        return np.count_nonzero(in_view & (self.cells[rows, cols] == UNSEEN))

    def select_viewpoint(self, start, robot_yaw, clearance, excluded, minimum_travel=0.0):
        room = self.room_at(start)
        if room is None:
            return None
        unsearched = room & (self.cells == UNSEEN)
        if not unsearched.any():
            return None

        padded = np.pad(self.free.astype(np.uint8), 1)
        distances = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        # The distance transform measures to cell centers. Allow for the
        # occupied cell's half-diagonal and treat the map edge as an obstacle.
        safe = room & (distances * self.resolution >= clearance + self.resolution / math.sqrt(2))
        if not safe[start]:
            return None
        _, regions = cv2.connectedComponents(safe.astype(np.uint8), connectivity=4)
        distance_to_unsearched = cv2.distanceTransform(
            (~unsearched).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        rows, cols = np.nonzero(
            (regions == regions[start]) & (distance_to_unsearched <= self.radius)
        )
        if not len(rows):
            return None
        travel = np.hypot(rows - start[0], cols - start[1]) * self.resolution
        far_enough = travel >= minimum_travel
        rows, cols, travel = rows[far_enough], cols[far_enough], travel[far_enough]
        if not len(rows):
            return None

        # Score one clearance-safe pose per tile.
        # Fall back to remaining safe cells if the regular samples see no gain.
        stride = max(1, round(0.6 / self.resolution))
        tile_width = math.ceil(self.cells.shape[1] / stride)
        tiles = (rows // stride) * tile_width + cols // stride
        order = np.lexsort((-distances[rows, cols], travel))
        _, first = np.unique(tiles[order], return_index=True)
        samples = set(zip(rows[order[first]], cols[order[first]]))
        headings = np.arange(12) * (math.tau / 12) + self.yaw

        def evaluate(cell):
            row, col = cell
            visible_rows, visible_cols, bearings = self.visible(cell)
            remaining = bearings[self.cells[visible_rows, visible_cols] == UNSEEN]
            gains = np.count_nonzero(
                np.abs(angle_error(remaining[:, None] - headings)) <= self.fov / 2,
                axis=0,
            )
            distance = math.hypot(row - start[0], col - start[1]) * self.resolution
            best = None
            for heading, gain in enumerate(gains):
                if gain and (row, col, heading) not in excluded:
                    turn = abs(angle_error(headings[heading] - robot_yaw))
                    score = gain / (1 + distance + 0.15 * turn)
                    if best is None or score > best[0]:
                        best = score, Viewpoint(row, col, heading, float(headings[heading]), int(gain))
            return best

        best = None
        for cell in sorted(samples):
            candidate = evaluate(cell)
            if candidate is not None and (best is None or candidate[0] > best[0]):
                best = candidate
        if best is not None:
            return best[1]

        for index in order:
            cell = rows[index], cols[index]
            if cell not in samples:
                candidate = evaluate(cell)
                if candidate is not None:
                    return candidate[1]
        return None
