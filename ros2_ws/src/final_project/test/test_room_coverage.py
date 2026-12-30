import math

import numpy as np

from final_project.room_coverage import BLOCKED, SEARCHED, UNKNOWN, UNSEEN, RoomGrid


def test_camera_marks_only_in_view_and_in_front_of_obstacles():
    cells = np.full((13, 13), UNSEEN, dtype=np.int8)
    cells[:, 7] = BLOCKED
    cells[:, 0] = UNKNOWN
    grid = RoomGrid(cells, 0.25, (1.0, -2.0, math.pi / 2), 2.0, math.pi / 3)

    cell = (6, 3)
    assert grid.cell_at(*grid.center(*cell)) == cell
    grid.observe(cell, math.pi / 2)

    assert cells[6, 6] == SEARCHED
    assert cells[6, 8] == UNSEEN
    assert cells[6, 2] == UNSEEN
    assert cells[10, 3] == UNSEEN
    assert np.all(cells[:, 7] == BLOCKED)
    assert np.all(cells[:, 0] == UNKNOWN)


def test_diagonal_wall_corner_blocks_vision():
    cells = np.full((4, 4), UNSEEN, dtype=np.int8)
    cells[1, 2] = UNKNOWN
    cells[2, 1] = BLOCKED
    grid = RoomGrid(cells, 0.25, (0.0, 0.0, 0.0), 2.0, math.pi / 3)

    grid.observe((1, 1), math.pi / 4)

    assert cells[2, 2] == UNSEEN


def test_viewpoint_targets_unseen_floor_within_safe_connected_space():
    cells = np.full((18, 28), BLOCKED, dtype=np.int8)
    cells[1:-1, 1:13] = SEARCHED
    cells[1:-1, 15:-1] = UNSEEN
    cells[8, 13:15] = SEARCHED  # too narrow to drive through
    cells[2:6, 9:12] = UNSEEN
    grid = RoomGrid(cells, 0.25, (0.0, 0.0, 0.0), 2.5, math.pi / 3)

    goal = grid.select_viewpoint((8, 5), 0.0, 0.35, set())

    assert goal is not None
    assert 2 <= goal.col <= 11
    assert goal.gain == grid.view_gain(goal)
    assert goal.gain > 0
    grid.observe((goal.row, goal.col), goal.yaw)
    assert grid.view_gain(goal) == 0
    assert np.all(cells[1:-1, 15:-1] == UNSEEN)


def test_sealed_room_has_no_frontier_in_the_other_room():
    cells = np.full((11, 11), SEARCHED, dtype=np.int8)
    cells[:, 6] = BLOCKED
    cells[:, 7:] = UNSEEN
    grid = RoomGrid(cells, 0.25, (0.0, 0.0, 0.0), 2.0, math.pi / 3)

    assert grid.select_viewpoint((5, 3), 0.0, 0.35, set()) is None


def test_recovery_viewpoint_requires_translation():
    cells = np.full((13, 13), UNSEEN, dtype=np.int8)
    grid = RoomGrid(cells, 0.25, (0.0, 0.0, 0.0), 2.5, math.pi / 3)
    start = (6, 6)
    goal = grid.select_viewpoint(start, 0.0, 0.35, set(), minimum_travel=0.35)
    assert goal is not None
    assert math.hypot(goal.row - start[0], goal.col - start[1]) * 0.25 >= 0.35
