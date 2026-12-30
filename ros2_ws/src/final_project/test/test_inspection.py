import math
from types import SimpleNamespace

import pytest

from final_project.inspection import inspection_speed, scan_clearances


@pytest.mark.parametrize(
    ("current", "target", "heading", "front", "rear", "speed"),
    [
        (2.0, 1.0, 0.0, True, False, 0.15),
        (1.0, 2.0, 0.0, False, True, -0.15),
        (1.0, 2.0, 0.0, True, False, 0.0),
        (2.0, 1.0, 0.0, False, True, 0.0),
        (1.05, 1.0, 0.0, True, True, 0.0),
        (2.0, 1.0, math.radians(30), True, True, 0.0),
        (float("nan"), 1.0, 0.0, True, True, 0.0),
    ],
)
def test_inspection_speed_tracks_standoff_with_clearance(
    current, target, heading, front, rear, speed
):
    assert inspection_speed(current, target, heading, 0.5, front, rear) == speed


def test_rear_obstacle_blocks_reversing():
    scan = SimpleNamespace(
        angle_min=0.0,
        angle_increment=math.radians(1),
        range_min=0.1,
        range_max=3.5,
        ranges=[float("inf")] * 360,
    )
    scan.ranges[180] = 0.3
    assert scan_clearances(scan) == (True, False)
    assert scan_clearances(scan, laser_yaw=math.pi) == (False, True)


def test_unobserved_rear_sector_blocks_reversing():
    scan = SimpleNamespace(
        angle_min=math.radians(-60),
        angle_increment=math.radians(1),
        range_min=0.1,
        range_max=3.5,
        ranges=[float("inf")] * 121,
    )
    assert scan_clearances(scan) == (True, False)
