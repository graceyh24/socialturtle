"""Validate and execute a camera inspection standoff."""

import math


MIN_INSPECTION_DISTANCE_M = 1.6
MAX_INSPECTION_DISTANCE_M = 5.0
INSPECTION_SPEED_MPS = 0.15
CLEARANCE_M = 0.45
SECTOR_RADIUS = math.radians(45)


def upper_body_cropped(y_min, y_max, image_height):
    return y_min <= image_height * 0.05 and y_max - y_min >= image_height * 0.5


def framing_standoff(distance, current_distance):
    """Request additional room when the top of a large person box is clipped."""
    minimum = MIN_INSPECTION_DISTANCE_M + 0.4
    if current_distance is not None:
        minimum = max(minimum, current_distance + 0.4)
    return min(MAX_INSPECTION_DISTANCE_M, max(distance, minimum))


def valid_inspection_distance(distance):
    return (
        type(distance) in (int, float)
        and MIN_INSPECTION_DISTANCE_M <= distance <= MAX_INSPECTION_DISTANCE_M
    )


def scan_clearances(scan, laser_yaw=0.0):
    """Check that the front and rear sectors are observed and clear."""
    increment = abs(scan.angle_increment)
    if (not all(map(math.isfinite, (increment, scan.angle_min, laser_yaw)))
            or increment <= 0 or not scan.range_max >= CLEARANCE_M):
        return False, False
    expected = max(1, math.floor(2 * SECTOR_RADIUS / increment) - 1)
    seen = [0, 0]
    clear = [True, True]
    for index, distance in enumerate(scan.ranges):
        angle = math.remainder(scan.angle_min + index * scan.angle_increment + laser_yaw, math.tau)
        if abs(angle) <= SECTOR_RADIUS:
            side = 0
        elif abs(angle) >= math.pi - SECTOR_RADIUS:
            side = 1
        else:
            continue
        seen[side] += 1
        # Positive infinity means no object detected within the scan range.
        if not (distance >= CLEARANCE_M and distance >= scan.range_min):
            clear[side] = False
    return tuple(clear[side] and seen[side] >= expected for side in (0, 1))


def inspection_speed(current, target, heading, gain, front_clear, rear_clear):
    if not all(map(math.isfinite, (current, target, heading))) or current <= 0:
        return 0.0
    error = current - target
    if abs(heading) > math.radians(20) or abs(error) <= 0.1:
        return 0.0
    if (error > 0 and not front_clear) or (error < 0 and not rear_clear):
        return 0.0
    return max(-INSPECTION_SPEED_MPS, min(INSPECTION_SPEED_MPS, gain * error))
