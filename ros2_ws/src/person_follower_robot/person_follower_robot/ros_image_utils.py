"""
ros_image_utils.py

Minimal, dependency-free sensor_msgs/Image <-> numpy conversion.

Why this exists instead of cv_bridge:
cv_bridge's Python module imports a compiled boost extension
(cv_bridge.boost.cv_bridge_boost) that was built against numpy's C API for
whichever numpy 1.x was present at build time on your ROS distro's release
machine. If your environment has numpy 2.x installed (e.g. pulled in by
`pip install ultralytics`), that compiled extension can raise
"AttributeError: _ARRAY_API not found" / ABI warnings, and in some setups
image conversion can misbehave rather than just warn.

Since we only need two encodings here (bgr8/rgb8 for the color image and
32FC1 for the depth image), it's simpler and more robust to parse the raw
byte buffer ourselves -- no compiled extension, no numpy ABI coupling.
"""

import numpy as np

_ENCODING_TABLE = {
    "bgr8": (np.uint8, 3),
    "rgb8": (np.uint8, 3),
    "mono8": (np.uint8, 1),
    "8UC1": (np.uint8, 1),
    "16UC1": (np.uint16, 1),
    "32FC1": (np.float32, 1),
}


def imgmsg_to_cv2(msg):
    """Convert a sensor_msgs/Image to a numpy array.

    Color encodings (bgr8/rgb8) are always returned as BGR, 3-channel,
    uint8 -- i.e. ready to hand straight to OpenCV/YOLO the same way
    cv_bridge's imgmsg_to_cv2(..., 'bgr8') would.
    Single-channel encodings (32FC1, mono8, etc.) are returned as a 2D
    array in their native dtype (e.g. depth in meters for 32FC1).
    """
    encoding = msg.encoding
    if encoding not in _ENCODING_TABLE:
        raise ValueError(f"Unsupported image encoding: {encoding!r}")

    dtype, channels = _ENCODING_TABLE[encoding]
    dtype = np.dtype(dtype)
    if msg.is_bigendian:
        dtype = dtype.newbyteorder(">")

    buf = np.frombuffer(msg.data, dtype=dtype)
    row_elements = msg.step // dtype.itemsize
    buf = buf.reshape(msg.height, row_elements)

    used_elements = msg.width * channels
    buf = buf[:, :used_elements]  # drop row padding, if any

    if channels == 1:
        arr = buf.reshape(msg.height, msg.width)
    else:
        arr = buf.reshape(msg.height, msg.width, channels)
        if encoding == "rgb8":
            arr = arr[..., ::-1]  # rgb8 -> bgr order

    return np.ascontiguousarray(arr)
