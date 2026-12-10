import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from concurrent.futures import Future, ThreadPoolExecutor
from sensor_msgs.msg import CompressedImage, LaserScan, Image, CameraInfo
from std_msgs.msg import Bool, Float32, String
from geometry_msgs.msg import PoseStamped
import cv2
import numpy as np
import array
import math
import os
from ultralytics import YOLO
import torch
from .sort import Sort
from tf2_ros import Buffer, TransformListener
import tf2_geometry_msgs  # <- comes with tf2_ros package
from tf_transformations import quaternion_from_euler
from collections import deque
from rclpy.duration import Duration
from tf2_ros import TransformException  # type: ignore[attr-defined]
import time
from dataclasses import dataclass
from typing import Optional, Sequence
from rclpy.time import Time
from openai import APIError
from .vlm_target_selector import (
    OpenAITargetSelector,
    VLMAction,
    VLMActionDecision,
    serialize_action_decision,
)


@dataclass
class AlphaBeta:
    """1-D α-β tracker for slowly-moving targets."""

    alpha: float = 0.25  # smoothing gain
    beta: float = 0.25**2 / 2  # derived velocity gain

    x: Optional[float] = None  # filtered position (m)
    v: float = 0.0  # filtered velocity (m/s)
    t: Optional[float] = None  # last update timestamp (s)

    def reset(self):
        self.x, self.v, self.t = None, 0.0, None

    def update(self, z: float, t_now: Optional[float] = None) -> float:
        """
        Update filter with new distance measurement *z* (metres).
        Returns current filtered distance (metres).
        """
        if t_now is None:
            t_now = time.time()

        # initialise on first sample
        if self.x is None or abs(z - self.x) > 2.0:  # discard >2 m jump
            self.x, self.v, self.t = z, 0.0, t_now
            return self.x

        assert self.t is not None  # guaranteed set together with self.x above
        dt = max(t_now - self.t, 1e-3)

        # 1 · predict
        x_pred = self.x + self.v * dt
        v_pred = self.v

        # 2 · residual
        r = z - x_pred

        # 3 · correct
        self.x = x_pred + self.alpha * r
        self.v = v_pred + self.beta * r / dt
        self.t = t_now

        return self.x


class PositionFilter:
    """Filter for smoothing position measurements over time"""

    def __init__(self, window_size=5, min_confidence=3):
        self.x_buffer = deque(maxlen=window_size)
        self.y_buffer = deque(maxlen=window_size)
        self.heading_buffer = deque(maxlen=window_size)
        self.distance_buffer = deque(maxlen=window_size)
        self.window_size = window_size
        self.min_confidence = (
            min_confidence  # Minimum measurements needed for valid output
        )
        self.valid_measurements = 0
        self.last_valid_x: Optional[float] = None
        self.last_valid_y: Optional[float] = None
        self.last_valid_heading: Optional[float] = None
        self.last_valid_distance: Optional[float] = None

    def update(self, x, y, heading, distance):
        """Add new measurements to the filter"""
        # Check if this is a valid measurement
        if not (
            math.isnan(x)
            or math.isnan(y)
            or math.isnan(heading)
            or math.isnan(distance)
        ):
            self.x_buffer.append(x)
            self.y_buffer.append(y)
            self.heading_buffer.append(heading)
            self.distance_buffer.append(distance)
            self.valid_measurements += 1

            # Update last valid values
            self.last_valid_x = x
            self.last_valid_y = y
            self.last_valid_heading = heading
            self.last_valid_distance = distance

        # Reset valid count if we have a full buffer of measurements
        if len(self.x_buffer) >= self.window_size:
            self.valid_measurements = self.window_size

    def get_filtered_position(self):
        """Get the filtered position if we have enough confidence"""
        if self.valid_measurements >= self.min_confidence:
            # Use median filtering to reject outliers
            x = float(np.median(self.x_buffer))
            y = float(np.median(self.y_buffer))
            heading = float(np.median(self.heading_buffer))
            distance = float(np.median(self.distance_buffer))
            return x, y, heading, distance, True
        elif (
            self.last_valid_x is not None
            and self.last_valid_y is not None
            and self.last_valid_heading is not None
            and self.last_valid_distance is not None
        ):
            # Return last valid measurement if we don't have enough confidence
            # but have seen some valid measurements before
            return (
                self.last_valid_x,
                self.last_valid_y,
                self.last_valid_heading,
                self.last_valid_distance,
                False,
            )
        else:
            # No valid measurements yet
            return float("nan"), float("nan"), float("nan"), float("nan"), False

    def reset(self):
        """Reset the filter"""
        self.x_buffer.clear()
        self.y_buffer.clear()
        self.heading_buffer.clear()
        self.distance_buffer.clear()
        self.valid_measurements = 0


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("PerceptionNode")

        self.declare_parameter("target_description", "I am in the green shirt")
        self.declare_parameter("vlm_model", "gpt-4o-mini")
        self.declare_parameter("vlm_confidence_threshold", 0.8)
        self.declare_parameter("vlm_query_interval_sec", 2.0)

        self.target_description = str(
            self.get_parameter("target_description").value
        )
        self.vlm_model = str(self.get_parameter("vlm_model").value)
        self.vlm_confidence_threshold = float(
            self.get_parameter("vlm_confidence_threshold").value
        )
        self.vlm_query_interval_sec = float(
            self.get_parameter("vlm_query_interval_sec").value
        )
        if not 0.0 <= self.vlm_confidence_threshold <= 1.0:
            raise ValueError(
                "vlm_confidence_threshold must be between 0 and 1"
            )
        if self.vlm_query_interval_sec <= 0.0:
            raise ValueError(
                "vlm_query_interval_sec must be greater than 0"
            )

        api_key = os.environ.get("AIS_OPENAI_DIRECT_V2_PROD_API_KEY")
        if not api_key:
            raise RuntimeError(
                "AIS_OPENAI_DIRECT_V2_PROD_API_KEY is required "
                "for VLM target selection"
            )
        self.vlm_selector = OpenAITargetSelector(api_key, self.vlm_model)
        self.vlm_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vlm-target-selector"
        )
        self._vlm_future: Optional[Future[VLMActionDecision]] = None
        self._last_vlm_query_time = 0.0
        self._selection_confidence = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.get_logger().info(f"Loading YOLO detector on device: {device}")

        # Reduced from YOLO's default 640 — inference cost scales roughly
        # with pixel count, so this is the single biggest speed lever.
        self.inference_imgsz = 320

        if device == "cpu":
            # ONNX Runtime is meaningfully faster than PyTorch for CPU
            # inference. Export once (cached to disk) and load that instead
            # of the .pt checkpoint. GPU path keeps using .pt/.to(device)
            # since PyTorch-on-CUDA is already fast and onnx-gpu would add
            # an extra dependency (onnxruntime-gpu) for little benefit here.
            onnx_path = "yolov8n.onnx"
            if not os.path.exists(onnx_path):
                self.get_logger().info(
                    "Exporting yolov8n to ONNX for faster CPU inference "
                    "(one-time; cached to disk for future runs)..."
                )
                # dynamic=True: without this, the exported graph hardcodes
                # whatever imgsz was set at export time, and changing
                # inference_imgsz later without deleting the stale cached
                # .onnx file causes a shape-mismatch error at inference
                # time. dynamic=True accepts any input resolution, so
                # future imgsz changes just work.
                YOLO("yolov8n.pt").export(
                    format="onnx", imgsz=self.inference_imgsz, dynamic=True
                )
            self.detector = YOLO(onnx_path, task="detect")
        else:
            self.detector = YOLO("yolov8n.pt", verbose=False).to(device)

        class_names = self.detector.names
        if 0 in class_names and class_names[0] == "person":
            self.get_logger().info("Confirmed 'person' class is at index 0")
        else:
            self.get_logger().warn("Warning: 'person' class not at expected index 0")
            # Find person class if it exists
            person_idx = None
            for idx, name in class_names.items():
                if name.lower() == "person":
                    person_idx = idx
                    break
            if person_idx is not None:
                self.get_logger().info(f"Found 'person' at index {person_idx}")
            else:
                self.get_logger().error("Error: 'person' class not found in model")

        self.person_class_idx = 0  # COCO dataset standard index for person

        # Process every Nth incoming frame; skipped frames return early
        # without republishing, so downstream nodes just keep using the
        # last-received values until the next processed frame arrives.
        self.frame_skip = 1
        self._frame_counter = 0

        # Debugging instrumentation added while chasing a per-frame
        # latency bug (root cause found: array.array vs plain bytes when
        # assigning to Image/CompressedImage.data fields). Leave off by
        # default now that it's fixed — logging every single frame adds
        # real overhead and spam once nothing is actively being debugged.
        self.enable_timing_logs = False

        # Increase min_hits to require more consecutive detections before tracking
        # Increase max_age to keep tracks alive longer when detection is lost
        self.tracker = Sort(max_age=15, min_hits=3)  # More conservative tracking
        self.lidar_data = None
        self.depth_data = None

        # Track stable target ID
        self.tracked_id = None
        self.frames_without_detection = 0
        self.max_frames_without_detection = (
            10  # How long to keep a track without seeing it
        )

        # Position filtering
        self.position_filter = PositionFilter(window_size=7, min_confidence=3)
        self.distance_filter = AlphaBeta(alpha=0.25)  # tune α (0.15-0.30 works well)

        # Subscribers
        self.create_subscription(
            CompressedImage,
            "/camera/color/image_raw/compressed",
            self.image_callback,
            10,
        )
        self.create_subscription(LaserScan, "/scan", self.lidar_callback, 10)

        self.create_subscription(
            Image, "/camera/depth/image_raw", self.depth_callback, 10
        )

        # Publishers
        self.person_loc_pub = self.create_publisher(
            PoseStamped, "/see/person_location", 10
        )
        self.target_status_pub = self.create_publisher(Bool, "/see/target_in_frame", 10)
        self.vlm_action_pub = self.create_publisher(String, "/see/vlm_action", 10)

        self.raw_image_vis_pub = self.create_publisher(
            Image, "/see/person_detector/image_raw", 10
        )

        self.compressed_image_vis_pub = self.create_publisher(
            CompressedImage,
            "/see/person_detector/image_raw/compressed",
            10,
        )

        self.distance_publisher = self.create_publisher(
            Float32, "/see/target_distance", 10
        )
        self.heading_publisher = self.create_publisher(
            Float32, "/see/target_heading", 10
        )
        self.target_msg = Bool()
        self.target_msg.data = False

        # Camera intrinsics — pulls these from simulated camera
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.camera_info_received = False

        self.camera_info_sub = self.create_subscription(
            CameraInfo, "/camera/color/camera_info", self.camera_info_callback, 10
        )

        self.get_logger().info("PerceptionNode initialized")

    def _consume_vlm_result(self, candidate_ids: Sequence[int]) -> None:
        future = self._vlm_future
        if future is None or not future.done():
            return

        self._vlm_future = None
        try:
            decision = future.result()
        except (APIError, ValueError, RuntimeError) as exc:
            self.tracked_id = None
            self._selection_confidence = 0.0
            self.position_filter.reset()
            self.distance_filter.reset()
            self.vlm_action_pub.publish(
                String(
                    data=serialize_action_decision(
                        VLMActionDecision(
                            action=VLMAction.STOP,
                            person_id=None,
                            turn_degrees=None,
                            clarification_question=None,
                            match_confidence=0.0,
                            reason="VLM selection failed",
                        )
                    )
                )
            )
            self.get_logger().error(f"VLM target selection failed: {exc}")
            return

        selected_id = (
            decision.person_id
            if decision.action in (VLMAction.APPROACH, VLMAction.INSPECT)
            else None
        )
        publish_action = True
        if selected_id is not None and selected_id not in candidate_ids:
            self.get_logger().warn(
                f"VLM selected stale box ID {selected_id}; "
                "waiting for next query"
            )
            selected_id = None
            publish_action = False

        if selected_id != self.tracked_id:
            self.position_filter.reset()
            self.distance_filter.reset()
        self.tracked_id = selected_id
        self._selection_confidence = decision.match_confidence
        if publish_action:
            self.vlm_action_pub.publish(
                String(data=serialize_action_decision(decision))
            )
        if selected_id is not None:
            self.get_logger().info(
                f"VLM chose {decision.action.value} for box ID {selected_id} "
                f"with confidence {decision.match_confidence:.2f}: "
                f"{decision.reason}"
            )
        elif decision.action is VLMAction.STOP:
            self.get_logger().info(
                f"VLM chose STOP: {decision.reason}"
            )

    def _maybe_request_vlm(
        self, frame: np.ndarray, tracks: np.ndarray, candidate_ids: Sequence[int]
    ) -> None:
        if not candidate_ids or self._vlm_future is not None:
            return

        now = time.monotonic()
        if now - self._last_vlm_query_time < self.vlm_query_interval_sec:
            return

        annotated_frame = frame.copy()
        for x1, y1, x2, y2, track_id in tracks:
            box = tuple(map(int, (x1, y1, x2, y2)))
            box_id = int(track_id)
            cv2.rectangle(annotated_frame, box[:2], box[2:], (255, 180, 0), 2)
            cv2.putText(
                annotated_frame,
                f"ID:{box_id}",
                (box[0], max(20, box[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 180, 0),
                2,
            )

        self._vlm_future = self.vlm_executor.submit(
            self.vlm_selector.select_action,
            annotated_frame,
            self.target_description,
            tuple(candidate_ids),
            self.vlm_confidence_threshold,
        )
        self._last_vlm_query_time = now

    def destroy_node(self):
        self.vlm_executor.shutdown(wait=False, cancel_futures=True)
        return super().destroy_node()

    def lidar_callback(self, msg: LaserScan):
        self.lidar_data = msg

    def depth_callback(self, msg: Image):
        self.depth_data = msg

    def camera_info_callback(self, msg: CameraInfo):
        # Just once, at init
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]

        if not self.camera_info_received:
            self.get_logger().info(
                f"Camera intrinsics received: fx={self.fx:.2f}, fy={self.fy:.2f}, "
                f"cx={self.cx:.2f}, cy={self.cy:.2f}"
            )
            self.camera_info_received = True

    # ---------------------------------------------------------------
    # Manual replacements for cv_bridge.CvBridge() methods.
    # These avoid depending on cv_bridge's compiled Boost extension,
    # which ships as a prebuilt binary tied to a specific numpy ABI
    # and breaks whenever the active numpy major version doesn't match
    # whatever numpy was present when that binary was compiled.
    # All three operations below are plain OpenCV/numpy calls under
    # the hood anyway, so cv_bridge added no real functionality here.
    # ---------------------------------------------------------------
    def _imgmsg_to_cv2(self, msg: Image):
        """Equivalent to CvBridge().imgmsg_to_cv2(msg, 'bgr8')."""
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        return frame

    def _cv2_to_imgmsg(self, frame, encoding: str = "bgr8") -> Image:
        """Equivalent to CvBridge().cv2_to_imgmsg(frame)."""
        img_msg = Image()
        img_msg.height = frame.shape[0]
        img_msg.width = frame.shape[1]
        img_msg.encoding = encoding
        img_msg.is_bigendian = 0
        channels = frame.shape[2] if frame.ndim == 3 else 1
        img_msg.step = frame.shape[1] * channels
        # array.array('B', ...) rather than plain bytes: assigning raw
        # bytes directly to a generated message's uint8[] field can hit a
        # slow per-element Python-level validation path in rclpy/rosidl.
        # For a 640x480x3 (~920KB) payload this measured at ~1.5 SECONDS —
        # array.array hits a fast-path instead, avoiding that entirely.
        img_msg.data = array.array("B", frame.tobytes())
        return img_msg

    def _cv2_to_compressed_imgmsg(self, frame, format: str = "jpeg") -> CompressedImage:
        """Equivalent to CvBridge().cv2_to_compressed_imgmsg(frame)."""
        ext = ".jpg" if format == "jpeg" else f".{format}"
        success, encoded = cv2.imencode(ext, frame)
        if not success:
            raise RuntimeError("cv2.imencode failed while building CompressedImage")
        comp_msg = CompressedImage()
        comp_msg.format = format
        comp_msg.data = array.array("B", encoded.tobytes())
        return comp_msg

    def compute_heading(self, center):
        if self.fx is None or self.cx is None:
            self.get_logger().warn(
                "Camera info not yet received; skipping heading calc"
            )
            return float("nan")

        x_norm = (center[0] - self.cx) / self.fx
        theta_cam = -math.atan(x_norm)

        # transform from camera to lidar offset
        dx, dy = 0.072, 0.0
        x_c, y_c = math.cos(theta_cam), math.sin(theta_cam)
        theta_l = math.atan2(y_c - dy, x_c - dx)
        return theta_l

    def get_depth(self, x, y):
        if self.depth_data is None:
            return float("nan")

        # Reshape raw buffer into (height, width) float32 array
        depth_arr = np.frombuffer(self.depth_data.data, dtype=np.float32).reshape(
            self.depth_data.height, self.depth_data.width
        )

        if not (0 <= x < self.depth_data.width and 0 <= y < self.depth_data.height):
            self.get_logger().error(
                f"({x},{y}) out of bounds for {self.depth_data.width}x{self.depth_data.height}"
            )
            return float("nan")

        depth = float(depth_arr[y, x])  # note: row=y, col=x
        return depth

    def image_callback(self, msg: Image):
        # Process only every Nth frame to reduce CPU load; skipped frames
        # return early without republishing — downstream nodes just keep
        # using the last-received values until the next processed frame.
        self._frame_counter += 1
        if self._frame_counter % self.frame_skip != 0:
            return

        if not self.camera_info_received:
            self.get_logger().debug(
                "Waiting for camera_info before processing detections"
            )
            return

        t_start = time.time()

        # Convert image
        frame = self._imgmsg_to_cv2(msg)
        if frame is None:
            self.get_logger().warn("Failed to convert incoming image; skipping frame")
            return

        t_decode = time.time()

        # Run YOLO detection — classes=[person_class_idx] filters at the
        # model's own postprocessing/NMS stage, so results only ever
        # contain person detections (no need to filter again afterward).
        # imgsz is reduced from the 640 default for faster inference.
        results = self.detector(
            frame,
            imgsz=self.inference_imgsz,
            classes=[self.person_class_idx],
            verbose=False,
        )[0]

        t_inference = time.time()

        boxes = results.boxes.xyxy.cpu().numpy()  # (N,4)
        scores = results.boxes.conf.cpu().numpy().reshape(-1, 1)

        # Log detected persons
        #self.get_logger().info(f"Detected {len(boxes)} persons")

        if boxes.size:
            dets = np.hstack((boxes, scores)).astype(np.float64)
            tracks = self.tracker.update(dets)  # type: ignore[arg-type]
            self.frames_without_detection = 0  # Reset counter when we have detections
        else:
            tracks = np.empty((0, 5))
            self.frames_without_detection += 1

        # Check if we've lost the target for too long
        if self.frames_without_detection > self.max_frames_without_detection:
            self.tracked_id = None
            self.position_filter.reset()
            self.distance_filter.reset()

        candidate_ids = tuple(int(track[4]) for track in tracks)
        self._consume_vlm_result(candidate_ids)
        self._maybe_request_vlm(frame, tracks, candidate_ids)

        for x1, y1, x2, y2, track_id in tracks:
            box = tuple(map(int, (x1, y1, x2, y2)))
            box_id = int(track_id)
            selected = box_id == self.tracked_id
            color = (0, 0, 255) if selected else (255, 180, 0)
            cv2.rectangle(frame, box[:2], box[2:], color, 2)
            cv2.putText(
                frame,
                f"ID:{box_id}",
                (box[0], max(20, box[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        best = next(
            (
                track
                for track in tracks
                if self.tracked_id is not None
                and int(track[4]) == self.tracked_id
            ),
            None,
        )

        if best is not None and self.lidar_data is not None:
            x1, y1, x2, y2, track_id = best
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            # Draw visuals - centerpoint of bbox
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            #self.get_logger().info(f"BBox center: {center_x}, {center_y}")

            # Compute heading and distances.
            heading = self.compute_heading((center_x, center_y))
            distance = self.get_lidar_distance(heading)

            # Calculate position in robot frame
            if not math.isnan(distance):
                # smooth distance
                distance = self.distance_filter.update(distance + 0.1)

            else:
                # If distance is unknown, fallback #1 to visual depth
                depth = self.get_depth(center_x, center_y)
                if (not math.isinf(depth)) and (not math.isnan(depth)):
                    #self.get_logger().info(f"fallback to depth: {depth}")
                    distance = depth

                else:
                    # if both distance/depth unknown, fallback #2
                    fallback_distance = 0.5  # Default fallback distance in meters
                    # self.get_logger().warn(
                    #     "Using fallback distance for position calculation"
                    # )
                    distance = fallback_distance

            pos_x = distance * math.cos(heading)
            pos_y = distance * math.sin(heading)

            self.distance_publisher.publish(Float32(data=distance))
            self.heading_publisher.publish(Float32(data=heading))

            # Update position filter
            self.position_filter.update(pos_x, pos_y, heading, distance)

            # Get filtered position
            (
                filtered_x,
                filtered_y,
                filtered_heading,
                filtered_distance,
                has_confidence,
            ) = self.position_filter.get_filtered_position()

            cv2.circle(frame, (center_x, center_y), 5, (0, 255, 0), -1)

            # Create distance labels
            if math.isnan(filtered_distance):
                distance_text = "Distance: unknown"
            else:
                distance_text = f"Distance: {filtered_distance:.2f}m"

            # Create bearing label
            bearing_deg = math.degrees(filtered_heading)
            bearing_text = f"Bearing: {bearing_deg:.1f}°"

            # Show filtered position
            position_text = f"Position: ({filtered_x:.2f}, {filtered_y:.2f})"

            # Position labels to the right of the box
            text_x = x2 + 10  # 10 pixels to the right of box

            # Add measurements
            cv2.putText(
                frame,
                distance_text,
                (text_x, y1 + 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )  # type: ignore[call-overload]
            cv2.putText(
                frame,
                bearing_text,
                (text_x, y1 + 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )  # type: ignore[call-overload]
            cv2.putText(
                frame,
                position_text,
                (text_x, y1 + 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )  # type: ignore[call-overload]
            cv2.putText(
                frame,
                f'Confidence: {"High" if has_confidence else "Low"}',
                (text_x, y1 + 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )  # type: ignore[call-overload]

            # ------------- BUILD local pose -----------------
            t_before_tf = time.time()

            # PositionFilter can legitimately return NaN before it has
            # enough confident samples yet (e.g. right at startup). Passing
            # a NaN-based orientation into quaternion_from_euler produces a
            # degenerate rotation matrix — TF2's internal eigendecomposition
            # doesn't fail gracefully on that, it raises LinAlgError and
            # crashes the whole node. Skip pose-building/TF entirely until
            # we have real numbers; still report target_detected=True since
            # a person genuinely is in frame, just without a valid pose yet.
            if (
                math.isnan(filtered_x)
                or math.isnan(filtered_y)
                or math.isnan(filtered_heading)
            ):
                self.get_logger().debug(
                    "Filtered position still NaN (insufficient confident "
                    "samples yet) — skipping pose publish this frame"
                )
                t_after_tf = time.time()
                self.target_msg.data = True
            else:
                ps_local = PoseStamped()
                # Use zero/"latest available" time rather than the precise
                # current sim time. Per-frame processing (YOLO inference etc.)
                # takes long enough that by the time we reach this lookup, sim
                # time has advanced past what TF has buffered yet — requesting
                # an exact "now" causes "extrapolation into the future" errors.
                # Zero time tells TF2 to just use whatever it has most recently.
                ps_local.header.stamp = Time().to_msg()
                ps_local.header.frame_id = "base_link"
                ps_local.pose.position.x = filtered_x
                ps_local.pose.position.y = filtered_y
                ps_local.pose.position.z = 0.0
                qx, qy, qz, qw = quaternion_from_euler(0, 0, filtered_heading)
                ps_local.pose.orientation.x = qx
                ps_local.pose.orientation.y = qy
                ps_local.pose.orientation.z = qz
                ps_local.pose.orientation.w = qw

                try:
                    #self.get_logger().info("Waiting for transform …")

                    # one-shot transform, waits up to 0.2 s
                    ps_global = self.tf_buffer.transform(
                        ps_local,  # PoseStamped in base_link
                        "odom",  # target frame
                        timeout=Duration(nanoseconds=200000000),
                    )
                    #self.get_logger().info(
                    #    f"successfully transformed local {ps_local} to {ps_global}"
                    #)

                except TransformException as ex:
                    self.get_logger().warn(f"TF transform failed: {ex}")
                    ps_global = ps_local
                t_after_tf = time.time()
                self.person_loc_pub.publish(ps_global)

                self.target_msg.data = True
        else:
            self.target_msg.data = False

        # Publish status and visualization
        self.target_status_pub.publish(self.target_msg)
        t_before_encode = time.time()
        raw_out_msg = self._cv2_to_imgmsg(frame)
        t_after_raw_encode = time.time()
        compressed_out_msg = self._cv2_to_compressed_imgmsg(frame)
        t_after_compressed_encode = time.time()
        self.raw_image_vis_pub.publish(raw_out_msg)
        t_after_raw_publish = time.time()
        self.compressed_image_vis_pub.publish(compressed_out_msg)
        t_after_compressed_publish = time.time()

        t_end = time.time()
        if self.enable_timing_logs:
            # tf/encode checkpoints only exist on frames where a person was
            # actually tracked (they're set inside the `if best is not None`
            # block above) — fall back to t_inference so the breakdown still
            # makes sense on frames with no detection.
            t_before_tf_ = locals().get("t_before_tf", t_inference)
            t_after_tf_ = locals().get("t_after_tf", t_inference)
            self.get_logger().info(
                f"TIMING: decode={1000*(t_decode - t_start):.0f}ms "
                f"inference={1000*(t_inference - t_decode):.0f}ms "
                f"tracking/lidar={1000*(t_before_tf_ - t_inference):.0f}ms "
                f"tf={1000*(t_after_tf_ - t_before_tf_):.0f}ms "
                f"raw_encode={1000*(t_after_raw_encode - t_before_encode):.0f}ms "
                f"compressed_encode={1000*(t_after_compressed_encode - t_after_raw_encode):.0f}ms "
                f"raw_publish={1000*(t_after_raw_publish - t_after_compressed_encode):.0f}ms "
                f"compressed_publish={1000*(t_after_compressed_publish - t_after_raw_publish):.0f}ms "
                f"TOTAL={1000*(t_end - t_start):.0f}ms "
                f"(gap since previous callback ended: {1000*(t_start - getattr(self, '_last_callback_end', t_start)):.0f}ms)"
            )
        self._last_callback_end = time.time()

    def get_lidar_distance(self, angle):
        if self.lidar_data is None:
            # No LiDAR scan received yet
            return float("nan")
        try:
            # Convert to index (1 deg resolution, 0-360)
            theta = angle % (2 * math.pi)  # wrap into [0, 2π)
            idx = int(
                round(
                    (theta - self.lidar_data.angle_min)
                    / self.lidar_data.angle_increment
                )
            )
            idx = idx % len(self.lidar_data.ranges)
            # self.get_logger().info(
            #     f"Angle {math.degrees(angle):.1f}° -> theta {theta} -> {idx}"
            # )

            # Ensure index is in valid range
            if idx < 0 or idx >= len(self.lidar_data.ranges):
                self.get_logger().warn(
                    f"Invalid lidar index: {idx}, max: {len(self.lidar_data.ranges)-1}"
                )
                return float("nan")

            # Get a small window of range values around the angle
            start_idx = max(0, idx - 20)
            end_idx = min(len(self.lidar_data.ranges), idx + 20)
            rngs = self.lidar_data.ranges[start_idx:end_idx]
            # Filter out inf/nan values
            valid_ranges = [r for r in rngs if not math.isinf(r) and not math.isnan(r)]

            # Check if we have any valid ranges
            if not valid_ranges:
                self.get_logger().info(
                    f"No valid ranges at angle {math.degrees(angle):.1f}°"
                )
                self.get_logger().info(
                    f"fullscan looking for {start_idx} to {end_idx} : {', '.join(f'{r:.2f}' for r in self.lidar_data.ranges)}°"
                )
                return float("nan")

            # Return minimum valid range
            min_distance = min(valid_ranges)

            # Debug log the calculated distance
            self.get_logger().info(
                f"Lidar distance at {math.degrees(angle):.1f}°: {min_distance:.2f}m"
            )
            return min_distance
        except Exception as e:
            self.get_logger().error(f"Error calculating lidar distance: {str(e)}")
            return float("nan")


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
