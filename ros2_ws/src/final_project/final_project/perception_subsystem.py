import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Empty
from sensor_msgs.msg import CompressedImage, LaserScan, Image, CameraInfo
from std_msgs.msg import Bool, Float32, Int64, String
from geometry_msgs.msg import PoseStamped
import cv2
import numpy as np
import array
import json
import math
import os
from ultralytics import YOLO
import torch
from .sort import Sort
from tf2_ros import Buffer, TransformListener
import tf2_geometry_msgs  # <- comes with tf2_ros package
from tf_transformations import quaternion_from_euler
from collections import deque
from tf2_ros import TransformException  # type: ignore[attr-defined]
import time
from dataclasses import dataclass
from typing import Optional, Sequence
from rclpy.time import Time
from openai import APIError
from .coverage_perception import CoveragePerception, map_qos
from .inspection import upper_body_cropped
from .transcribe_target import (
    DEFAULT_DEVICE, DEFAULT_SECONDS, DEFAULT_MODEL, MicrophoneTranscriber,
)
from .voice_listener import DEFAULT_WAKE_PHRASE, VoiceListener, command_was_cut_off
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

        self.declare_parameter("target_description", "")
        self.declare_parameter("vlm_model", "gpt-4o-mini")
        self.declare_parameter("vlm_confidence_threshold", 0.7)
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
        self._ready_since_ns = 0
        self._active_motion = None
        self._requested_candidate_ids = frozenset()
        self._last_vlm_query_time = 0.0
        self._selection_confidence = 0.0
        self._search_end_status = None
        self._unsearched_cells_at_stop = None
        self._last_empty_request = None
        self._manual_stop = False
        self._clarification_question = None
        self._voice_recording = False
        self._voice_ready = False
        self._transcriber = MicrophoneTranscriber(
            self.declare_parameter("clarification_mic_device", DEFAULT_DEVICE).value,
            self.declare_parameter("clarification_record_seconds", DEFAULT_SECONDS).value,
            self.declare_parameter("clarification_whisper_model", DEFAULT_MODEL).value,
        )
        self._voice = VoiceListener(
            self._transcriber, self.declare_parameter("wake_phrase", DEFAULT_WAKE_PHRASE).value
        )
        self.clarification_pub = self.create_publisher(
            String, "/see/clarification_prompt", map_qos()
        )
        self.create_subscription(String, "/think/explore_status", self._explore_status_cb, map_qos())
        self.create_subscription(Int64, "/think/decision_ready_since", self._decision_ready_cb, 1)
        self.create_subscription(String, "/think/motion_result", self._motion_result_cb, 10)
        self.create_subscription(String, "/think/ctrl_cmd", self._clarification_control_cb, 10)
        self.create_timer(
            0.1, self._consume_voice_events, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.coverage = None
        if self.declare_parameter("explore_enabled", False).value:
            self.coverage = CoveragePerception(
                self,
                self.declare_parameter("explore_view_range", 3.0).value,
                math.radians(self.declare_parameter("explore_fov_degrees", 60.0).value),
                self.declare_parameter("explore_base_frame", "base_footprint").value,
                self.declare_parameter("explore_camera_frame", "camera_link").value,
            )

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
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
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
        if self._voice.wake_phrase:
            self._voice.start()

    def _explore_status_cb(self, msg: String):
        try:
            report = json.loads(msg.data)
            status = report["status"]
        except (ValueError, KeyError, TypeError):
            return
        self._search_end_status = status if status in ("complete", "no_safe_viewpoint") else None
        self._unsearched_cells_at_stop = report.get("unsearched_cells")
        if status in ("goal_canceled", "interrupted", "map_changed"):
            self._last_empty_request = None

    def _cancel_vlm_request(self):
        if self._vlm_future is not None:
            self._vlm_future.cancel()
            self._vlm_future = None
            self._last_empty_request = None

    def _decision_ready_cb(self, msg: Int64):
        if msg.data != self._ready_since_ns:
            self._cancel_vlm_request()
            self._ready_since_ns = msg.data

    def _motion_result_cb(self, msg: String):
        try:
            result = json.loads(msg.data)
            motion_id, status = result["motion_id"], result["status"]
        except (ValueError, KeyError, TypeError):
            return
        if self._active_motion is None or self._active_motion != motion_id:
            return
        self._active_motion = None
        self._ready_since_ns = 0
        self._last_empty_request = None
        self._last_vlm_query_time = 0.0
        if status == "arrived":
            self._finish_target_session("Search successful. Found the target and reached the approach distance.")
        elif status == "failed":
            self._finish_target_session(result.get("reason") or "Could not complete the motion.")
        else:
            self._clear_tracking()

    def _clarification_control_cb(self, msg: String):
        if msg.data in ("stop", "follow", "explore"):
            self._cancel_vlm_request()
            self._ready_since_ns = 0
        if msg.data == "stop":
            self._manual_stop = True
            self._clarification_question = None
            self._voice_recording = False
            self._voice.cancel()
            self.clarification_pub.publish(String())
        elif msg.data in ("follow", "explore"):
            self._manual_stop = False
            self._last_empty_request = None
            if self._clarification_question is None and self._voice_recording:
                self._voice.cancel()
                self._voice_recording = False
        elif msg.data == "retry_clarification" and self._clarification_question:
            self._start_clarification_recording()

    def _start_clarification_recording(self):
        if self._voice_recording:
            return
        self._voice_recording = True
        question = self._clarification_question
        self.get_logger().info(f"Clarification question: {question}")
        self.clarification_pub.publish(String(data=f"{question} Preparing microphone…"))
        self._voice.request_reply()

    def _consume_voice_events(self):
        while True:
            try:
                event = self._voice.events.get_nowait()
            except Empty:
                return
            if event.token == self._voice.token:
                self._handle_voice_event(event)

    def _handle_voice_event(self, event):
        question = self._clarification_question
        seconds = self._transcriber.seconds
        if event.kind == "ready":
            if self._voice.wake_phrase and not self._voice_ready:
                self._voice_ready = True
                self.clarification_pub.publish(
                    String(data=f'Listening for "{self._voice.wake_phrase}".')
                )
        elif event.kind == "wake" and question is None:
            self._voice_recording = True
            self._cancel_vlm_request()
            self._active_motion = None
            self._ready_since_ns = 0
            decision = VLMActionDecision(
                action=VLMAction.STOP, person_id=None, clarification_question=None,
                match_confidence=0.0, reason="Waiting for a new spoken target description",
            )
            self.vlm_action_pub.publish(String(data=serialize_action_decision(decision)))
            self._clear_tracking()
            self.clarification_pub.publish(
                String(data=f"Speak your new target description now ({seconds:g} seconds).")
            )
        elif event.kind == "reply_listening" and question:
            self.clarification_pub.publish(String(data=f"{question} Speak now ({seconds:g} seconds)."))
        elif event.kind in ("error", "reply_error", "command_error"):
            self.get_logger().error(f"Voice input failed: {event.text}")
            self._voice_recording = False
            if event.kind == "error":
                self._voice_ready = False
            if question:
                retry = f"{question} Press r to retry."
            elif event.kind == "command_error":
                retry = f'Say "{self._voice.wake_phrase}" to retry.'
            else:
                retry = "Check the input device."
            self.clarification_pub.publish(String(data=f"Microphone error: {event.text}. {retry}"))
        elif event.kind == "reply" and question:
            self._voice_recording = False
            if not event.text:
                self.clarification_pub.publish(
                    String(data=f"{question} No speech heard. Press r to retry.")
                )
                return
            self._apply_spoken_description(
                f"{self.target_description}\nClarification: {question} User replied: {event.text}",
                event.text,
            )
            self._voice.cancel()
        elif event.kind == "command" and question is None:
            self._voice_recording = False
            if command_was_cut_off(event.text):
                self.clarification_pub.publish(String(data=(
                    f'Command cut off. Say "{self._voice.wake_phrase}" again, '
                    'then give a short description after the prompt.'
                )))
            elif event.text.strip():
                self._apply_spoken_description(event.text, event.text)
            else:
                self.clarification_pub.publish(
                    String(data=f'No command heard. Say "{self._voice.wake_phrase}" to retry.')
                )

    def _clear_tracking(self):
        self.tracked_id = None
        self._selection_confidence = 0.0
        self.position_filter.reset()
        self.distance_filter.reset()
        self.target_status_pub.publish(Bool(data=False))

    def _apply_spoken_description(self, description, transcript):
        self._ready_since_ns = 0
        self.vlm_action_pub.publish(String(data=serialize_action_decision(
            VLMActionDecision(VLMAction.STOP, None, None, 0.0, "Received spoken description")
        )))
        self.target_description = description
        self._clarification_question = None
        self._last_empty_request = None
        self._last_vlm_query_time = 0.0
        self._search_end_status = None
        self._clear_tracking()
        if self.coverage:
            self.coverage.restart_search()
        self.clarification_pub.publish(String(data=f"Heard: {transcript}"))
        self.get_logger().info(f"Heard: {transcript}")

    def _report_no_match(self):
        if self.coverage is None:
            message = "No match found in the current camera view."
        elif self._search_end_status == "no_safe_viewpoint":
            message = "No match found in the viewpoints I could search."
            remaining = self._unsearched_cells_at_stop
            if type(remaining) is int and remaining > 0:
                message += f" {remaining} map cells are still unseen."
        else:
            message = "I finished searching the room and found no match."
        self._finish_target_session(message)

    def _finish_target_session(self, message):
        self.target_description = ""
        self._clear_tracking()
        if self._voice.wake_phrase:
            message += f' Listening for "{self._voice.wake_phrase}".'
        self.clarification_pub.publish(String(data=message))
        self.get_logger().info(message)

    def _consume_vlm_result(self, candidate_ids: Sequence[int]) -> None:
        future = self._vlm_future
        if future is None or not future.done():
            return

        self._vlm_future = None
        if self._manual_stop:
            return
        try:
            decision = future.result()
        except (APIError, ValueError, RuntimeError) as exc:
            self._last_empty_request = None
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
        search_exhausted = False
        summary = self.coverage.current_summary() if self.coverage else None
        if decision.action is VLMAction.EXPLORE_ROOM:
            publish_action = bool(
                summary and summary["unsearched_cells"] and not self._search_end_status
            )
            if not publish_action:
                self._last_empty_request = None
        elif decision.action is VLMAction.ASK_CLARIFICATION:
            if any(person_id not in candidate_ids for person_id in decision.matching_ids):
                return
        elif decision.action is VLMAction.STOP:
            search_exhausted = self.coverage is None or bool(self._search_end_status) or (
                summary is not None and summary["unsearched_cells"] == 0
            )
            if search_exhausted and set(candidate_ids) - self._requested_candidate_ids:
                return
            if not search_exhausted and (not candidate_ids or summary is not None):
                return
        if selected_id is not None and selected_id not in candidate_ids:
            self.get_logger().debug(
                f"VLM selected stale box ID {selected_id}; "
                "waiting for next query"
            )
            selected_id = None
            publish_action = False
            self._last_vlm_query_time = 0.0

        if selected_id != self.tracked_id:
            self.position_filter.reset()
            self.distance_filter.reset()
        self.tracked_id = selected_id
        self._selection_confidence = decision.match_confidence
        if publish_action:
            motion_id = None
            if decision.action in (VLMAction.APPROACH, VLMAction.INSPECT, VLMAction.EXPLORE_ROOM):
                motion_id = time.monotonic_ns()
                self._active_motion = motion_id
            self.vlm_action_pub.publish(
                String(data=serialize_action_decision(decision, motion_id))
            )
        if decision.action is VLMAction.ASK_CLARIFICATION:
            self._clarification_question = decision.clarification_question
            self._start_clarification_recording()
        elif selected_id is not None:
            detail = ""
            if decision.action is VLMAction.INSPECT:
                direction = "back up for framing, " if decision.retreat_for_framing else ""
                detail = f"({direction}stand-off {decision.inspection_distance_m:.2f} m) "
            self.get_logger().info(
                f"VLM chose {decision.action.value} for box ID {selected_id} "
                f"{detail}with confidence {decision.match_confidence:.2f}: "
                f"{decision.reason}"
            )
        elif decision.action is VLMAction.STOP and publish_action:
            if search_exhausted:
                self._report_no_match()
            else:
                self.get_logger().info(f"VLM chose STOP: {decision.reason}")

    def _maybe_request_vlm(
        self, frame: np.ndarray, tracks: np.ndarray, candidate_ids: Sequence[int]
    ) -> None:
        if (not self.target_description.strip() or self._manual_stop or self._vlm_future is not None
                or self._active_motion is not None
                or self._clarification_question is not None or self._voice_recording):
            return
        coverage = self.coverage.current_summary() if self.coverage else None
        if not candidate_ids and self.coverage and coverage is None and not self._search_end_status:
            return
        empty_context = (bool(coverage and coverage["unsearched_cells"]), self._search_end_status)
        if candidate_ids:
            self._last_empty_request = None
        elif empty_context == self._last_empty_request:
            return

        now = time.monotonic()
        if now - self._last_vlm_query_time < self.vlm_query_interval_sec:
            return

        annotated_frame = frame.copy()
        candidate_distances = {}
        cropped_ids = []
        for x1, y1, x2, y2, track_id in tracks:
            box = tuple(map(int, (x1, y1, x2, y2)))
            box_id = int(track_id)
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            cropped = upper_body_cropped(y1, y2, frame.shape[0])
            if cropped:
                cropped_ids.append(box_id)
            distance = self.get_depth(*map(int, center)) if cropped else float("nan")
            if not math.isfinite(distance):
                distance = self.get_lidar_distance(self.compute_heading(center), log=False)
            if math.isfinite(distance) and distance > 0:
                candidate_distances[box_id] = round(distance, 2)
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
            coverage,
            bool(self._search_end_status),
            candidate_distances,
            tuple(cropped_ids),
        )
        self._requested_candidate_ids = frozenset(candidate_ids)
        if not candidate_ids:
            self._last_empty_request = empty_context
        self._last_vlm_query_time = now

    def destroy_node(self):
        self._voice.close()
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
        image = self.depth_data
        if image is None or not (0 <= x < image.width and 0 <= y < image.height):
            return float("nan")
        encoding = {"32FC1": ("f4", 1.0), "16UC1": ("u2", 0.001)}.get(image.encoding)
        if encoding is None:
            return float("nan")
        code, scale = encoding
        dtype = np.dtype((">" if image.is_bigendian else "<") + code)
        if image.step < image.width * dtype.itemsize or len(image.data) < image.step * image.height:
            return float("nan")
        depths = np.ndarray(
            (image.height, image.width), dtype=dtype, buffer=image.data,
            strides=(image.step, dtype.itemsize),
        )
        patch = depths[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if valid.size < (patch.size + 1) // 2:
            return float("nan")
        return float(np.median(valid)) * scale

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

        if self.coverage is not None:
            self.coverage.observe(msg.header.stamp)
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

        dets = np.hstack((boxes, scores)).astype(np.float64)
        tracks = self.tracker.update(dets)  # type: ignore[arg-type]
        if boxes.size:
            self.frames_without_detection = 0  # Reset counter when we have detections
        else:
            self.frames_without_detection += 1

        # Check if we've lost the target for too long
        if (self._active_motion is None
                and self.frames_without_detection > self.max_frames_without_detection):
            self.tracked_id = None
            self.position_filter.reset()
            self.distance_filter.reset()

        candidate_ids = tuple(int(track[4]) for track in tracks)
        frame_ns = Time.from_msg(msg.header.stamp).nanoseconds
        if self._ready_since_ns and frame_ns >= self._ready_since_ns and self._active_motion is None:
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

        if best is not None:
            x1, y1, x2, y2, track_id = best
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            # Draw visuals - centerpoint of bbox
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            #self.get_logger().info(f"BBox center: {center_x}, {center_y}")

            # Compute heading and distances.
            heading = self.compute_heading((center_x, center_y))
            distance = self.get_lidar_distance(heading)
            if upper_body_cropped(y1, y2, frame.shape[0]):
                depth = self.get_depth(center_x, center_y)
                if math.isfinite(depth):
                    distance = min(depth, distance) if math.isfinite(distance) else depth

            # Calculate position in robot frame
            if math.isfinite(distance) and distance > 0:
                # smooth distance
                distance = self.distance_filter.update(distance + 0.1)

            else:
                # If distance is unknown, fallback #1 to visual depth
                depth = self.get_depth(center_x, center_y)
                if math.isfinite(depth) and depth > 0:
                    #self.get_logger().info(f"fallback to depth: {depth}")
                    distance = depth

                else:
                    distance = float("nan")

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
                    )
                    #self.get_logger().info(
                    #    f"successfully transformed local {ps_local} to {ps_global}"
                    #)

                except TransformException as ex:
                    self.get_logger().debug(f"TF transform failed: {ex}")
                    ps_global = ps_local
                t_after_tf = time.time()
                self.person_loc_pub.publish(ps_global)

                self.target_msg.data = True
        else:
            self.target_msg.data = False

        # Publish status and visualization
        self.target_status_pub.publish(self.target_msg)
        t_before_encode = time.time()
        raw_out_msg = (
            self._cv2_to_imgmsg(frame)
            if self.raw_image_vis_pub.get_subscription_count() else None
        )
        t_after_raw_encode = time.time()
        compressed_out_msg = (
            self._cv2_to_compressed_imgmsg(frame)
            if self.compressed_image_vis_pub.get_subscription_count() else None
        )
        t_after_compressed_encode = time.time()
        if raw_out_msg is not None:
            self.raw_image_vis_pub.publish(raw_out_msg)
        t_after_raw_publish = time.time()
        if compressed_out_msg is not None:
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

    def get_lidar_distance(self, angle, *, log=True):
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
            valid_ranges = [
                r for r in rngs
                if math.isfinite(r) and self.lidar_data.range_min <= r <= self.lidar_data.range_max
            ]
            if not valid_ranges:
                return float("nan")

            min_distance = min(valid_ranges)
            if log:
                self.get_logger().debug(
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
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
