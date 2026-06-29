#!/usr/bin/env python3

import numpy as np
import cv2
from requests import options
import rclpy
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from importlib import import_module

from rclpy.node import Node
from sensor_msgs.msg import Image

drawing_utils = import_module("mediapipe.tasks.python.vision.drawing_utils")
drawing_styles = import_module("mediapipe.tasks.python.vision.drawing_styles")
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
ObjectDetector = mp.tasks.vision.ObjectDetector
ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode


# Return numpy array version of Landmark type object (in World Coordinates)
# IN: 1 Landmark() object
# OUT: 1 numpy array representing [x, y, z]
def lm2np(landmark):
    return np.array([landmark.x, landmark.y, landmark.z])


# Helper function to convert ROS Image message to OpenCV image for processing
def img2cv2(msg):
    img = np.frombuffer(msg.data, dtype=np.uint8)
    img = img.reshape(msg.height, msg.width, 3)

    if msg.encoding == "rgb8":
        img = img[:, :, ::-1]

    return img


MARGIN = 10  # pixels
ROW_SIZE = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
TEXT_COLOR = (255, 0, 0)  # red


def visualize(image, detection_result) -> np.ndarray:
    """Draws bounding boxes on the input image and return it.
    Args:
      image: The input RGB image.
      detection_result: The list of all "Detection" entities to be visualize.
    Returns:
      Image with bounding boxes.
    """
    for detection in detection_result.detections:
        # Draw bounding_box
        bbox = detection.bounding_box
        start_point = bbox.origin_x, bbox.origin_y
        end_point = bbox.origin_x + bbox.width, bbox.origin_y + bbox.height
        cv2.rectangle(image, start_point, end_point, TEXT_COLOR, 3)

        # Draw label and score
        category = detection.categories[0]
        category_name = category.category_name
        probability = round(category.score, 2)
        result_text = category_name + " (" + str(probability) + ")"
        text_location = (MARGIN + bbox.origin_x, MARGIN + ROW_SIZE + bbox.origin_y)
        cv2.putText(
            image,
            result_text,
            text_location,
            cv2.FONT_HERSHEY_PLAIN,
            FONT_SIZE,
            TEXT_COLOR,
            FONT_THICKNESS,
        )

    return image


class HumanDetect(Node):

    def __init__(self):

        super().__init__("human_detect_node")

        self.camera_sub = self.create_subscription(
            Image, "camera/image_raw", self.camera_callback, 10
        )
        cv2.namedWindow("MediaPipe", cv2.WINDOW_NORMAL)

        self.poselm_model_path = "/home/tianpeng/Grace/pose_landmarker_lite.task"
        self.objdetect_model_path = "/home/tianpeng/Grace/efficientdet_lite0.tflite"
        self.pose_landmarker_result = None

        # Initialize Pose Landmarking tool
        self.poselm_options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.poselm_model_path),
            running_mode=VisionRunningMode.IMAGE,
            num_poses=5,
            output_segmentation_masks=True,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
        self.pose_connection_style = drawing_utils.DrawingSpec(
            color=(0, 255, 0), thickness=2
        )
        self.landmarker = PoseLandmarker.create_from_options(self.poselm_options)

        # Init Object Detection Tool
        self.objdetect_options = ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=self.objdetect_model_path),
            max_results=5,
            category_allowlist=["person"],
            running_mode=VisionRunningMode.IMAGE,
        )
        self.detector = ObjectDetector.create_from_options(self.objdetect_options)

        self.get_logger().info("Turtlebot3 Human Detector Node Initialized")

    # Annotate camera frame with the pose points
    def draw_landmarks_on_image(self, rgb_image, detection_result):
        pose_landmarks_list = detection_result.pose_landmarks
        annotated_image = np.copy(rgb_image)

        for pose_landmarks in pose_landmarks_list:
            drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=pose_landmarks,
                connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
                landmark_drawing_spec=self.pose_landmark_style,
                connection_drawing_spec=self.pose_connection_style,
            )

        return annotated_image

    def camera_callback(self, msg):
        frame = img2cv2(msg)

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        self.pose_landmarker_result = self.landmarker.detect(mp_image)
        self.objdetect_result = self.detector.detect(mp_image)

        if self.pose_landmarker_result.pose_landmarks:
            # Annotate detected poses/limbs/etc. onto frame
            self.annotated_image = self.draw_landmarks_on_image(
                mp_image.numpy_view(), self.pose_landmarker_result
            )

            print("Human detected")
            pose_points = self.pose_landmarker_result.pose_world_landmarks[0]

            shoulderL = lm2np(pose_points[11])
            shoulderR = lm2np(pose_points[12])

            # FACING SCORE - yaw score, see face
            # TODO:
            # - see if "likelihood of the pose point being visible" or smthing
            # property can help ignore the data pt altogether if it is unlikely
            # to be in frame
            # - adapt scoring system based on how much of the body is in frame

            # Yaw
            yaw_score = abs(shoulderR[0] - shoulderL[0]) / (
                abs(shoulderR[0] - shoulderL[0]) + abs(shoulderR[2] - shoulderL[2])
            )
            print("Yaw: ", yaw_score)
            print("Obj Detect:", self.objdetect_result)

        elif self.objdetect_result.detections:
            # TODO: probability score of 0.7+ works for partial humans!
            self.annotated_image = visualize(
                np.copy(mp_image.numpy_view()), self.objdetect_result
            )

        else:
            print("No human detected.")

        cv2.imshow("MediaPipe", cv2.cvtColor(self.annotated_image, cv2.COLOR_RGB2BGR))

        # Exit mechanism for camera view/image display
        if cv2.waitKey(1) & 0xFF == ord("q"):
            cv2.destroyWindow("MediaPipe")


def main():

    rclpy.init()
    node = HumanDetect()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # On CTRL-C, stop bot first befor exiting
        node.get_logger().info("Stopping Turtlebot.")

    finally:
        cv2.destroyWindow("MediaPipe")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
