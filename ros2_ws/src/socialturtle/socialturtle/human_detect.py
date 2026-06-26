import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from importlib import import_module

# TODO: ADAPT THIS TASK FOR IMAGE NOT VIDEO!!

drawing_utils = import_module("mediapipe.tasks.python.vision.drawing_utils")
drawing_styles = import_module("mediapipe.tasks.python.vision.drawing_styles")

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
model_path = "/home/tianpeng/Grace/pose_landmarker_lite.task"
frame_index = 0
latest_result = None


# Keep track of frame-by-frame pose results
def update_result(
    result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int
):
    global latest_result
    latest_result = result
    # print('pose landmarker result: {}'.format(result))


# Annotate video feedback with the pose points
def draw_landmarks_on_image(rgb_image, detection_result):
    if detection_result is None or not detection_result.pose_landmarks:
        return rgb_image, False

    pose_landmarks_list = detection_result.pose_landmarks

    annotated_image = np.copy(rgb_image)

    pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
    pose_connection_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)

    for pose_landmarks in pose_landmarks_list:
        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=pose_landmark_style,
            connection_drawing_spec=pose_connection_style,
        )

    return annotated_image, True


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


def human_detect(msg):
    frame = img2cv2(msg)
    # Initialize Pose Landmarking tool
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.LIVE_STREAM,
        output_segmentation_masks=True,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=update_result,
    )

    with PoseLandmarker.create_from_options(options) as landmarker:
        # need frame timestamp for landmarking tool to work properly
        frame_timestamp = msg.header.stamp.sec

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        landmarker.detect_async(mp_image, frame_timestamp)
        # Annotate detected poses/limbs/etc. onto video feed
        annotated_image, human_detected = draw_landmarks_on_image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), latest_result
        )
        cv2.imshow("Annotated", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

        # FACING SCORE - yaw score, see face
        # TODO: adapt scoring system based on how much of the body is in frame
        if latest_result is None or not latest_result.pose_landmarks:
            print("No human detected")
        else:
            print("Human detected")
            pose_points = latest_result.pose_world_landmarks[0]

            shoulderL = lm2np(pose_points[11])
            shoulderR = lm2np(pose_points[12])

            # Yaw
            yaw_score = abs(shoulderR[0] - shoulderL[0]) / (
                abs(shoulderR[0] - shoulderL[0]) + abs(shoulderR[2] - shoulderL[2])
            )
            print("Yaw: ", yaw_score)

        cv2.waitKey(1)


# cv2.destroyAllWindows()
