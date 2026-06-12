import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from importlib import import_module
drawing_utils = import_module(
    "mediapipe.tasks.python.vision.drawing_utils"
)
drawing_styles = import_module(
    "mediapipe.tasks.python.vision.drawing_styles"
)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
model_path = '/home/tianpeng/Grace/pose_landmarker_lite.task'
frame_index = 0
latest_result = None

# Create a pose landmarker instance with the live stream mode:
def print_result(result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    latest_result = result
    #print('pose landmarker result: {}'.format(result))
    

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
        connection_drawing_spec=pose_connection_style)

  return annotated_image, True



# Startup videocam live feed
cam = cv2.VideoCapture(0)
fps = cam.get(cv2.CAP_PROP_FPS)
if fps <= 0:
  fps = 30
  
# Initialize Pose Landmarking tool
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    output_segmentation_masks=True,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    result_callback=print_result)

with PoseLandmarker.create_from_options(options) as landmarker:
  while cam.isOpened():
      success, frame = cam.read()

      if not success:
        raise ValueError("Video camera feed failed to read")   

      # need fps and timestamp for landmarking tool to work properly
      frame_index += 1
      frame_timestamp = int(frame_index * 1000 / fps)
      
      image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
      mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
      landmarker.detect_async(mp_image, frame_timestamp)
      # Annotate detected poses/limbs/etc. onto video feed
      annotated_image, human_detected = draw_landmarks_on_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), latest_result)
      cv2.imshow("Annotated", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))



      #
      print("Human detected: ", human_detected == True)

      if cv2.waitKey(1) & 0xFF == ord("q"):
          break

cam.release()
cv2.destroyAllWindows()