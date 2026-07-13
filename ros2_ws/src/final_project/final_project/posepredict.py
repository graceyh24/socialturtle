from ultralytics import YOLO
import numpy as np
import cv2
from importlib import import_module

# Load a model
model = YOLO("yolo26n-pose.pt")  # load an official model


# Predict with the model
result = model(
    0,
    save=False,
    show=True,
    conf=0.6,
    max_det=5,
    classes=[0],
    stream=True,
)

# Access the results
for resultobj in result:
    boxes = resultobj.boxes  # Boxes object for bounding box outputs
    keypoints = resultobj.keypoints  # Keypoints object for pose outputs
    probs = resultobj.probs  # Probs object for classification outputs
    print(f"Boxes: {boxes}, keypoints: {keypoints}")

    # FACING SCORE - yaw score, see face
    # TODO: adapt scoring system based on how much of the body is in frame
    if len(boxes.data) == 0:  # or not resultobj.keypoints:
        print("No human detected")
    else:
        print("Human detected")
        shoulderL = keypoints.xy[0][5]
        shoulderR = keypoints.xy[0][6]

        # Yaw
        """
        yaw_score = abs(shoulderR[0] - shoulderL[0]) / (
            abs(shoulderR[0] - shoulderL[0]) + abs(shoulderR[2] - shoulderL[2])
        )
        print("Yaw: ", yaw_score)"""

cv2.destroyAllWindows()
