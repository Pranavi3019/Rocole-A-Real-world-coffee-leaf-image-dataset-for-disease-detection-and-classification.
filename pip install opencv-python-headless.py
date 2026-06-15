import cv2
import numpy as np
import os
import random
from collections import deque
from google.colab.patches import cv2_imshow

# -------- Upload Video --------
from google.colab import files
uploaded = files.upload()

# Get uploaded filename
video_path = list(uploaded.keys())[0]

# -------- Main Function --------
def print_results(video_path):
    
    if not os.path.exists('output'):
        os.mkdir('output')

    print("[INFO] Processing video...")

    Q = deque(maxlen=128)
    vs = cv2.VideoCapture(video_path)

    writer = None
    (W, H) = (None, None)

    while True:
        grabbed, frame = vs.read()

        if not grabbed:
            break

        if W is None or H is None:
            (H, W) = frame.shape[:2]

        output = frame.copy()

        # -------- Dummy Prediction --------
        pred = random.random()
        Q.append(pred)

        # Smooth prediction
        results = sum(Q) / len(Q)

        if results > 0.5:
            label = "Violence"
            color = (0, 0, 255)   # Red
        else:
            label = "Non-Violence"
            color = (0, 255, 0)   # Green

        # -------- Display Label --------
        cv2.putText(output, label, (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, color, 2)

        # -------- Save Output Video --------
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(
                "output/output.avi", fourcc, 20, (W, H), True
            )

        writer.write(output)

        # Show frame in Colab
        cv2_imshow(output)

    print("[INFO] Done processing")

    writer.release()
    vs.release()

# -------- Run --------
print_results(video_path)

# -------- Download Output --------
from google.colab import files
files.download('output/output.avi')