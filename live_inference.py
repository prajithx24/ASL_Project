"""Optional desktop webcam preview. Press Q to quit."""

from pathlib import Path
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

from training_pipeline import LETTERS, features

ROOT = Path(__file__).parent
model_path = ROOT / "models" / "asl_static_letters.joblib"
if not model_path.exists():
    raise SystemExit("Model missing. Follow README to download data and run training_pipeline.py first.")

model = joblib.load(model_path)
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / "public/models/hand_landmarker.task")),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
)
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Could not open the webcam.")

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(image, int(time.monotonic() * 1000))
            if result.hand_landmarks:
                points = result.hand_landmarks[0]
                vector = np.array([[p.x, p.y, p.z] for p in points])
                probabilities = model.predict_proba(features(vector))[0]
                index = int(np.argmax(probabilities))
                label = f"{LETTERS[index]} ({probabilities[index]:.0%})"
                cv2.putText(frame, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (80, 245, 170), 2)
            cv2.imshow("ASL Studio - static fingerspelling", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    camera.release()
    cv2.destroyAllWindows()
