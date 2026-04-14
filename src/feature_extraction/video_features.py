import cv2
import numpy as np
import mediapipe as mp
import asyncio
import base64

from src.feature_extraction.device_detector import DeviceDetector
from src.feature_extraction.audio_detector import AudioDetector

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(landmarks, eye_indices):
    p1 = np.array([landmarks[eye_indices[1]].x, landmarks[eye_indices[1]].y])
    p2 = np.array([landmarks[eye_indices[5]].x, landmarks[eye_indices[5]].y])
    p3 = np.array([landmarks[eye_indices[2]].x, landmarks[eye_indices[2]].y])
    p4 = np.array([landmarks[eye_indices[4]].x, landmarks[eye_indices[4]].y])
    p5 = np.array([landmarks[eye_indices[0]].x, landmarks[eye_indices[0]].y])
    p6 = np.array([landmarks[eye_indices[3]].x, landmarks[eye_indices[3]].y])

    vertical = np.linalg.norm(p1 - p2) + np.linalg.norm(p3 - p4)
    horizontal = np.linalg.norm(p5 - p6)

    if horizontal == 0:
        return 0

    return vertical / (2.0 * horizontal)

async def run_head_pose_stream():

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    device_detector = DeviceDetector()
    audio_detector = AudioDetector()

    print("🔥 Backend camera stream started")

    while True:

        ret, frame = cap.read()

        if not ret:
            await asyncio.sleep(0.1)
            continue

        # Mirror image (like webcam)
        frame = cv2.flip(frame, 1)

        # Convert for mediapipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        # Default values
        face_detected = 0
        blink_rate = 0.0
        head_movement_rate = 0.0

        if results.multi_face_landmarks:

            face_detected = 1

            for face_landmarks in results.multi_face_landmarks:

                # Draw mesh (important for frontend video)
                mp_drawing.draw_landmarks(
                    frame,
                    face_landmarks,
                    mp_face_mesh.FACEMESH_TESSELATION
                )

                landmarks = face_landmarks.landmark

                # EAR
                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
                avg_ear = (left_ear + right_ear) / 2.0

                blink_rate = max(avg_ear, 0.15)

                # Simulated movement
                head_movement_rate = 0.3

        devices = device_detector.detect(frame)
        device_flag = 1 if len(devices) > 0 else 0

        voice_flag, _ = audio_detector.detect_external_voice()

        metrics = {
            "blink_rate": round(blink_rate, 3),
            "head_movement_rate": round(head_movement_rate, 3),
            "face_absence_ratio": 0 if face_detected else 1,
            "multi_face_rate": 0,
            "device_rate": device_flag,
            "voice_rate": voice_flag
        }

        score = (
            metrics["blink_rate"] +
            metrics["head_movement_rate"] +
            metrics["face_absence_ratio"]
        )

        if score > 0.7:
            risk = "HIGH RISK"
        elif score > 0.4:
            risk = "MEDIUM RISK"
        else:
            risk = "LOW RISK"

        _, buffer = cv2.imencode(".jpg", frame)
        frame_base64 = base64.b64encode(buffer).decode("utf-8")

        yield {
            "metrics": metrics,
            "risk_level": risk,
            "face_detected": face_detected,
            "frame": frame_base64   # 🔥 THIS IS THE IMPORTANT PART
        }

        await asyncio.sleep(0.03)