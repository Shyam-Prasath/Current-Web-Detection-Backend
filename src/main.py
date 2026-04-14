import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows fix

if not cap.isOpened():
    print("❌ Camera NOT working")
    exit()

print("🔥 Camera + Face Detection Test Started (Press 'q' to quit)")

while True:
    ret, frame = cap.read()

    if not ret:
        print("❌ Frame capture failed")
        break

    # Convert to RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run face detection
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        print("FACE DETECTED ✅")
        cv2.putText(frame, "FACE DETECTED", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)
    else:
        print("NO FACE ❌")
        cv2.putText(frame, "NO FACE", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

    # Show frame
    cv2.imshow("Camera Test", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()