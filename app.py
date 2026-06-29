import cv2

from vision.face_mesh import FaceMeshDetector
from vision.eye_tracker import EyeTracker

cap = cv2.VideoCapture(0)

mesh = FaceMeshDetector()
eyes = EyeTracker()

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    results = mesh.process(frame)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            frame = eyes.draw_eyes(frame, face_landmarks)

    cv2.imshow("VisionRead", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()