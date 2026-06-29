import cv2

from vision.constants import LEFT_EYE, RIGHT_EYE


class EyeTracker:

    def draw_eyes(self, frame, landmarks):

        h, w, _ = frame.shape

        for idx in LEFT_EYE + RIGHT_EYE:

            point = landmarks.landmark[idx]

            x = int(point.x * w)
            y = int(point.y * h)

            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        return frame