import sys
import time

import cv2

import config
from detector import ObjectDetector
from visualizer import draw_detections, draw_status


def open_camera(index):
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Cannot open webcam {index}. Check camera permissions, "
            "close other apps using it, or change CAMERA_INDEX in config.py."
        )
    return camera


def run():
    detector = ObjectDetector()           # load the model once, not per frame
    camera = open_camera(config.CAMERA_INDEX)
    previous_time = time.perf_counter()

    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Lost the webcam feed (no frame received).")

            detections = detector.detect(frame)
            draw_detections(frame, detections)

            now = time.perf_counter()
            fps = 1.0 / max(now - previous_time, 1e-6)
            previous_time = now
            draw_status(frame, fps, len(detections))

            cv2.imshow(config.WINDOW_NAME, frame)

            # waitKey also lets the window refresh
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
            # Also stop if the window is closed with the X button
            if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        # Runs on normal exit AND on errors, so the webcam is always freed
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
