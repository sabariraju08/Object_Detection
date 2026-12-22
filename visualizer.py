"""Drawing functions: boxes, labels, FPS and object count."""
import cv2

import config

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_detections(frame, detections):
    for x1, y1, x2, y2, name, confidence in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), config.BOX_COLOR, 2)

        label = f"{name} {confidence * 100:.1f}%"
        (width, height), baseline = cv2.getTextSize(label, FONT, 0.6, 1)

        # Keep the label on screen even if the box touches the top edge
        top = max(y1 - height - baseline - 4, 0)
        cv2.rectangle(frame, (x1, top), (x1 + width + 4, top + height + baseline + 4),
                      config.BOX_COLOR, cv2.FILLED)
        cv2.putText(frame, label, (x1 + 2, top + height + 2), FONT, 0.6,
                    config.TEXT_COLOR, 1, cv2.LINE_AA)
    return frame


def draw_status(frame, fps, count):
    text = f"FPS: {fps:.1f}  Objects: {count}"
    cv2.putText(frame, text, (10, frame.shape[0] - 12), FONT, 0.7,
                config.BOX_COLOR, 2, cv2.LINE_AA)
    return frame
