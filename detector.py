"""Loads the YOLO model and turns a frame into a list of detections."""
from ultralytics import YOLO

import config


class ObjectDetector:
    def __init__(self, model_path=config.MODEL_PATH):
        try:
            # Downloads the weights automatically on the first run
            self.model = YOLO(model_path)
        except Exception as error:
            raise RuntimeError(f"Could not load model '{model_path}': {error}") from error

    def detect(self, frame):
        """Return a list of (x1, y1, x2, y2, class_name, confidence)."""
        result = self.model.predict(
            frame,
            conf=config.CONFIDENCE_THRESHOLD,  # confidence filtering
            iou=config.NMS_IOU_THRESHOLD,      # non-maximum suppression
            imgsz=config.IMAGE_SIZE,
            verbose=False,                     # don't print on every frame
        )[0]

        # Move results to NumPy arrays (needed if the model ran on a GPU)
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        scores = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        return [
            (*box.tolist(), result.names[int(class_id)], float(score))
            for box, score, class_id in zip(boxes, scores, class_ids)
        ]
