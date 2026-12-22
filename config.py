"""All the settings in one place, so you can tune them easily."""

MODEL_PATH = "yolo11n.pt"      # "n" = nano: smallest and fastest
CAMERA_INDEX = 0               # 0 = default webcam
CONFIDENCE_THRESHOLD = 0.5     # ignore detections below 50%
NMS_IOU_THRESHOLD = 0.45       # overlap above which duplicate boxes are removed
IMAGE_SIZE = 640               # try 320 or 416 if the video is slow

BOX_COLOR = (0, 255, 0)        # green (OpenCV uses Blue, Green, Red order)
TEXT_COLOR = (0, 0, 0)         # black
WINDOW_NAME = "Object Detection - press Q to quit"
