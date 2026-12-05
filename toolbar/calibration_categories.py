"""Local task categories shared by calibration and runtime selection."""

LOCAL_CATEGORIES = {
    "text": ("TEXT", "FULL_IMAGE", "ollama"),
    "attribute_vlm": ("ATTRIBUTE", "FULL_IMAGE", "ollama"),
    "existence": ("EXISTENCE", "DETECTIONS", "ncnn"),
    "counting": ("COUNT", "DETECTIONS", "ncnn"),
    "listing": ("LIST", "DETECTIONS", "ncnn"),
    "attribute_yolo": ("ATTRIBUTE", "CROP", "ncnn"),
}

YOLO_MODELS = {
    "YOLO11n": "yolo11n_ncnn_model",
    "YOLO11s": "yolo11s_ncnn_model",
    "YOLOv8n": "yolov8n_ncnn_model",
}
