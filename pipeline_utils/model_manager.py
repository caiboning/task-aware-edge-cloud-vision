from toolbar import config
from models.Qwen.llm import LocalLLM
from models.YOLO.detector import YOLODetector

# ==============================
# Initialization
# ==============================

detectors = {}
llm = None
text_detector = None


def get_llm():
    global llm

    if llm is None:
        llm = LocalLLM()

    return llm


def get_detector(model_path):
    if model_path not in detectors:
        detectors[model_path] = YOLODetector(
            model_path=model_path,
            device=config.YOLO_DEVICE,
            confidence=config.YOLO_CONF
        )

    return detectors[model_path]


def get_text_detector():
    global text_detector

    if text_detector is None:
        from models.OCR.text_detector import TextDetector
        text_detector = TextDetector()

    return text_detector