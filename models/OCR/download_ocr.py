from pathlib import Path
from urllib.request import urlretrieve

import cv2


ROOT = Path(__file__).resolve().parent
MODEL_NAME = "text_detection_cn_ppocrv3_2023may.onnx"
MODEL_PATH = ROOT / MODEL_NAME
MODEL_URL = (
    "https://huggingface.co/opencv/opencv_zoo/resolve/main/"
    "models/text_detection_ppocr/"
    + MODEL_NAME
)


def download_model():
    ROOT.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.is_file():
        print(f"Downloading {MODEL_NAME}...")
        temp_path = MODEL_PATH.with_suffix(".onnx.tmp")
        try:
            urlretrieve(MODEL_URL, temp_path)
            cv2.dnn.readNetFromONNX(str(temp_path))
            temp_path.replace(MODEL_PATH)
        finally:
            if temp_path.exists():
                temp_path.unlink()
    net = cv2.dnn.readNetFromONNX(str(MODEL_PATH))
    if net.empty():
        raise RuntimeError("Failed to load the text detection model.")
    print("OCR text detection model ready:", MODEL_PATH)
    print("Model size:", MODEL_PATH.stat().st_size, "bytes")
    print("OpenCV version:", cv2.__version__)
    print("Model loaded successfully.")


if __name__ == "__main__":
    download_model()