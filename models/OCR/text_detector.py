import time
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "text_detection_cn_ppocrv3_2023may.onnx"

# ==============================
# Text Detection Configuration
# ==============================
INPUT_SIZE = (736, 736)
BINARY_THRESHOLD = 0.3
POLYGON_THRESHOLD = 0.5
UNCLIP_RATIO = 2.0
MAX_CANDIDATES = 200


class TextDetector:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        self.model = None
        self.model_load_latency_ms = 0.0

    def load_model(self):
        if self.model is not None:
            return self.model
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Text detection model not found: {self.model_path}. "
                "Run models/OCR/download_ocr.py first."
            )
        start = time.perf_counter()
        model = cv2.dnn_TextDetectionModel_DB(str(self.model_path))
        model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        model.setBinaryThreshold(BINARY_THRESHOLD)
        model.setPolygonThreshold(POLYGON_THRESHOLD)
        model.setUnclipRatio(UNCLIP_RATIO)
        model.setMaxCandidates(MAX_CANDIDATES)
        model.setInputSize(INPUT_SIZE)
        model.setInputMean((123.675, 116.28, 103.53))
        model.setInputScale((
            1.0 / 255.0 / 0.229,
            1.0 / 255.0 / 0.224,
            1.0 / 255.0 / 0.225
        ))
        model.setInputSwapRB(False)
        self.model = model
        self.model_load_latency_ms = (
            time.perf_counter() - start
        ) * 1000.0
        return self.model

    def get_model_size(self):
        if not self.model_path.is_file():
            return 0
        return self.model_path.stat().st_size

    @staticmethod
    def load_image(image_path):
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        image_data = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to load image: {image_path}")
        return image

    @staticmethod
    def build_region(polygon, confidence, image_width, image_height):
        polygon = np.asarray(
            polygon,
            dtype=np.int32
        ).reshape(-1, 2)
        polygon[:, 0] = np.clip(
            polygon[:, 0],
            0,
            image_width - 1
        )
        polygon[:, 1] = np.clip(
            polygon[:, 1],
            0,
            image_height - 1
        )
        x, y, width, height = cv2.boundingRect(polygon)
        polygon_area = float(cv2.contourArea(polygon))
        bbox_area = int(width * height)
        image_area = image_width * image_height
        rotated_rect = cv2.minAreaRect(polygon)
        rotated_width, rotated_height = rotated_rect[1]
        text_height = min(rotated_width, rotated_height)
        text_width = max(rotated_width, rotated_height)
        return {
            "polygon": polygon.tolist(),
            "bbox": {
                "x1": int(x),
                "y1": int(y),
                "x2": int(x + width),
                "y2": int(y + height)
            },
            "confidence": float(confidence),
            "width": int(width),
            "height": int(height),
            "text_width": float(text_width),
            "text_height": float(text_height),
            "polygon_area": polygon_area,
            "bbox_area": bbox_area,
            "polygon_area_ratio": (
                polygon_area / image_area
                if image_area > 0
                else 0.0
            ),
            "bbox_area_ratio": (
                bbox_area / image_area
                if image_area > 0
                else 0.0
            )
        }

    def detect(self, image):
        total_start = time.perf_counter()
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array.")
        if image.size == 0:
            raise ValueError("Image must not be empty.")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Image must be a three-channel BGR image.")
        if image.dtype != np.uint8:
            raise ValueError("Image must use uint8 pixel values.")
        image_height, image_width = image.shape[:2]
        model_was_loaded = self.model is not None
        model = self.load_model()
        detection_start = time.perf_counter()
        polygons, confidences = model.detect(image)
        detection_latency_ms = (
            time.perf_counter() - detection_start
        ) * 1000.0
        regions = []
        output_payload_bytes = 0
        postprocessing_start = time.perf_counter()
        for polygon, confidence in zip(polygons, confidences):
            polygon_array = np.asarray(polygon)
            confidence_array = np.asarray(
                confidence,
                dtype=np.float32
            )
            output_payload_bytes += polygon_array.nbytes
            output_payload_bytes += confidence_array.nbytes
            region = self.build_region(
                polygon_array,
                confidence,
                image_width,
                image_height
            )
            regions.append(region)
        postprocessing_latency_ms = (
            time.perf_counter() - postprocessing_start
        ) * 1000.0
        total_latency_ms = (
            time.perf_counter() - total_start
        ) * 1000.0
        return {
            "model": self.model_path.name,
            "backend": "opencv_dnn",
            "device": "cpu",
            "image_width": int(image_width),
            "image_height": int(image_height),
            "detected_region_count": len(regions),
            "regions": regions,
            "latency_metrics": {
                "model_load_latency_ms": (
                    0.0
                    if model_was_loaded
                    else self.model_load_latency_ms
                ),
                "detection_latency_ms": detection_latency_ms,
                "postprocessing_latency_ms": postprocessing_latency_ms,
                "total_latency_ms": total_latency_ms
            },
            "payload_metrics": {
                "model_static_payload_bytes": self.get_model_size(),
                "image_input_payload_bytes": int(image.nbytes),
                "model_input_tensor_payload_bytes": int(
                    INPUT_SIZE[0]
                    * INPUT_SIZE[1]
                    * 3
                    * np.dtype(np.float32).itemsize
                ),
                "detection_output_payload_bytes": int(
                    output_payload_bytes
                )
            }
        }

    def detect_file(self, image_path):
        start = time.perf_counter()
        image = self.load_image(image_path)
        image_load_latency_ms = (
            time.perf_counter() - start
        ) * 1000.0
        result = self.detect(image)
        result["image"] = Path(image_path).name
        result["latency_metrics"][
            "image_load_latency_ms"
        ] = image_load_latency_ms
        result["latency_metrics"][
            "end_to_end_latency_ms"
        ] = (
            time.perf_counter() - start
        ) * 1000.0
        result["payload_metrics"][
            "image_file_payload_bytes"
        ] = Path(image_path).stat().st_size
        return result

    @staticmethod
    def draw_regions(image, regions):
        output = image.copy()
        for index, region in enumerate(regions, start=1):
            polygon = np.asarray(
                region["polygon"],
                dtype=np.int32
            )
            cv2.polylines(
                output,
                [polygon],
                True,
                (0, 255, 0),
                2
            )
            bbox = region["bbox"]
            label = (
                f"{index}: {region['confidence']:.2f} "
                f"H={region['text_height']:.1f}px "
                f"A={region['polygon_area_ratio'] * 100:.2f}%"
            )
            cv2.putText(
                output,
                label,
                (
                    bbox["x1"],
                    max(15, bbox["y1"] - 5)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )
        return output