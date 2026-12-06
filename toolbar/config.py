from pathlib import Path

# ==============================
# Project Paths
# ==============================

ROOT = Path(__file__).resolve().parents[1]

# Minimum fraction of calibration images with a valid task accuracy per model.
CALIBRATION_MIN_VALID_COVERAGE = 0.95

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

# ==============================
# Pipeline Configuration
# ==============================

IMAGE_DIR = DATA_DIR / "images_test"

PIPELINE_OUTPUT_DIR = OUTPUT_DIR / "images_test_result"

PIPELINE_CROP_DIR = PIPELINE_OUTPUT_DIR / "crops"
PIPELINE_YOLO_DIR = PIPELINE_OUTPUT_DIR / "yolo_detections"

PIPELINE_RESULTS = PIPELINE_OUTPUT_DIR / "results.json"
PIPELINE_TEXT = PIPELINE_OUTPUT_DIR / "results.txt"
PIPELINE_LOG = PIPELINE_OUTPUT_DIR / "pipeline.log"

# ==============================
# YOLO Configuration
# ==============================

YOLO_MODEL = (
    ROOT / "models" / "YOLO" / "yolo11n_ncnn_model"
)

YOLO_COMPARISON_MODELS = (
    YOLO_MODEL.parent / "yolo11s_ncnn_model",
    YOLO_MODEL.parent / "yolov8n_ncnn_model",
)

YOLO_DEVICE = "cpu"
YOLO_CONF = 0.25

# ==============================
# YOLO Benchmark
# ==============================

COCO128_DIR = (
    DATA_DIR / "coco128" / "images" / "train2017"
)

YOLO_OUTPUT_DIR = OUTPUT_DIR / "coco128"
YOLO_IMAGE_OUTPUT_DIR = YOLO_OUTPUT_DIR / "images"

# ==============================
# VLM Configuration
# ==============================

VLM_COMPARISON_MODELS = (
    "qwen3-vl:2b-instruct",                # [0] Qwen3-VL 2B  (1.9 GB)
    "qwen3-vl:4b-instruct",                # [1] Qwen3-VL 4B  (3.3 GB)
    "qwen3-vl:8b-instruct",                # [2] Qwen3-VL 8B  (6.2 GB)
    "qwen3-vl:32b-instruct",               # [3] Qwen3-VL 32B (20 GB)
    "gemma4:31b"
)

# Select the active VLM:
# [0] Qwen3-VL 2B
# [1] Qwen3-VL 4B
# [2] Qwen3-VL 8B
# [3] Qwen3-VL 32B (20 GB)
VLM_MODEL = VLM_COMPARISON_MODELS[3]

OLLAMA_HOST = "http://localhost:11434"

VLM_TEMPERATURE = 0
VLM_NUM_PREDICT = 256
VLM_NUM_CTX = 2048
VLM_REPEAT_PENALTY = 1.15

# ==============================
# OCR Configuration
# ==============================

OCR_VALIDATION_ENABLED = True

OCR_PROMPT = (
    "Return only complete, meaningful text clearly readable in the requested "
    "region. Include complete words in any language and clearly identifiable "
    "standalone brands, abbreviations, numbers, or identifiers. "
    "Ignore isolated characters and incomplete word fragments caused by blur, "
    "occlusion, or cropping. Do not guess or reconstruct missing characters. "
    "Preserve the original language without translation. "
    "If no complete meaningful text can be reliably recognized, "
    "reply exactly: 'No readable text.' "
    "Return only the recognized text without explanations."
)

# ==============================
# Image Processing
# ==============================

IMAGE_QUALITY = 85

# ==============================
# Crop Configuration
# ==============================

CROP_IOU_THRESHOLD = 0.30
CROP_PADDING_RATIO = 0.05

# Only boxes of the same YOLO class
# are considered for merging.
CROP_SAME_CLASS_ONLY = True

# ==============================
# Benchmark Configuration
# ==============================

BENCHMARK_OUTPUT = (
    OUTPUT_DIR / "benchmark_results.json"
)

# ==============================
# Device-aware Routing Configuration
# ==============================

# Maximum end-to-end latency per request.
# None disables the hard latency constraint.
ROUTING_LATENCY_BUDGET_MS = 6000

# Fraction of available system memory reserved as headroom.
ROUTING_MEMORY_HEADROOM_RATIO = 0.10

# Minimum historical task accuracy: OCR Word F1, LIST Jaccard, otherwise exact agreement.
# The legacy option name is retained; None disables the accuracy threshold.
ROUTING_MINIMUM_AGREEMENT = None

# Allow cloud routing when local candidates are unsuitable.
ROUTING_CLOUD_ALLOWED = True
