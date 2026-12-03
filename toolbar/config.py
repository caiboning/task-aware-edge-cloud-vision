from pathlib import Path

# ==============================
# Project Paths
# ==============================

ROOT = Path(__file__).resolve().parents[1]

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
    "ahmadwaqar/smolvlm2-256m-video:q8_0",  # [0] SmolVLM2 256M (278 MB)
    "qwen3-vl:2b-instruct",                 # [1] Qwen3-VL 2B  (1.9 GB)
    "qwen3-vl:4b-instruct",                 # [2] Qwen3-VL 4B  (~3.3 GB)
    "qwen3-vl:8b-instruct",                 # [3] Qwen3-VL 8B  (6.2 GB)
)

# Select the active VLM:
# [0] SmolVLM2 256M
# [1] Qwen3-VL 2B
# [2] Qwen3-VL 4B
# [3] Qwen3-VL 8B
VLM_MODEL = VLM_COMPARISON_MODELS[3]

OLLAMA_HOST = "http://localhost:11434"

VLM_TEMPERATURE = 0
VLM_NUM_PREDICT = 256
VLM_NUM_CTX = 2048
VLM_REPEAT_PENALTY = 1.15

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
