# Task-Aware Edge-to-Cloud Visual Communication for Physical AI

## Project Overview
This project explores task-aware semantic communication for Physical AI systems. Instead of always transmitting full-resolution images to the cloud, the system selects what visual information to process or transmit based on the user's query and available resources.

The system supports multiple strategies, including local inference using lightweight vision-language models (VLMs), processing object detection results locally, sending cropped image regions, or forwarding full images to a backend VLM.

Our goal is to reduce communication overhead and end-to-end latency while maintaining task accuracy. We evaluate different strategies based on cloud agreement, transmitted bytes, end-to-end latency, model payload, and edge memory requirements. Device-aware routing further considers available edge resources and historical model performance when selecting models.

## Installation
Python 3.11 is recommended. Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

The local Qwen3-VL models require Ollama to run locally. If Ollama is not installed, install it using Windows PowerShell:

```bash
winget install Ollama.Ollama
```

After installation, restart the VS Code terminal and verify the installation:

```bash
ollama --version
```

Otherwise, install [Ollama](https://ollama.com/download) separately. The supported local VLM candidates are:

```bash
ollama pull qwen3-vl:2b-instruct
ollama pull qwen3-vl:4b-instruct
ollama pull qwen3-vl:8b-instruct
```

The default local VLM is Qwen3-VL 4B. The default object detection model is YOLO11n, with YOLO11s and YOLOv8n also available for comparison and device-aware selection.

Install the Python dependencies and other models listed in `requirements.txt` and `download_models.py`:

```bash
python -m pip install -r requirements.txt
python download_models.py
```

Prepare all YOLO NCNN candidate models if they are not already available:

```bash
python models/YOLO/download_yolo.py
```

Ensure the Ollama service is running. YOLO NCNN and Qwen GGUF model weights must be available at the paths specified in the project configuration.

## How to Use
Run both the task-aware pipeline and the full-image DeepSeek baseline on the same images and question:

```bash
python main.py
```

The program prompts for the question when it starts. By default, it processes images from `data/images_test_all`. Use `--question` and `--image-dir` to specify a question and image directory, or edit `OUTPUT_DIR` near the top of `main.py` to change the default output location. Both strategies use the same question and image directory during paired benchmark evaluation.

The system supports three routing strategies:

- `cloud-only`: Sends full images directly to DeepSeek.
- `fixed`: Uses task-aware routing with predefined models.
- `device-aware`: Selects models based on task requirements, available edge resources, and historical performance.

Two execution modes are supported:

- `normal`: Runs only the selected routing strategy.
- `benchmark`: Runs the selected task-aware pipeline and its paired DeepSeek baseline for evaluation. The cloud-only strategy runs the baseline independently.

The default strategy is `fixed`, and the default mode is `benchmark`.

```bash
# Cloud-only inference
python main.py --strategy cloud-only --mode normal

# Fixed task-aware inference
python main.py --strategy fixed --mode normal

# Device-aware inference after calibration
python main.py --strategy device-aware --mode normal

# Select a specific local VLM
python main.py --strategy fixed --mode benchmark --vlm-model qwen3-vl:2b-instruct

# Select a specific YOLO model
python main.py --strategy fixed --mode benchmark --yolo-model YOLO11s

# Compare YOLO candidate models
python main.py --strategy fixed --mode benchmark --compare-yolo

# View all available options
python main.py --help
```

The runs execute sequentially, not concurrently. For targeted OCR and attribute questions, the paired baseline uses the target identified by the task-aware pipeline to ask DeepSeek whether that object is visible first. It skips the follow-up when the object is absent or presence is uncertain; if present, it asks DeepSeek to transcribe text from that object or answer the requested attribute about that object only. Other baseline questions are sent directly, using one cloud request per image. A positive targeted OCR or attribute case uses two requests.

Run the paired task-aware and conditional baseline workflow through `python main.py`. To run only the full-image baseline independently, use `python baseline.py` or `python main.py --strategy cloud-only --mode normal`; without a task-aware target plan, this standalone mode sends the supplied question directly.

The task-aware pipeline scans the specified image directory (including subdirectories) and applies the supplied question to each image. Qwen classifies the request as existence, counting, listing, attribute, OCR, or complex. Object detection/listing and supported object counting use YOLO; supported-target attribute and OCR tasks use YOLO to detect and crop the target, then send the crop to DeepSeek. If the target is missing, YOLO reports that; if a crop cannot be generated, the fixed pipeline sends the full image to DeepSeek as a fallback. OCR without a specific supported target uses Qwen3-VL with the full image. Other full-image visual tasks use a local VLM, while complex questions, future predictions, unsupported targets, and requests that do not fit another category go to DeepSeek. YOLO is skipped when none of the tasks needs detections or crops. In device-aware mode, model selection also considers available edge resources and historical performance.

Raw machine-readable results (`results.json` and `baseline_results.json`) are saved when applicable in separate timestamped directories under `outputs/images_test_result/<strategy>/<mode>/`. In benchmark mode, after both strategies finish, a timestamped `evaluation_report_YYYYMMDD_HHMMSS.txt` is generated with per-image answers, agreement/similarity, and an overall summary; previous evaluation reports are kept. Overall exact agreement combines binary matches with listing/OCR results that reach 100% similarity; lower similarity scores count as mismatches. Per-image rows retain Jaccard similarity for listing and normalized character-edit similarity for OCR. These metrics compare against DeepSeek, not human ground truth. The task-aware and baseline reports are also saved as timestamped text files. Summary, accuracy, evaluation, and error JSON files are not generated.

Latency reports separate image loading, Qwen model loading and inference, routing, YOLO model loading and inference, crop generation, local VLM preparation and calls, DeepSeek preparation and API calls, and other pipeline overhead. Summary component averages are per successful image; stages not used for an image count as 0. Model-load time is charged to the image that first triggers loading.

Per-image reports show the model(s) used for each route: `DETECTIONS` uses YOLO, targeted `CROP` uses YOLO and Cloud (DeepSeek), `FULL_IMAGE` uses Qwen3-VL, and `CLOUD_ANSWER` uses Cloud (DeepSeek), with YOLO also reported when used before a crop fallback. Reports identify whether the cloud received a crop or the full image and include the saved crop path when applicable. If YOLO finds no target for an attribute or targeted OCR question, the fixed pipeline reports that the requested information cannot be determined instead of asking a model to guess.

Payload reports include static model payload, runtime data payload, and network communication payload. Static payload counts the storage size of each local model used per request, while runtime payload measures selected observable data representations processed by the pipeline. Local processing contributes 0 network bytes; DeepSeek routes include the serialized JSON request with its prompt and base64-encoded full image or target crop, as well as the actual response body. Total payload is the sum of these three components. Cloud-internal model storage and computation are not measured. These measurements do not represent peak memory usage, FLOPs, or wire-level network traffic.

The Qwen classifier requires `llama-cpp-python` and the `Qwen3-0.6B-Q4_0.gguf` weights at `models/Qwen/Qwen3-0.6B-Q4_0.gguf`; these weights are not stored in Git. To use the DeepSeek route, set `DEEPSEEK_API_KEY` in `models/DEEPSEEK/.env`. Optionally set `DEEPSEEK_MODEL` there (default: `deepseek-flash`) and `DEEPSEEK_MAX_TOKENS` (default: `4096`). Keep API keys private and do not commit the `.env` file.

Qwen routes requests based on semantic intent rather than fixed English keywords. There is no separate `cloud` task category: `complex` is the catch-all category and uses DeepSeek.

## Device-Aware Routing

Device-aware routing extends the existing task-aware pipeline by considering three types of profiles:

- **Model Profile:** Model size, inference backend, supported tasks, and local availability.
- **Device Profile:** Device hardware, available memory, and backend availability.
- **Performance Profile:** Historical memory requirements, latency, cloud agreement, and payload.

The router automatically selects a suitable model based on task requirements, available device resources, and historical performance.

View the current device resources:

```bash
python -m toolbar.device_profiles
```

Before using device-aware routing, collect model resource measurements using `test/test_model_resources.py` and run fixed-strategy benchmarks on the target device. The resulting profiles are stored in `outputs/model_profiles.json` by default.

Routing constraints can be modified in `toolbar/config.py`:

```python
ROUTING_LATENCY_BUDGET_MS = None
ROUTING_MEMORY_HEADROOM_RATIO = 0.10
ROUTING_MINIMUM_AGREEMENT = None
ROUTING_CLOUD_ALLOWED = True
```

Run device-aware inference after calibration:

```bash
python main.py --strategy device-aware --mode normal
```

Device-aware routing currently supports single-task requests. Local VLM resource filtering targets Jetson's shared-memory architecture. Network availability can be specified using `--network available` or `--network unavailable`.