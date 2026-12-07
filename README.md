# Task-Aware Edge-to-Cloud Visual Communication for Physical AI

## Project Overview
This project explores task-aware semantic communication for Physical AI systems. Instead of always transmitting full-resolution images to the cloud, the system selects what visual information to process or transmit based on the user's query and available resources.

The system supports multiple strategies, including local inference using lightweight vision-language models (VLMs), processing object detection results locally, sending cropped image regions, or forwarding full images to a backend VLM.

Our goal is to reduce communication overhead and end-to-end latency while maintaining task accuracy. We evaluate different strategies based on task-specific accuracy against cloud references, transmitted bytes, end-to-end latency, model payload, and edge memory requirements. Device-aware routing further considers available edge resources and historical model performance when selecting models.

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
ollama pull qwen3-vl:32b-instruct
```

The local VLM for fixed routing is selected through `VLM_MODEL` in `toolbar/config.py` or `--vlm-model`. The default object detection model is YOLO11n, with YOLO11s and YOLOv8n also available for comparison and device-aware selection.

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

The program prompts for the question when it starts. By default, it processes images from `data/images_test`. Use `--question` and `--image-dir` to specify a question and image directory, or edit `OUTPUT_DIR` near the top of `main.py` to change the default output location. Both strategies use the same question and image directory during paired benchmark evaluation.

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

Raw machine-readable results (`results.json` and `baseline_results.json`) are saved when applicable in separate timestamped directories under `outputs/images_test_result/<strategy>/<mode>/`. In benchmark mode, after both strategies finish, a timestamped `evaluation_report_YYYYMMDD_HHMMSS.txt` is generated with per-image answers and an overall summary; previous evaluation reports are kept. Primary accuracy uses OCR Word F1, listing Jaccard similarity, and the existing exact agreement for other tasks. Legacy exact agreement and OCR character-edit similarity remain diagnostic metrics. These metrics compare against DeepSeek, not human ground truth. The task-aware and baseline reports are also saved as timestamped text files. Summary, accuracy, evaluation, and error JSON files are not generated.

Latency reports separate image loading, Qwen model loading and inference, routing, YOLO model loading and inference, crop generation, local VLM preparation and calls, DeepSeek preparation and API calls, and other pipeline overhead. Summary component averages are per successful image; stages not used for an image count as 0. Model-load time is charged to the image that first triggers loading.

Per-image reports show the model(s) used for each route: `DETECTIONS` uses YOLO, targeted `CROP` uses YOLO and Cloud (DeepSeek), `FULL_IMAGE` uses Qwen3-VL, and `CLOUD_ANSWER` uses Cloud (DeepSeek), with YOLO also reported when used before a crop fallback. Reports identify whether the cloud received a crop or the full image and include the saved crop path when applicable. If YOLO finds no target for an attribute or targeted OCR question, the fixed pipeline reports that the requested information cannot be determined instead of asking a model to guess.

Payload reports include static model payload, runtime data payload, and network communication payload. Static payload counts the storage size of each local model used per request, while runtime payload measures selected observable data representations processed by the pipeline. Local processing contributes 0 network bytes; DeepSeek routes include the serialized JSON request with its prompt and base64-encoded full image or target crop, as well as the actual response body. Total payload is the sum of these three components. Cloud-internal model storage and computation are not measured. These measurements do not represent peak memory usage, FLOPs, or wire-level network traffic.

The Qwen classifier requires `llama-cpp-python` and the `Qwen3-0.6B-Q4_0.gguf` weights at `models/Qwen/Qwen3-0.6B-Q4_0.gguf`; these weights are not stored in Git. To use the DeepSeek route, set `DEEPSEEK_API_KEY` in `models/DEEPSEEK/.env`. Optionally set `DEEPSEEK_MODEL` there (default: `deepseek-flash`) and `DEEPSEEK_MAX_TOKENS` (default: `4096`). Keep API keys private and do not commit the `.env` file.

Qwen routes requests based on semantic intent rather than fixed English keywords. There is no separate `cloud` task category: `complex` is the catch-all category and uses DeepSeek.

## Question Classification and Initial Router Test

`test_router.py` evaluates the real local Qwen3-0.6B classifier followed by the
existing `route_task()` function. The fixed dataset in
[`test/data/router_questions.json`](test/data/router_questions.json) contains
108 English questions: 18 each for existence, counting, listing, attribute, OCR,
and complex. Expected categories, targets, properties, and initial routes were
authored before inference. Each category includes direct questions, paraphrases,
boundary cases, and unsupported targets. These are assistant-authored test labels,
not an independently reviewed benchmark or image-answer ground truth.

```bash
# Use the same Python environment as main.py. Loads Qwen once for all 108 questions.
python test_router.py

# Optional short run or an explicit new output directory.
python test_router.py --limit 6
python test_router.py --output-dir outputs/router_test/my_run

# Evaluate the separate 36-question set after fixing the prompt candidate.
python test_router.py --dataset test/data/router_questions_holdout.json

# Offline tests for labels, score accounting, and report generation; no inference.
python -m unittest test.test_router_benchmark test.test_qwen_prompt \
  test.test_ocr_target_normalization -q
```

Each run creates a new directory under `outputs/router_test/`. `results.csv`
compares expected/predicted categories and routes for every question;
`mistakes.csv` contains failures. `report.txt` and `summary.json` give overall and
per-category accuracy. Classification and route confusion matrices are saved as
CSV, PNG, and SVG. `results.json` retains task plans, initial decisions, raw model
responses, timings, and errors. `results.jsonl` checkpoints each completed
question. `questions.json` preserves the labels used; `metadata.json` records
dataset, prompt, and source hashes, model settings, and the Git commit.
Plots show only the six semantic categories or four routes, without `MULTIPLE`
and `ERROR` columns. Those failures remain in CSV/JSON statistics and accuracy
denominators.

Classification accuracy and route accuracy are calculated independently. A wrong
category can still select the expected route; joint accuracy requires both to be
correct. Each question has one expected semantic task, so multiple predicted
tasks and inference errors count as failures rather than being dropped. A separate
oracle-route diagnostic feeds annotated categories/targets to the same router to
help distinguish classification/target-extraction failures from routing failures.

This test measures the initial semantic route before device constraints, model
selection, target detection, or crop fallback. It does not run image inference or
call cloud APIs, and its profiling records do not enter calibration histories.
Question labels, classifier prompts, and production routing logic are not tuned
automatically based on benchmark predictions. Exit code 1 indicates an incomplete
run or an inference error; ordinary classification mistakes are measured results.

The classifier prompt in `models/Qwen/llm.py` includes full JSON examples and
distinguishes object names (listing), object presence (existence), numerical counts,
static properties, written content, and actions/relationships/weather (complex).
It requests singular canonical targets such as `person`, `traffic light`, and
`couch`, preserves restricted groups such as tools/flowers, and distinguishes one
conditional request from multiple independent requests. A relationship involving
several objects still requests one answer. The JSON schema, generation settings,
target-normalization code, and router rules remain the same.

The 108-question set is now a development/regression set used to diagnose prompt
failures. `router_questions_holdout.json` contains 36 separately authored questions
(six per category), fixed before the prompt revision. Prompt examples do not copy
questions from either dataset. Evaluate a fixed candidate on the separate set;
keep prior runs and report both improvements and regressions. Development-set
accuracy alone does not establish performance on new questions.

## Device-Aware Routing

### Shared accuracy and existing calibration records

`toolbar.accuracy.evaluate_accuracy_record()` is the shared scorer for the
accuracy report and calibration. The flow is:

```text
results.json + baseline_results.json
  -> evaluate_accuracy_record() (existing normalization and scoring)
  -> model_profiles.json / pipeline_runs[].evaluation
  -> performance_summary.py (mean by device, task, route, models, reference, metric)
  -> device_router.py (eligibility and minimum accuracy)
  -> model_selection.py (decision accuracy ranking)
```

Accuracy schema version `2` stores `accuracy_score`, `accuracy_scoring_method`,
and `evaluation_valid`. A valid zero counts as a sample; missing or invalid
scores do not. Continuous scores stay continuous: eligible OCR scores `0.6, 0.8, 1.0`
produce a mean of `0.8`. Different scoring methods and cloud references are
aggregated separately. Candidate diagnostics expose `estimated_accuracy`,
`accuracy_scoring_method`, and `accuracy_sample_count`. Legacy `cloud_agreement`
and `estimated_agreement` remain diagnostics only. Automatically credited complex
cloud answers are excluded from historical quality estimates.

OCR routing, model selection, minimum accuracy constraints, and calibration
accuracy profiles use **Validated F1 only**. The subset is exactly the existing
`included_in_validated_accuracy` decision from `validation_details()`; the OCR
validation algorithm is unchanged. Eligible `REGION_SUPPORTED_TEXT` and
`NO_READABLE_TEXT` samples count, including F1 = 0. `UNVERIFIED_TEXT` and
`OCR_RECOGNITION_FAILED` are excluded from both the sum and denominator.

Primary F1 remains available in reports and raw evaluation records for reporting
and scoring-coverage auditing. It is never a decision metric or a fallback.
Records persist `included_in_validated_accuracy` and `validated_accuracy_score`;
OCR decision summaries are tagged `accuracy_basis: validated_f1`. Legacy OCR
profiles without this evidence cannot supply decision accuracy. Offline
`--stage publish` or migration can recover it from saved `results.json` validation
metadata; missing validation evidence remains excluded, without rerunning OCR or
inventing eligibility. The separate overall and validated reports are unchanged.
Shared scoring applies to
Jetson, Raspberry Pi, and PC histories; it does not add discrete GPU VRAM
measurement or change device eligibility rules.

Old binary agreement cannot substitute for Word F1 or Jaccard. Recompute saved
calibration scores from existing paired answers without model inference or cloud
requests:

```bash
# Preview changes and any unavailable references; does not modify files.
python migrate_accuracy.py outputs/jetson_calibration

# Back up affected files, then update question/category histories and snapshots.
python migrate_accuracy.py outputs/jetson_calibration --apply

# If paired answers live elsewhere, explicitly supply their search directory.
python migrate_accuracy.py outputs/jetson_calibration --artifacts-dir /path/to/results
```

The same migration command accepts a PC/Raspberry Pi calibration root. Run it when
calibration jobs are stopped. It preserves latency, memory, payload, model/device
identities, original results, and manifest completion status. Missing, failed, or
ambiguous references are reported rather than assigned fabricated scores;
unresolved references set `accuracy_recalculation_required`. Exit code `1` means
some records remain unresolved or invalid, even if other records were updated.
An incomplete calibration remains incomplete and must be rerun before validation.
Existing text reports and session summaries remain historical artifacts.

Backups contain the exact original bytes under
`<root>/.accuracy_backups/<timestamp>/`, together with `migration_report.json`.
To restore a file, copy its relative path from that backup to the calibration
root; restore all listed files to roll back the entire migration. Repeating the
migration with unchanged source answers makes no further changes. Migration does
not publish incomplete category histories or replace the question-directory
layout conversion described below.

Focused offline regression checks (no inference):

```bash
python -m unittest test.test_unified_accuracy test.test_accuracy \
  test.test_ocr_scoring test.test_ocr_validation test.test_validated_accuracy \
  test.test_jetson_validate test.test_category_routing \
  test.test_yolo_calibration test.test_attribute_calibration -q
```

### Profiles and routing constraints

Device-aware routing extends the existing task-aware pipeline by considering three types of profiles:

- **Model Profile:** Model size, inference backend, supported tasks, and local availability.
- **Device Profile:** Device hardware, available memory, and backend availability.
- **Performance Profile:** Historical memory requirements, latency, task-specific accuracy, and payload.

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

`ROUTING_MINIMUM_AGREEMENT` retains its name for compatibility, but now limits the
decision accuracy in `[0, 1]`: Validated F1 for OCR, Jaccard for listing, and exact
agreement for other tasks. `None` disables the minimum constraint. Eligible
preferred-route candidates are ranked by higher decision accuracy, then lower
latency, network payload, runtime payload, and finally model ID. Resource and
network eligibility checks still apply before ranking.

Run device-aware inference after calibration:

```bash
python main.py --strategy device-aware --mode normal
```

Device-aware routing currently supports single-task requests. Local VLM resource filtering targets Jetson's shared-memory architecture. Network availability can be specified using `--network available` or `--network unavailable`.

For local VLM and YOLO tasks, `main.py --strategy device-aware` defaults to the calibration
root `outputs/jetson_calibration`. After Qwen classification and task routing,
it selects the published history for the actual route:

| Task and route | Calibration file |
| --- | --- |
| `TEXT` + `FULL_IMAGE` | `categories/text/model_profiles.json` |
| `ATTRIBUTE` + `FULL_IMAGE` | `categories/attribute_vlm/model_profiles.json` |
| `EXISTENCE` + `DETECTIONS` | `categories/existence/model_profiles.json` |
| `COUNT` + `DETECTIONS` | `categories/counting/model_profiles.json` |
| `LIST` + `DETECTIONS` | `categories/listing/model_profiles.json` |
| `ATTRIBUTE` + planned `CROP` | `categories/attribute_yolo/model_profiles.json` |
| `TEXT` + planned `CROP` | `categories/text_yolo/model_profiles.json` |

The question does not need to match a calibration question exactly. Within the
selected category, latency and task-specific accuracy come from the recorded runs;
memory uses the maximum observed value across calibration questions for the same
device, model, backend, and residency state. This reuses historical estimates;
it does not measure the new question or guarantee identical resource usage.
Current resource and network constraints still apply. Missing usable history
can result in `NO_FEASIBLE_ROUTE`.

```bash
# Generate both VLM category histories (if they have not been calibrated yet).
python jetson_validate.py --stage calibrate --category vlm

# Read the appropriate category automatically; no --profile-dir is required.
python main.py --strategy device-aware --mode normal \
  --network unavailable --question "Read all visible text"
python main.py --strategy device-aware --mode normal \
  --network unavailable --question "What color is the cloth?"
```

`--profile-dir` can override the calibration root, point to its `categories`
directory, or point directly to a published category directory. A direct legacy
question directory remains supported and retains exact-question memory lookup.
YOLO detection tasks use their own three category histories. Targeted color
questions routed to `CROP` use `attribute_yolo`, which calibrates the detector
and cloud-answer procedure together. Targeted OCR uses the corresponding
`text_yolo` history. Full-image attributes use `attribute_vlm`.
Standalone cloud routes do not borrow these category histories.
The chosen category, source directory, and calibration questions are recorded in
`device_selection.calibration`. Runtime records go to the current results
directory; calibration files are read without being modified. Running `main.py`
does not trigger calibration. The default strategy remains `fixed`; category
selection applies when `--strategy device-aware` is specified.

### Jetson Calibration Script

`jetson_validate.py` implements local VLM and YOLO calibration and routing checks based on
`Jetson_VLM_Validation.pdf`. Use `--question` to choose the question (default:
`Read text`). Each question has its own calibration directory. Run the script
from the repository root using a Jetson Python environment with the project
dependencies installed.

The strict calibration workflow supports single local `FULL_IMAGE` VLM tasks
(OCR and supported color attributes), `DETECTIONS` YOLO tasks (existence,
counting, and listing), targeted color attributes through `attribute_yolo`, and
targeted OCR through `text_yolo`.
Without `--category`, the script defaults to the VLM workflow. The standalone
cloud category remains a benchmark-only experiment. Multi-task requests are
not supported.

Use the YOLO group to calibrate all three task categories with YOLO11n, YOLO11s,
and YOLOv8n:

```bash
python jetson_validate.py --category yolo --stage check
python jetson_validate.py --category yolo --stage calibrate
python jetson_validate.py --category yolo --stage validate

# Or calibrate and validate together:
python jetson_validate.py --category yolo --stage all

# Customize one category's question (it must still route to DETECTIONS):
python jetson_validate.py --category counting --stage calibrate \
  --question "How many cars are in the image?"
python jetson_validate.py --category counting --stage validate \
  --question "How many cars are in the image?"
```

The default questions are `Is there a person in the image?`,
`How many people are in the image?`, and `What objects are in the image?`.
For each category and model, calibration runs at least three resource subprocesses.
Each subprocess measures construction plus first prediction (cold), then a
subsequent prediction (warm), with sampled available-system-memory evidence.
Each model then runs a fixed benchmark over the calibration images to record
end-to-end latency and task-specific accuracy. YOLO model selection is disabled during
these measurements, and no extra comparison models run inside a benchmark.
YOLO calibration requires the local Qwen classifier and all three NCNN models;
it does not require Ollama or VLM weights. The benchmark calls DeepSeek and needs
the configured API key. Validation uses local device-aware routing with network
unavailable and includes the same 1 ms negative control as the VLM workflow.
Validation disables the normal latency limit in its subprocesses and applies
1 ms only for the negative control; a later `main.py` run uses your configured
routing constraints, including the current 4000 ms limit.

Each category publishes one question's complete experiment in `model_profiles.json`.
Different questions remain separate below that category and are never accumulated
into the published profile. Each model must have valid accuracy evaluations for
at least 95% of its calibration images; configure this with
`CALIBRATION_MIN_VALID_COVERAGE` or `--minimum-valid-coverage` (alias `--min-coverage`).
Invalid evaluations remain in the records but are excluded from accuracy;
latency includes all successful pipeline runs.
For OCR, this 95% gate measures successful scoring against a usable reference,
independently of Dual Validation eligibility. It is not a 95% validation pass-rate
requirement. A model still needs at least one eligible Validated F1 sample to
provide calibration accuracy; a valid zero satisfies that requirement.

To refresh existing OCR category profiles using saved answers and validation
metadata, without local inference or cloud requests:

```bash
python jetson_validate.py --stage publish --category text
python jetson_validate.py --stage publish --category text_yolo
```

For a custom calibration question, append the original `--question "..."`.
Missing validation metadata cannot be recovered from primary scores alone;
such samples remain excluded from decision accuracy.

Among compatible, eligible experiments, publishing prefers the largest image count
per model, then the highest overall evaluation coverage. Equal counts and coverage
keep the previously published snapshot. Repeating the same question replaces its
raw measurements and stage session; a smaller rerun does not replace a larger
published experiment. Previous published snapshots are backed up in
`category_profile_backups/`. A failed attempt leaves the last successfully published
category history available. Older YOLO
benchmark-only files are not complete resource calibrations. When a new category
calibration is published, an old untagged file is preserved once as
`legacy_model_profiles.json` rather than mixed into the new aggregate.

Recheck saved calibration results and publish without rerunning local inference:

```bash
# Existence, counting, and listing; default questions and 95% coverage per model.
python jetson_validate.py --stage publish --category yolo --min-coverage 0.95

# For a custom question, select its category and supply the original question.
python jetson_validate.py --stage publish --category counting --question "How many people?"
```

When saved benchmark results are available, publishing reuses predictions and cloud
references and recalculates invalid accuracy evaluations. Detection models share
one valid reference per image/question by default. Use `--rescore all` to recalculate
all scores, or `--retry-invalid-references --reference-retries 2` to retry only failed
or unparseable cloud references. The latter makes cloud requests; neither option
reruns local inference. The publication audit records coverage and failure reasons
in the question's `sessions/publish/` directory. If only a raw question profile is
available, publishing checks its existing scores without recalculating them.

After calibration, `main.py` selects the category and model automatically:

```bash
python main.py --strategy device-aware --mode normal \
  --network unavailable --question "Is there a car in the image?"
python main.py --strategy device-aware --mode normal \
  --network unavailable --question "How many cars are in the image?"
python main.py --strategy device-aware --mode normal \
  --network unavailable --question "What objects are in the image?"
```

For targeted attributes, calibrate all three detectors separately with a fixed
DeepSeek backend. This category is explicit; `--category yolo` still selects only
the three local detection tasks:

```bash
python jetson_validate.py --category attribute_yolo --stage calibrate
python jetson_validate.py --category attribute_yolo --stage validate

python main.py --strategy device-aware --mode normal \
  --network available --question "What color is the car?"
```

The default attribute question is `What color is the car?`. Both calibration and
validation require a working DeepSeek connection. Each detector must have at
least one successful crop/cloud-answer sample; a set containing only absent
targets cannot establish crop-route performance. Use images containing the
requested target, or choose another supported target with `--question`.

Attribute history groups the complete planned `CROP` procedure for each
YOLO + DeepSeek pair. It preserves the actual outcome counts: `DETECTIONS` when
the target is absent, `CROP` when cropping succeeds, and `CLOUD_ANSWER` when a
fixed benchmark falls back to a full image. The router uses the recorded
end-to-end latency and exact attribute accuracy for this procedure, plus that YOLO model's
memory measurements. Runtime allows full-image fallback only when that same
candidate's calibration includes a successful `CLOUD_ANSWER` outcome; otherwise
an unavailable crop remains an error. Actual stage records are not relabeled as
cloud calls when no cloud request occurred.

LIST evaluation recognizes singular/plural COCO class names (for example,
`giraffe` and `giraffes`) and prefers compound names such as `teddy bear` over
an overlapping `bear` match. An unrecognizable answer is still excluded from
quality evaluation rather than counted as agreement. Rerun a previously failed
listing calibration to generate complete records for all three detectors.

### YOLO-based OCR calibration

`text_yolo` calibrates `TEXT` with the planned `CROP` route and the `ncnn`
backend. It shares the attribute crop calibration workflow: YOLO11n, YOLO11s,
and YOLOv8n each receive cold/warm resource measurements and a fixed benchmark.
YOLO localizes the requested object; DeepSeek reads the text from its crop.
This is separate from `text`, which uses a local VLM on the full image.

```bash
python jetson_validate.py --category text_yolo --stage calibrate
python jetson_validate.py --category text_yolo --stage validate

# Use the same custom question for calibration and validation.
python jetson_validate.py --category text_yolo --stage calibrate \
  --question "Read the text on the bottle." --cal-dir data/images_test
python jetson_validate.py --category text_yolo --stage validate \
  --question "Read the text on the bottle." --eval-dir data/images_test_all

# Main chooses the TEXT + CROP category after question classification.
python main.py --strategy device-aware --mode normal --network available \
  --question "Read the text on the bus." --image-dir data/images_test_all
```

The default question is `Read the text on the bus.` Use calibration images with
at least one visible target that each detector can crop successfully. A dataset
containing only missing targets cannot establish crop-route performance. The
question must classify as targeted OCR on a supported object; `Read text` without
a target belongs to the VLM `text` category instead. Both crop calibration and
validation require a working cloud connection and API key, but no Ollama models.

Quality uses the same Word-level F1 function as `accuracy.py`, including its
existing empty/no-readable-text rules and OCR validation behavior. Statistics
group the entire planned procedure by detector plus cloud reference, preserving
the actual `DETECTIONS` (target absent), `CROP`, and `CLOUD_ANSWER` outcomes. A
missing crop can fall back to the full image only if the selected detector's
calibration recorded that outcome. Network, memory, latency, and minimum accuracy
constraints retain their existing behavior; an unavailable network makes this
crop route infeasible.

Completed records are published to `categories/text_yolo/model_profiles.json`.
Question histories remain separate underneath that directory. Neither `text`
nor `attribute_yolo` histories are overwritten or reused as OCR crop evidence.
`--category all` includes `text_yolo`; the existing `--category yolo` group still
means existence, counting, and listing, without adding cloud crop validation.

Both OCR categories have one category-level aggregate, just like the other
local categories:

```text
outputs/jetson_calibration/categories/
  text/model_profiles.json        # Four VLM candidates: 2B, 4B, 8B, 32B
  text_yolo/model_profiles.json   # Three detectors: YOLO11n, YOLO11s, YOLOv8n
```

Calibration attempts every candidate sequentially even if one fails. Progress
prints `Calibrating model N/total` and records each model's status in the session
summary and question manifest. Each candidate is checked independently; a failed
first detector cannot prevent measurements of the remaining detectors. The stage
still exits unsuccessfully if any required candidate fails.

When no successful category aggregate exists yet, a failed calibration writes a
category-level progress snapshot with `calibration_status: INCOMPLETE`. It contains
the actual records plus `calibration_progress` with required models, completed
models, per-model status/run counts, and errors. `NOT_RUN` means there are no
records for that candidate, while `NOT_VERIFIED` identifies older records without
a confirmed passing status. Main skips this snapshot, including when passed its
directory directly; a direct incomplete question directory is also rejected.
Only a complete calibration becomes eligible history (`calibration_status:
COMPLETE`). If an older successful category aggregate already exists, it remains
unchanged and the new failure details stay in the question/session files.

If all images produce target-absent `DETECTIONS`, running all three detectors
still cannot establish crop performance. Use images with the requested object
that can be cropped, or choose a supported target actually present in the dataset
with `--question`. Do not replace the crop requirement with absent-target scores.

### OCR cloud reference recovery

A text VLM calibration can fail even when local inference succeeds. One observed
failure was a DeepSeek reference exhausting its 4096-token output budget before
returning an answer. The calibration must not treat that missing reference as a
zero score or publish the incomplete calibration as successful.

Fixed calibration benchmarks now retry failed references for successful `TEXT`
results at most twice by default, including `text_yolo`. Successful reference
answers and local predictions are reused. Output-limit failures double the
reference budget (normally 4096 → 8192 → 16384); other failures retry at the
original budget. The cap is 16384 or the user's original budget if larger.
This override is local to the retry and is restored afterward. Ordinary main.py
benchmarks and non-OCR calibration keep their existing behavior.

Each `reference_retry_*` directory preserves the prior baseline JSON, retry
settings, and retry results/report. The merged baseline and a new baseline report
are written before normal accuracy evaluation and profile association. Successful
attempts supply the final reference metrics; failed-attempt artifacts remain
available separately. Local latency, memory, and payload measurements are not
rerun or replaced. Persisting failures still stop calibration, now identifying
the image and reference error. An invalid successful answer is not retried or
assigned a fabricated score.

```bash
# Rerun the incomplete full-image text calibration with bounded reference recovery.
python jetson_validate.py --category text --stage calibrate --reference-retries 2
python jetson_validate.py --category text --stage validate

# Disable reference retries if desired (accepted range: 0–3).
python jetson_validate.py --category text --stage calibrate --reference-retries 0

# Offline regression tests; no model loading or cloud requests.
python -m unittest test.test_text_calibration test.test_attribute_calibration \
  test.test_yolo_calibration test.test_jetson_validate test.test_category_routing \
  test.test_unified_accuracy -q
```

Starting `calibrate` again retains the existing replacement behavior for that
question/session; this is not a resume option for an older failed session. Other
categories remain untouched, and the last successfully published category profile
remains available until a replacement calibration completes.

The script uses the existing image directories (subdirectories are supported):

- `data/images_test/`: Calibration images used to measure model performance.
- `data/images_test_all/`: Images used to validate model selection and routing constraints.

Calibration and validation images may overlap for the current workflow checks;
validation processes all images in its directory, including calibration images.
These overlapping sets are not a held-out evaluation as proposed in the PDF.
The script checks image readability and records pixel hashes for traceability.
Review the images yourself to confirm their suitability for the selected task.
`--stage calibrate` only requires the calibration directory. `--stage validate`
only requires the validation directory and saved calibration records; the original
calibration image files do not need to remain available. `check` and `all` check
both image directories.

```bash
conda activate /mnt/ssd/group2_ECE202A_project/env
cd /mnt/ssd/group2_ECE202A_project/task-aware-edge-cloud-vision

# Check the environment, models, and images without inference or model unloading.
python jetson_validate.py --stage check --question "Read text"

# Calibrate all four models, validate automatic selection, and test a 1 ms latency limit.
python jetson_validate.py --stage all --question "Read text"

# Alternatively, run calibration and validation separately:
python jetson_validate.py --stage calibrate --question "Read text"
python jetson_validate.py --stage validate --question "Read text"

# A different question gets separate records; the Read text calibration is preserved.
python jetson_validate.py --stage calibrate --question "What text is visible in the image?"
```

The defaults are the question `Read text`, Qwen3-VL 2B/4B/8B/32B, and the calibration
parent directory `outputs/jetson_calibration/`. Candidate models and routing constraints
are set only within the script processes; `toolbar/config.py` and the Qwen
classification prompt are not modified. Each model undergoes three cold-start
resource measurements followed by a fixed-strategy benchmark.
Old records directly under the parent directory are left untouched and are not
automatically migrated. Run calibration once with the new question directory
layout before validating. All four models must have complete calibration records.
The benchmark sends calibration images and the question to the configured
DeepSeek service. Set a valid `DEEPSEEK_API_KEY` in `models/DEEPSEEK/.env`.
Validation uses `device-aware / normal / network unavailable` without forcing a model.

If `OLLAMA_MODELS` is unset, the script looks for `ollama_models/` in the parent
directory of the repository. Use `--ollama-models` to specify the actual model
store. The script connects to the existing Ollama service at `config.OLLAMA_HOST`;
it does not start a service, download weights, or change the system clock or power
mode. Do not run other inference jobs concurrently. If other models are resident,
the script stops so you can resolve this before continuing.

```bash
# Specify image directories, the model store, or the calibration parent directory:
python jetson_validate.py --stage all \
  --question "Read text" \
  --cal-dir data/images_test \
  --eval-dir data/images_test_all \
  --ollama-models /mnt/ssd/group2_ECE202A_project/ollama_models \
  --profile-dir outputs/jetson_calibration
```

Each question directory is named using a readable prefix and a hash of the
question. Leading and trailing whitespace is trimmed; changes to case,
punctuation, or internal whitespace produce a different directory. For example:

```text
outputs/jetson_calibration/
  read-text--2f482e90893b41ee/
    model_profiles.json
    calibration_manifest.json
    sessions/
      calibrate/
      validate/
```

The manifest records the question, images, device, settings, task type, and
completion status. Sessions use fixed stage names: `check`, `calibrate`,
`validate`, or `all`. Rerunning a stage replaces that question's session for that
stage, including its logs and results. Other questions and stages are preserved.
Each session contains environment information, step logs, aggregated metrics,
and `summary.json`. The existing pipeline may create timestamped result folders
inside a session; replacing the session removes those previous results too.

Because the existing pipeline can exit normally after an image fails, the script
also checks JSON result statuses, actual inference models, quality associations,
and payload. The negative control requires every image to return
`NO_FEASIBLE_ROUTE`, with log evidence that all local candidates (four VLMs or
three YOLO models) were
rejected for exceeding the latency budget. Any failed check produces a nonzero
exit code.

`--stage calibrate` and `--stage all` replace `model_profiles.json` and
`calibration_manifest.json` in the selected question directory after environment
and image checks pass. The new measurements start from an empty history, so old
records and partial results from earlier attempts are not mixed into the run.
Session replacement happens when the stage starts. A failed calibration may leave
partial new records; validation rejects an incomplete calibration. Rerun
calibration with the same question to start over.
`--stage check` and `--stage validate` leave the current calibration records intact.
After completing calibration, use `--stage validate` with the same question to
reuse those records.

The examples below without `--category` use the legacy per-question layout.
To use one of those histories directly, point `main.py --profile-dir` at that
question directory. The script prints a ready-to-run command after calibration
or validation succeeds. You can also get the directory without running any
checks or inference:

```bash
QUESTION="Read text"
PROFILE_DIR="$(python jetson_validate.py --question "$QUESTION" --print-profile-dir)"
python main.py --strategy device-aware --mode normal \
  --profile-dir "$PROFILE_DIR" \
  --image-dir data/images_test_all \
  --network unavailable \
  --question "$QUESTION"
```

`main.py` automatically selects published category histories as described above;
it does not search legacy question subdirectories.
Three resource samples and a small image set are sufficient only for a workflow
check, not a statistically sufficient evaluation. Cloud agreement is not accuracy
against human ground truth. The strict crop workflow currently covers supported
color attributes and targeted OCR; multi-task requests are not validated.
