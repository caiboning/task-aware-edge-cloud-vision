# Task-Aware Edge-to-Cloud Visual Communication for Physical AI

**Course:** ECE M202A — Fall 2026  
**Team Members:** Boning Cai, Zitong Sun  
**Project Website:** https://caiboning.github.io/task-aware-edge-cloud-vision/

This project answers image questions using local detection, a local vision-language model (VLM), or a cloud model. A local Qwen question classifier identifies the task and target; the router selects what to process locally and what to transmit. Device-aware routing additionally uses measured resource requirements and historical task accuracy.

The experiments compare task accuracy against a DeepSeek reference, end-to-end latency, model storage, runtime data payload, and network payload. Reference agreement is not human-annotated ground-truth accuracy.

## Commit attribution

In this project's commit history, **Jason Wu** is a Git author-name alias used by **caiboning**. The earlier name came from the shared development machine's Git configuration; those contributions should be attributed to **caiboning** belong to Boning Cai ([GitHub](https://github.com/caiboning)).

Commits authored under `szitong023` belong to Zitong Sun ([GitHub](https://github.com/szitong023)).

## Project layout

| Entry point or directory | Purpose |
| --- | --- |
| `main.py` | Run fixed, device-aware, or cloud-only inference; optionally benchmark against DeepSeek |
| `jetson_validate.py` | Calibrate, validate, and publish category profiles on Jetson |
| `PC_validate.py` | PC VLM calibration entry point using the shared validation framework |
| `test_router.py` | Evaluate question classification and initial routing against annotated questions |
| `plot_results.py` | Generate payload/accuracy and latency diagrams from saved profiles |
| `migrate_accuracy.py` | Recalculate historical accuracy from saved paired answers |
| `toolbar/` | Configuration, routing, profiling, scoring, and calibration publication |
| `pipeline_utils/` | Task execution, model management, routing integration, and OCR validation |
| `models/` | Qwen classifier, YOLO, local VLM client, OCR detector, and DeepSeek client |
| `test/` | Unit tests, diagnostic scripts, and router question datasets |
| `data/images_test_all/` | Default images dataset for inference, calibration, and validation |

Run the commands below from the repository root. Python dependencies do not include model weights or the Ollama server. For a fresh clone, use the included `data/images_test_all/` directory explicitly in the commands below.

## Environment and installation

The current project environment uses Python 3.12. Use the same environment for inference, calibration, and tests so that native backends and package versions match.

For the existing workspace environment:

```bash
cd /mnt/ssd/group2_ECE202A_project/task-aware-edge-cloud-vision
source ../env/bin/activate
```

For a fresh environment with Python 3.12 installed:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.\.venv\Scripts\Activate.ps1`. Jetson calibration itself requires a detected Jetson; use the PC entry point for PC VLM experiments.

[`requirements.txt`](requirements.txt) groups image processing, native inference, API clients, profiling, and plotting dependencies. It is a dependency manifest, not a tested version lockfile for every device. On Jetson, prepare compatible `torch` and `torchvision` builds for the installed platform before installing the remaining requirements. `llama-cpp-python` and `ncnn` also require compatible native wheels or build tools. Keep an already working native environment when updating the project.

### Model assets and Ollama

The question classifier uses `llama-cpp-python` and `models/Qwen/Qwen3-0.6B-Q4_0.gguf`. It does not use Ollama. The image VLM uses the separate Ollama server, configured by `OLLAMA_HOST` in [`toolbar/config.py`](toolbar/config.py), currently `http://localhost:11434`.

With the Ollama CLI installed, check the server and start it if it is not already running:

```bash
ollama list
# Run in a separate terminal if no server is running:
ollama serve
```

Download the classifier, all three YOLO NCNN exports, and the OCR text detector:

```bash
python -c "from download_models import download_qwen; download_qwen()"
python models/YOLO/download_yolo.py
python models/OCR/download_ocr.py
```

The YOLO script prepares `yolo11n_ncnn_model`, `yolo11s_ncnn_model`, and `yolov8n_ncnn_model` under `models/YOLO/`. Export tooling is handled by Ultralytics and may require additional downloads; complete existing NCNN exports are reused. The OCR script prepares `models/OCR/text_detection_cn_ppocrv3_2023may.onnx`, used by local OCR dual validation through OpenCV DNN.

For a small fixed VLM run, download the model you will select:

```bash
ollama pull qwen3-vl:2b-instruct
```

Jetson VLM calibration requires all four candidates:

```bash
ollama pull qwen3-vl:2b-instruct
ollama pull qwen3-vl:4b-instruct
ollama pull qwen3-vl:8b-instruct
ollama pull qwen3-vl:32b-instruct
```

The configured fixed-mode choices currently also include `gemma4:31b`. The default fixed VLM is **`qwen3-vl:32b-instruct`**; use `--vlm-model` to select another configured model. Fixed-mode choices come from `config.VLM_COMPARISON_MODELS`; Jetson calibration uses its own four-model `MODELS` list, and PC VLM calibration uses 2B, 4B, and 8B.

Alternatively, `python download_models.py` downloads Qwen, exports YOLO11n, and pulls **every configured VLM**, including the larger models and Gemma. It does not prepare the two other YOLO exports or the OCR detector; their scripts above are still needed for those workflows.

Calibration reads Ollama model files as well as contacting the server. On Jetson, `--ollama-models` defaults to `OLLAMA_MODELS` when set, otherwise `../ollama_models`. On PC it defaults to `OLLAMA_MODELS`, otherwise `~/.ollama/models`. Point it at the actual server model store. Setting a client-side path does not relocate an already running Ollama server's model store.

### Cloud configuration

For cloud answers, paired benchmarks, and calibration references, set these variables in the environment or in `models/DEEPSEEK/.env`:

```dotenv
DEEPSEEK_API_KEY=your_api_key_here
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_MAX_TOKENS=4096
```

`DEEPSEEK_MODEL` and `DEEPSEEK_MAX_TOKENS` are optional; the values above are the current code defaults. The client uses the OpenAI-compatible API at `https://api.deepseek.com`. Keep credentials out of Git; `.env` files are ignored.

## Run the main pipeline

`python main.py` prompts for a question, processes `data/images_test`, and defaults to **fixed routing with benchmark evaluation**. Supply `--question` to avoid the prompt. The same question is applied to every image in `--image-dir`, including supported images in subdirectories.

```bash
# Local detection only: no paired baseline in normal mode.
python main.py --strategy fixed --mode normal \
  --question "How many people are in the image?" --image-dir data/images_test_all

# Full-image local OCR with an explicitly selected VLM.
python main.py --strategy fixed --mode normal \
  --question "Read text" --vlm-model qwen3-vl:2b-instruct --image-dir data/images_test_all

# Compare three YOLO models and the cloud reference.
python main.py --strategy fixed --mode benchmark --compare-yolo \
  --question "What objects are in the image?" --image-dir data/images_test_all

# Full-image cloud answers only.
python main.py --strategy cloud-only --mode normal \
  --question "What might happen next in this scene?" --image-dir data/images_test_all
```

| Option | Meaning |
| --- | --- |
| `--strategy fixed` | Initial task-aware routing with configured models; the default |
| `--strategy device-aware` | Filter and rank candidates using device resources and calibration profiles |
| `--strategy cloud-only` | Send full images directly to the cloud baseline |
| `--mode normal` | Execute the selected strategy without a separate reference benchmark |
| `--mode benchmark` | Run the task-aware strategy and its paired cloud baseline; the default |
| `--image-dir PATH` | Input images; default `data/images_test` |
| `--profile-dir PATH` | Calibration root for device-aware mode; default `outputs/jetson_calibration` |
| `--vlm-model NAME` / `--yolo-model NAME` | Fixed-mode model overrides; YOLO choices are `YOLO11n`, `YOLO11s`, `YOLOv8n` |
| `--compare-yolo` | Compare detector candidates; requires fixed benchmark mode |
| `--network unknown\|available\|unavailable` | Device-aware network hint; default `unknown` |
| `--allow-unverified-cloud` | Allow a provisional cloud fallback only under the selector's remaining constraints |
| `--no-ocr-validation` | Disable the local OCR validation hook; default is enabled |

`normal` can still call the cloud when the chosen route needs it. `cloud-only` runs the baseline independently even when `--mode benchmark` is selected. For fixed benchmarks, `--profile-dir` instead controls where profiling history is written, defaulting to `outputs/`.

### Initial task routing

Qwen returns a semantic category, target, and optional attribute. The initial router uses these together with the supported YOLO/COCO targets:

| Question type | Initial route | Execution |
| --- | --- | --- |
| Existence/counting for a supported target; general object listing | `DETECTIONS` | YOLO, then a local structured answer |
| Attribute/OCR for a supported target | `CROP` | YOLO detection and crop, then DeepSeek |
| Attribute/OCR without a supported detection target | `FULL_IMAGE` | Local VLM |
| Complex reasoning, unsupported existence/counting, or restricted/unsupported listing | `CLOUD_ANSWER` | Full-image DeepSeek |

For targeted crop requests, a missing target can produce a local answer without a cloud call. If crop generation fails, the fixed pipeline can fall back to a full-image cloud request. Device-aware mode additionally checks feasibility and may select a fallback or return `NO_FEASIBLE_ROUTE`.

For targeted OCR/attribute benchmarks, the paired baseline first checks target presence using the pipeline's target plan. It asks the follow-up only when the target is present. Other questions use a direct reference request. These operations run sequentially.

## Device-aware selection

The router reads model availability/backend information, current available system memory, calibrated resource requirements, and historical end-to-end latency, accuracy, and payload. Configuration is in [`toolbar/config.py`](toolbar/config.py):

| Setting | Current value | Effect |
| --- | --- | --- |
| `ROUTING_LATENCY_BUDGET_MS` | `6000` | Maximum historical p95 end-to-end latency; `None` disables the hard limit |
| `ROUTING_MEMORY_HEADROOM_RATIO` | `0.10` | Reserve 10% of available system memory |
| `ROUTING_MINIMUM_AGREEMENT` | `None` | Optional minimum task accuracy in `[0, 1]`; the legacy variable name is retained |
| `ROUTING_CLOUD_ALLOWED` | `True` | Permit cloud candidates; this does not assert network connectivity |
| `CALIBRATION_MIN_VALID_COVERAGE` | `0.95` | Minimum valid scoring coverage per calibration model |

Among eligible candidates on the preferred route, selection ranks higher decision accuracy first, then lower p95 latency, lower network payload, lower runtime payload, and model ID as a deterministic tie-breaker. It then considers eligible cloud fallbacks. A smaller model is not automatically preferred.

Missing compatible evidence or a failed constraint can produce `NO_FEASIBLE_ROUTE`. `--network available` is a supplied availability hint, not a connectivity test. `--allow-unverified-cloud` does not override hard limits or force a model choice. For example, the provisional cloud path is disabled while a hard latency budget is set.

```bash
# After the corresponding categories have been calibrated and published:
python main.py --strategy device-aware --mode normal \
  --question "How many people are in the image?" \
  --image-dir data/images_test_all --profile-dir outputs/jetson_calibration

python main.py --strategy device-aware --mode normal --network available \
  --question "What color is the car?" --image-dir data/images_test_all --profile-dir outputs/jetson_calibration
```

`main.py` selects the published `categories/<category>/model_profiles.json` by task and planned route. It does not search for the newest question directory and does not perform calibration. Compatible questions can reuse category evidence; they need not match the calibration question verbatim. Calibration snapshots remain separate from new runtime records.

## Calibration and validation

### Categories and candidate models

Use an explicit `--category` for the category-based workflow:

| Category | Task / planned route | Candidates | Default question |
| --- | --- | --- | --- |
| `existence` | `EXISTENCE` / `DETECTIONS` | Three YOLO models | Is there a person in the image? |
| `counting` | `COUNT` / `DETECTIONS` | Three YOLO models | How many people are in the image? |
| `listing` | `LIST` / `DETECTIONS` | Three YOLO models | What objects are in the image? |
| `attribute_yolo` | `ATTRIBUTE` / `CROP` | Three YOLO models + cloud | What color is the car? |
| `text_yolo` | `TEXT` / `CROP` | Three YOLO models + cloud | Read the text on the bus. |
| `attribute_vlm` | `ATTRIBUTE` / `FULL_IMAGE` | Four Jetson VLMs | What color is the cloth? |
| `text` (alias `ocr`) | `TEXT` / `FULL_IMAGE` | Four Jetson VLMs | Read text |
| `cloud` | `COMPLEX` / `CLOUD_ANSWER` | Cloud benchmark only | What might happen next in this scene? |

The YOLO candidates are YOLO11n, YOLO11s, and YOLOv8n. Category group `yolo` means **existence, counting, and listing only**; `vlm` means **attribute_vlm and text**. Group `all` also includes the crop and cloud experiments. `--question` requires a single category and must produce that category's supported task and route. Multi-task calibration is not supported. Without `--category`, the script uses the legacy question-based VLM workflow.

### Collect and validate profiles

| Stage | Purpose |
| --- | --- |
| `check` (default) | Inspect environment, model availability, and image inventories |
| `calibrate` | Measure model resources and run fixed benchmarks with cloud references |
| `validate` | Reuse saved calibration for device-aware inference and a strict latency negative control |
| `all` | Calibrate, then validate |
| `publish` | Recheck saved experiments and publish a category profile without local inference |

```bash
# Existence, counting, and listing; each category runs all three detectors.
python jetson_validate.py --category yolo --stage check --cal-dir data/images_test_all --eval-dir data/images_test_all
python jetson_validate.py --category yolo --stage calibrate --cal-dir data/images_test_all
python jetson_validate.py --category yolo --stage validate --eval-dir data/images_test_all

# Local VLM categories.
python jetson_validate.py --category vlm --stage calibrate --cal-dir data/images_test_all
python jetson_validate.py --category vlm --stage validate --eval-dir data/images_test_all

# Crop categories are selected separately.
python jetson_validate.py --category attribute_yolo --stage calibrate --cal-dir data/images_test_all
python jetson_validate.py --category text_yolo --stage calibrate --cal-dir data/images_test_all
python jetson_validate.py --category text_yolo --stage validate --eval-dir data/images_test_all
```

Calibration defaults to `data/images_test`; validation defaults to `data/images_test_all`. To calibrate on all available images, supply the directory explicitly:

```bash
python jetson_validate.py --category yolo --stage calibrate \
  --cal-dir data/images_test_all --min-coverage 0.95

python jetson_validate.py --category counting --stage all \
  --question "How many cars are in the image?" \
  --cal-dir data/images_test_all --eval-dir data/images_test_all
```

The directories may overlap. Such validation is a routing/runtime check, not a held-out accuracy experiment. Calibration checks the image inventory and records hashes; changing the directory contents changes the experiment.

Resource measurements use at least three repetitions (`--repetitions 3` by default), followed by full calibration-image benchmarks for each candidate. Crop calibration needs actual successful crops for every candidate, so include images containing the target. Target absence and full-image fallback runs remain in the experiment. Calibration workers disable the production latency limit while measuring; validation includes a separate 1 ms negative-control check. These process-local settings do not edit `config.py`.

For PC VLM calibration:

```bash
python PC_validate.py --category vlm --stage check --cal-dir data/images_test_all --eval-dir data/images_test_all
python PC_validate.py --category vlm --stage calibrate --cal-dir data/images_test_all
python PC_validate.py --category vlm --stage validate --eval-dir data/images_test_all
python main.py --strategy device-aware --mode normal --question "Read text" \
  --image-dir data/images_test_all --profile-dir outputs/pc_calibration
```

PC calibration uses Qwen3-VL 2B/4B/8B and a separate profile root. Existing resource measurements cover system RAM; independent GPU VRAM requirements are not verified by that workflow. Device/model/settings compatibility checks still apply.

### Question histories and category publication

Profiles are organized as follows:

```text
outputs/jetson_calibration/
  categories/<category>/
    model_profiles.json                  # Published profile read by main.py
    category_profile_backups/            # Previous published snapshots
    <question-slug>--<hash>/
      model_profiles.json                # This question's raw history
      calibration_manifest.json          # Dataset, settings, model status
      sessions/calibrate/                # Resource logs and paired benchmarks
      sessions/validate/                 # Routing validation and summary.json
      sessions/publish/<timestamp>/      # Offline publication audit
    category_sessions/                   # Category-level stage summaries
```

A category publishes **one complete question experiment**, not an average or accumulation across questions. Different questions keep separate raw histories. Recalibrating the same question replaces its raw profile and calibration session after preflight; repeated ordinary stage sessions reuse their directory. `--stage all` has its own `sessions/all/` directory.

Publication checks compatible device/model/reference/settings, complete inference inventories, resource evidence, and valid scoring coverage for every model. The default coverage threshold is **95% per model** and can be changed with `--minimum-valid-coverage` / `--min-coverage`.

Among eligible experiments, publication prefers more images per model, then higher overall valid scoring coverage. An equal-size/equal-coverage rerun does not replace the existing published snapshot just because it is newer. A qualifying 128-image experiment can replace a 20-image experiment; a failed new experiment preserves the last successful publication and records the failure reason. Publication uses backups and atomic writes. If no successful profile exists yet, an `INCOMPLETE` progress snapshot is not usable by the runtime router.

### Recover existing evaluations and publish without local inference

For completed Existence, Counting, and Listing experiments:

```bash
# Recheck saved answers and publish all three categories.
python jetson_validate.py --stage publish --category yolo --min-coverage 0.95

# If cloud references failed, retry only those references using saved local answers.
python jetson_validate.py --stage publish --category yolo --min-coverage 0.95 \
  --retry-invalid-references --reference-retries 2

# Recalculate every saved score for a particular question.
python jetson_validate.py --stage publish --category counting \
  --question "How many cars are in the image?" --rescore all
```

`publish` defaults to `--rescore invalid`; it does not rerun detectors or local VLMs. Without `--retry-invalid-references`, it also makes no new cloud evaluation requests. Recovery uses the saved `results.json`, `baseline_results.json`, question history, and manifest. `publish` accepts an individual local category or the `yolo`/`vlm` groups, not `cloud` or `all`.

For the three detection categories, publication shares a usable cloud reference across models for the same image and question by default. Reference selection is deterministic and does not choose whichever answer improves a model's score. `--independent-references` retains separate detector references instead.

Transient reference API failures have a bounded retry count (`--reference-retries`, default 2, allowed 0–3). Coverage reports distinguish request failure, missing reference, reference parsing failure, local parsing failure, and valid but incorrect answers. Per-model valid/invalid counts and reasons are printed and saved in publication `summary.json`; benchmark logs and raw records remain available for diagnosis.

## Accuracy and measurement definitions

[`toolbar/accuracy.py`](toolbar/accuracy.py) is the shared scoring implementation for reports and calibration. Records retain **`accuracy_schema_version = 2`**, `accuracy_score`, `accuracy_scoring_method`, and `evaluation_valid`.

| Task / path | Report score | Historical decision accuracy in the current code |
| --- | --- | --- |
| Existence, counting, supported attributes | Exact agreement | Mean valid exact-agreement score |
| Listing | Set Jaccard similarity | Mean valid Jaccard score |
| Full-image local VLM OCR (`text`) | Word-level F1, plus a validated-subset report | Validated F1 only |
| YOLO crop + DeepSeek OCR (`text_yolo`) | Word-level F1 | Mean valid Word F1 for the crop route |

For full-image local VLM OCR, eligibility strictly reuses `included_in_validated_accuracy` from the existing validation logic. Eligible `REGION_SUPPORTED_TEXT` and `NO_READABLE_TEXT` samples count, including F1 = 0. `UNVERIFIED_TEXT`, `OCR_RECOGNITION_FAILED`, missing validation, and other ineligible samples are excluded from the validated mean's numerator and denominator. Primary F1 is not a fallback for this VLM decision score. The automatic dual-validation hook currently runs on generic full-image local OCR; the crop/cloud path has a separate Word F1 aggregation in the current implementation.

The **95% scoring-coverage gate is separate from Dual Validation eligibility**. A usable reference and successful scoring determine coverage; validation determines the subset used for local OCR decision accuracy. An eligible wrong answer with a score of zero remains a valid sample. Invalid evaluations are retained for inspection but do not contribute to the accuracy mean. Successful pipeline runs remain in latency statistics even if their accuracy evaluation is invalid.

Accuracy estimates keep devices, task/routes, model combinations, scoring methods, and cloud references separate. Automatically credited complex cloud answers do not become historical quality evidence. Legacy binary agreement and OCR character-edit similarity remain diagnostic metrics.

To migrate older saved scores without inference or cloud requests:

```bash
python migrate_accuracy.py outputs/jetson_calibration          # Preview
python migrate_accuracy.py outputs/jetson_calibration --apply  # Back up and apply
```

Migration backs up affected files under `.accuracy_backups/<timestamp>/`. It cannot reconstruct missing answers or validation evidence, and it does not bypass calibration completion checks. Use the publication stage to recheck category eligibility afterward.

Latency includes image loading, classification, routing, inference/API calls, crop/OCR work, and other pipeline overhead. Model-load time is charged to the request that triggers it. Payload records distinguish static local model storage, observable runtime data, and serialized cloud requests/responses. These payload values are not peak RAM, FLOPs, or packet-level network traffic.

## Question classification and initial-router test

[`test_router.py`](test_router.py) loads the real Qwen classifier once and calls the existing `route_task()` for each question. It does not need images, YOLO, Ollama, cloud APIs, or calibration profiles. It measures initial routing, not device-aware model selection or image-answer accuracy.

- [`test/data/router_questions.json`](test/data/router_questions.json): 108 English questions, 18 per semantic category.
- [`test/data/router_questions_holdout.json`](test/data/router_questions_holdout.json): 36 separately authored questions for checking a fixed prompt.

Labels cover categories, targets, attributes, and initial routes, including paraphrases and unsupported targets. They were assistant-authored before inference and are not an independently human-reviewed benchmark. The classifier description and examples live in `TASK_SYSTEM_PROMPT` in [`models/Qwen/llm.py`](models/Qwen/llm.py).

```bash
python test_router.py
python test_router.py --dataset test/data/router_questions_holdout.json

# Optional short run; --output-dir must name a new directory.
python test_router.py --limit 6 --output-dir outputs/router_test/smoke
```

Outputs go to `outputs/router_test/<UTC timestamp>/` unless overridden:

| Output | Contents |
| --- | --- |
| `report.txt`, `summary.json` | Overall and per-category classification, route, joint, and oracle-route accuracy |
| `results.csv`, `mistakes.csv` | Annotated versus predicted labels; failed comparisons |
| `classification_confusion.png` / `.svg` | Six-category confusion matrix |
| `route_confusion.png` / `.svg` | Four-route confusion matrix |
| `*_confusion.csv` | Full matrix counts, including failure columns |
| `results.json`, `results.jsonl` | Detailed results and per-question checkpoints |
| `questions.json`, `metadata.json` | Dataset snapshot and reproducibility metadata |

Classification accuracy and route accuracy are scored separately; joint accuracy requires both. Oracle-route accuracy passes the annotated task/target directly to the router. **`MULTIPLE` and `ERROR` are hidden from the figures but retained in JSON/CSV and in accuracy denominators.** Use `--no-plots` to skip figures.

## Plot saved calibration results

No inference is needed to generate diagrams from saved category profiles:

```bash
python plot_results.py --all
python plot_results.py --category existence counting listing
python plot_results.py --category text text_yolo --accuracy-target 90
python plot_results.py --all \
  --profile-dir outputs/pc_calibration --output-dir result_diagram_pc
```

The default input root is `outputs/jetson_calibration`; the default output is `result_diagram/`. Select `--all` or at least one category. Incomplete profiles are skipped unless `--include-incomplete` is supplied; that flag only affects plotting and does not publish or enable them for routing.

Generated figures and CSV files are organized under `result_diagram/cloud_comparison/`, `result_diagram/payload_accuracy/`, and `result_diagram/f1/`. The exported results can be inspected without inference. Regenerating plots requires saved calibration records under `outputs/`, which is ignored by Git.

The payload/accuracy plots use stored report `accuracy_score`; OCR plotted F1 is **not necessarily the Validated F1 used for local VLM selection**. Missing scores/payload measurements are not converted to zeros. Valid zero scores are retained. CSV files contain measured payload values; `--accuracy-target` is a percentage for display, not a router constraint.

## Where to find results

| Workflow | Default output location |
| --- | --- |
| Main pipeline | `outputs/images_test_result/<strategy>/<mode>/<timestamp>/` |
| Jetson calibration and publication | `outputs/jetson_calibration/categories/<category>/` |
| PC calibration and publication | `outputs/pc_calibration/categories/<category>/` |
| Router benchmark and confusion matrices | `outputs/router_test/<timestamp>/` |
| Calibration diagrams | `result_diagram/` |

Main runs save `results.json` and, when applicable, `baseline_results.json`, timestamped answer reports, `pipeline.log`, crops, and detection images. Paired benchmarks also save `evaluation_report_<timestamp>.txt`, `validated_accuracy_summary.json`, `validated_accuracy_results.json`, and `validated_accuracy_report.txt`. See the printed output directory for the exact run.

`main.py` has no `--output-dir` option; change its `OUTPUT_DIR` constant to change the root. Normal device-aware runs write runtime profiling to their own run directory rather than replacing calibration snapshots.

## Offline regression tests

These focused unit tests use saved/synthetic data and mocks; they do not run calibration or cloud inference:

```bash
python -m unittest \
  test.test_router_benchmark test.test_qwen_prompt test.test_category_routing \
  test.test_unified_accuracy test.test_accuracy test.test_ocr_scoring \
  test.test_ocr_validation test.test_validated_accuracy test.test_ocr_decision_accuracy \
  test.test_jetson_validate test.test_calibration_publication \
  test.test_yolo_calibration test.test_attribute_calibration test.test_text_calibration -q
```

Some other files under `test/` and `models/` are manual inference/resource diagnostics rather than offline unit tests. Use each entry point's `--help` to inspect its options before running it.

## Troubleshooting

- **Ollama connection failure or a long VLM wait:** check `ollama list`, `ollama ps`, `OLLAMA_HOST`, the selected model, and the server logs. Installing the Python client does not start the server.
- **Missing local files during calibration:** download every candidate required by that entry point and point `--ollama-models` at the server's actual model store.
- **`NO_FEASIBLE_ROUTE`:** inspect candidate rejection reasons in `pipeline.log`; check the published category profile, device/settings compatibility, historical accuracy, current memory, the 6000 ms latency limit, and cloud availability.
- **Category profile still shows an older image count:** inspect the new question's manifest, benchmark logs, and stage `summary.json`; publishing preserves the previous successful profile when the new experiment fails checks. Use offline `publish` recovery before repeating local inference.
- **OCR accuracy missing from local VLM selection:** inspect validation metadata and the validated-subset report. A primary Word F1 score alone does not establish eligibility; disabling OCR validation removes that evidence.
