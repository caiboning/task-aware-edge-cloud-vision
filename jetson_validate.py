"""Calibrate local Jetson VLMs and YOLO models with category histories.

Use the project's Jetson Python environment. The default action is a preflight
check; inference and cloud evaluation require --stage calibrate or --stage all.
Use --stage publish to rebuild category profiles from saved calibration data.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

from toolbar.calibration_categories import CROP_CATEGORIES, LOCAL_CATEGORIES, YOLO_MODELS
from toolbar.accuracy import ACCURACY_SCHEMA_VERSION, accuracy_method_for_task, valid_accuracy_score

ROOT = Path(__file__).resolve().parent
MODELS = tuple(f"qwen3-vl:{size}b-instruct" for size in (2, 4, 8, 32))
QUESTION = "Read text"
CATEGORY_QUESTIONS = {
    "existence": "Is there a person in the image?",
    "counting": "How many people are in the image?",
    "listing": "What objects are in the image?",
    "attribute_vlm": "What color is the cloth?",
    "attribute_yolo": "What color is the car?",
    "text_yolo": "Read the text on the bus.",
    "cloud": "What might happen next in this scene?",
    "text": "Read text",
}
VLM_CATEGORIES = ("attribute_vlm", "text")
YOLO_CATEGORIES = ("existence", "counting", "listing")
YOLO_TASK_TYPES = {category: LOCAL_CATEGORIES[category][0] for category in YOLO_CATEGORIES}
LOCAL_TASK_TYPES = {category: spec[0] for category, spec in LOCAL_CATEGORIES.items()}
CATEGORY_ROUTES = {
    "existence": {"DETECTIONS"}, "counting": {"DETECTIONS"},
    "listing": {"DETECTIONS"}, "attribute_vlm": {"FULL_IMAGE"}, "text": {"FULL_IMAGE"},
    **{category: {"CROP", "DETECTIONS", "CLOUD_ANSWER"} for category in CROP_CATEGORIES},
    "cloud": {"CLOUD_ANSWER"},
}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Each measurement gets a new Python process. Changes to configuration are
# process-local; the user's config.py and classifier prompt are never edited.
WORKER = '''
import json, sys
from pathlib import Path
from toolbar import config
from toolbar.calibration_categories import CROP_CATEGORIES, YOLO_MODELS
job = json.loads(sys.argv[1])
is_yolo = job.get("family") == "yolo"
if is_yolo:
    yolo_root = config.YOLO_MODEL.parent
    config.YOLO_MODEL = yolo_root / YOLO_MODELS[job.get("model") or job["models"][0]]
    config.YOLO_COMPARISON_MODELS = tuple(yolo_root / YOLO_MODELS[m] for m in job["models"]
                                         if yolo_root / YOLO_MODELS[m] != config.YOLO_MODEL)
else:
    config.VLM_COMPARISON_MODELS = tuple(job["models"])
    config.VLM_MODEL = job.get("model") or job["models"][1]
config.OUTPUT_DIR = Path(job["profile_dir"])
config.ROUTING_LATENCY_BUDGET_MS = 1 if job["kind"] == "negative" else None
config.ROUTING_MEMORY_HEADROOM_RATIO = 0.10
config.ROUTING_MINIMUM_AGREEMENT = None
config.ROUTING_CLOUD_ALLOWED = True
if job["kind"] == "resource":
    sys.argv = ["resources", job["model"] if is_yolo else "SmolVLM", "--image", job["image"],
                "--question", job["question"]]
    from test.test_model_resources import main
    main()
else:
    import main
    if job["kind"] == "fixed":
        import baseline
        from functools import partial
        from toolbar.calibration_references import run_calibration_baseline
        original_baseline = baseline.run_baseline
        baseline.run_baseline = partial(run_calibration_baseline, original_baseline,
                                        reference_retries=job.get("reference_retries", 2))
    main.OUTPUT_DIR = Path(job["output_dir"])
    args = ["--profile-dir", job["profile_dir"], "--image-dir", job["image_dir"],
            "--question", job["question"]]
    if job["kind"] == "category":
        args += ["--strategy", job["strategy"], "--mode", "benchmark"]
        if job["strategy"] == "device-aware":
            args += ["--network", "available"]
    elif job["kind"] == "fixed":
        args += ["--strategy", "fixed", "--mode", "benchmark",
                 "--yolo-model" if is_yolo else "--vlm-model", job["model"]]
    else:
        args += ["--strategy", "device-aware", "--mode", "normal",
                 "--network", "available" if job.get("category") in CROP_CATEGORIES else "unavailable"]
    try:
        main.main(args)
    finally:
        if job["kind"] == "fixed":
            baseline.run_baseline = original_baseline
'''


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")


def question_profile_dir(root, question):
    # Keep exact wording in the hash: case, punctuation, and internal whitespace
    # matter to the existing memory lookup. Only trim the ends, as main.py does.
    question = question.strip()
    require(question, "Question must not be empty.")
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:48] or "question"
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
    return Path(root) / f"{slug}--{digest}"


def prepare_session(profile_dir, stage, question):
    manifest_path = profile_dir / "calibration_manifest.json"
    if manifest_path.exists():
        require(read_json(manifest_path).get("question") == question,
                "Existing calibration belongs to another question; refusing to overwrite it.")
    session = profile_dir / "sessions" / stage
    if session.exists():
        shutil.rmtree(session)
    session.mkdir(parents=True, exist_ok=False)
    return session


def image_inventory(directory):
    from PIL import Image

    paths = sorted(p for p in directory.rglob("*")
                   if p.is_file() and p.suffix.lower() in EXTENSIONS)
    require(paths, f"No images in {directory}. Add OCR images before running.")
    inventory = []
    for path in paths:
        with Image.open(path) as image:
            image.verify()
        # Pixel hashes also catch a copied image saved under a different name.
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        inventory.append({"path": str(path.resolve()), "pixel_sha256": digest})
    return inventory


def check_datasets(cal_dir, eval_dir, stage="all"):
    # Overlap is allowed for the current workflow checks. Each stage only
    # requires the images it actually uses; validation can reuse saved history.
    datasets = {}
    if stage in {"check", "calibrate", "all"}:
        datasets["calibration"] = image_inventory(cal_dir)
    if stage in {"check", "validate", "all"}:
        datasets["evaluation"] = image_inventory(eval_dir)
    return datasets


def ollama_api(host, endpoint, data=None):
    request = Request(host.rstrip("/") + endpoint,
                      data=json.dumps(data).encode() if data is not None else None,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def unload_candidates(host):
    loaded = ollama_api(host, "/api/ps").get("models", [])
    names = {m.get("name") or m.get("model") for m in loaded}
    require(not names.difference(MODELS),
            f"Other models are loaded: {names.difference(MODELS)}. Stop other inference jobs first.")
    for name in sorted(names):
        ollama_api(host, "/api/generate", {"model": name, "keep_alive": 0, "stream": False})
    require(not ollama_api(host, "/api/ps").get("models"),
            "Ollama still has loaded models; cold measurement cannot begin.")


def preflight(args):
    from dotenv import load_dotenv
    from toolbar import config
    from toolbar.device_profiles import collect_device_profile
    from toolbar.model_profiles import collect_profiles

    load_dotenv(ROOT / "models/DEEPSEEK/.env")
    is_yolo = args.expected_task in YOLO_TASK_TYPES.values() or args.calibration_category in CROP_CATEGORIES
    uses_cloud = args.calibration_category in CROP_CATEGORIES
    models = tuple(YOLO_MODELS) if is_yolo else MODELS
    if not is_yolo:
        config.VLM_COMPARISON_MODELS = MODELS
        config.VLM_MODEL = MODELS[1]
    config.ROUTING_LATENCY_BUDGET_MS = None
    config.ROUTING_MEMORY_HEADROOM_RATIO = 0.10
    config.ROUTING_MINIMUM_AGREEMENT = None
    config.ROUTING_CLOUD_ALLOWED = True
    device = collect_device_profile()
    require(device["device_type"] == "jetson" and device["shared_memory"] is True,
            "This validation requires a detected shared-memory Jetson.")
    backends = {"llama.cpp", "ncnn" if is_yolo else "ollama"}
    if args.stage in {"all", "calibrate"} or uses_cloud:
        backends.add("http_api")
    for backend in backends:
        packages = device["backend_dependencies"].get(backend, {})
        require(packages and all(packages.values()), f"Missing {backend} dependencies: {packages}")
    profiles = collect_profiles(args.ollama_models)["models"]
    for name in ("Qwen", *models):
        require(profiles[name]["local_files_available"] is True,
                f"Missing local files for {name}; check --ollama-models and model downloads.")
    tags = None
    if not is_yolo:
        tags = ollama_api(config.OLLAMA_HOST, "/api/tags")
        installed = {m.get("name") or m.get("model") for m in tags.get("models", [])}
        require(set(models).issubset(installed), f"Ollama is missing: {set(models) - installed}")
    key_present = bool(os.environ.get("DEEPSEEK_API_KEY"))
    if args.stage in {"all", "calibrate"} or (uses_cloud and args.stage == "validate"):
        require(key_present, "Set DEEPSEEK_API_KEY in models/DEEPSEEK/.env for benchmark evaluation.")
    versions = {}
    for package in ("llama-cpp-python", "ollama", "psutil", "ncnn", "ultralytics", "torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    def command_output(command):
        try:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=10)
            return {"returncode": result.returncode, "output": result.stdout.strip(),
                    "stderr": result.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as error:
            return {"unavailable": str(error)}

    release = Path("/etc/nv_tegra_release")
    return {
        "device": device, "python": sys.version, "python_executable": sys.executable,
        "versions": versions, "git": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--short"]),
        "l4t": release.read_text() if release.exists() else None,
        "power_mode": command_output(["nvpmodel", "-q"]),
        "ollama_version": None if is_yolo else ollama_api(config.OLLAMA_HOST, "/api/version"),
        "ollama_tags": tags, "ollama_ps": None if is_yolo else ollama_api(config.OLLAMA_HOST, "/api/ps"),
        "ollama_models": str(args.ollama_models), "models": {m: profiles[m] for m in models},
        "reference_model": os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        "cloud_key_configured": key_present,
        "settings": {name: getattr(config, name) for name in ((
            "YOLO_DEVICE", "YOLO_CONF", "IMAGE_QUALITY", "ROUTING_MEMORY_HEADROOM_RATIO") if is_yolo else (
            "VLM_TEMPERATURE", "VLM_NUM_PREDICT", "VLM_NUM_CTX", "VLM_REPEAT_PENALTY",
            "IMAGE_QUALITY", "ROUTING_MEMORY_HEADROOM_RATIO", "OCR_PROMPT"))},
    }


def run_worker(job, log):
    print(f"Running {job['kind']} {job.get('model', '')}; log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run([sys.executable, "-u", "-c", WORKER, json.dumps(job)],
                                cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    require(result.returncode == 0, f"Command failed ({result.returncode}); see {log}")


def result_file(directory):
    paths = list(directory.rglob("results.json"))
    require(len(paths) == 1, f"Expected one results.json in {directory}, found {len(paths)}")
    return paths[0]


def check_results(records, expected_count, model=None, negative=False, task_type=None, category=None):
    from toolbar.payload_totals import model_key

    is_crop = category in CROP_CATEGORIES
    is_yolo = task_type in YOLO_TASK_TYPES.values() or is_crop
    route = "CROP" if is_crop else "DETECTIONS" if is_yolo else "FULL_IMAGE"
    candidates = YOLO_MODELS if is_yolo else MODELS
    stage = "yolo_detection" if is_yolo else "smolvlm_inference"
    require(len(records) == expected_count and records, "Missing or extra image results.")
    observed_tasks = set()
    for record in records:
        if negative:
            require(record.get("status") == "FAILED"
                    and record.get("error_message") == "NO_FEASIBLE_ROUTE",
                    f"Negative control did not fail with NO_FEASIBLE_ROUTE: {record.get('image')}")
            continue
        actual_task = record.get("task_type")
        actual_route = record.get("route")
        route_matches = (record.get("requested_route") == "CROP"
                         and actual_route in {"CROP", "DETECTIONS", "CLOUD_ANSWER"}) if is_crop else actual_route == route
        allowed_tasks = {CROP_CATEGORIES[category]} if is_crop else set(YOLO_TASK_TYPES.values()) if is_yolo else {"TEXT", "ATTRIBUTE"}
        require(record.get("status") == "SUCCESS" and route_matches
                and actual_task in allowed_tasks
                and (task_type is None or actual_task == task_type),
                f"Expected a successful local {route} task: {record.get('image')}. "
                "Crop, cloud, and multi-task routes need separate calibration.")
        observed_tasks.add(actual_task)
        stages = record.get("runtime_metrics", [])
        answering = [s for s in stages if s.get("stage") in
                     {"smolvlm_inference", "deepseek_cloud_inference", "yolo_detection"}]
        cloud_calls = [s for s in answering if s["stage"] == "deepseek_cloud_inference"]
        if is_crop:
            require(len(cloud_calls) == (0 if actual_route == "DETECTIONS" else 1),
                    "Crop route has unexpected cloud calls.")
            require(all(s.get("model") for s in cloud_calls), "Missing cloud model identity.")
            answering = [s for s in answering if s["stage"] != "deepseek_cloud_inference"]
        expected_calls = 1 if is_yolo else sum(t.get("vlm_calls", 1) for t in record.get("task_results", [{}]))
        require(answering and len(answering) == expected_calls
                and all(s["stage"] == stage for s in answering),
                f"Expected only the {stage} calls declared by the task.")
        selected = model
        if model is None:
            decisions = [s for s in stages if s.get("stage") == "device_router_decision"]
            require(len(decisions) == 1, "Expected exactly one device_router_decision.")
            selection = record.get("device_selection") or {}
            candidate = selection.get("selected_candidate") or {}
            require(selection.get("selection_status") == "SELECTED"
                    and candidate.get("status") == "ELIGIBLE", "Selected candidate is not eligible.")
            models = candidate.get("models", [])
            if is_crop:
                clouds = [m for m in models if m.get("inference_backend") == "http_api"]
                require(candidate.get("route") == "CROP" and len(clouds) == 1
                        and all(s["model"] == clouds[0]["model_id"] for s in cloud_calls),
                        "Actual cloud model does not match the selected crop route.")
                models = [m for m in models if m.get("inference_backend") != "http_api"]
            require(len(models) == 1, "Expected one selected model.")
            selected = models[0]["model_id"]
        require(selected in candidates and all((model_key(s) if is_yolo else s.get("model")) == selected
                                               for s in answering),
                "Actual inference model does not match the selected model.")
        network_bytes = record.get("payload_metrics", {}).get("network_payload_bytes")
        require((isinstance(network_bytes, (int, float)) and network_bytes > 0)
                if is_crop and cloud_calls else network_bytes == 0,
                "Network payload does not match the executed route.")
    require(len(observed_tasks) <= 1, "The question produced inconsistent task classifications.")
    return next(iter(observed_tasks), None)


def check_resource(data, model, device_id, repetition, question=QUESTION):
    if model in YOLO_MODELS:
        from toolbar.performance_summary import build_performance_profiles

        profiles = build_performance_profiles(data)["memory"]
        for state in ("cold", "warm"):
            matches = [p for p in profiles if p["model_id"] == model
                       and p["device_id"] == device_id and p["inference_backend"] == "ncnn"
                       and p["benchmark_question"] == question and p["model_state"] == state]
            require(len(matches) == 1 and matches[0]["benchmark_count"] == repetition
                    and matches[0]["observed_additional_memory_bytes"]["count"] == repetition,
                    f"Expected {repetition} valid {state} memory measurements for {model}")
        return
    records = [s for s in data.get("stage_profiles", [])
               if s.get("stage") == "smolvlm_resources" and s.get("model") == model]
    require(len(records) == repetition, f"Expected {repetition} resource records for {model}")
    for record in records:
        require(record.get("device_id") == device_id and record.get("question") == question
                and record.get("model_residency_before") == "not_loaded"
                and (record.get("system_memory_intermediate_sample_count") or 0) > 0
                and isinstance(record.get("peak_additional_system_memory_bytes"), (int, float)),
                f"Invalid cold memory measurement for {model}")


def check_negative_log(path, expected_count, models=MODELS, route="FULL_IMAGE"):
    decisions = [json.loads(line.split("DEVICE ROUTING | ", 1)[1])
                 for line in path.read_text(encoding="utf-8").splitlines()
                 if "DEVICE ROUTING | " in line]
    require(len(decisions) == expected_count, "Missing negative-control routing evidence.")
    for decision in decisions:
        rejected = decision.get("rejected_candidates", [])
        local = [c for c in rejected if c.get("route") == route]
        require(len(local) == len(models)
                and all("Latency budget exceeded" in c.get("rejection_reasons", []) for c in local),
                "Negative control must reject all calibrated local candidates for latency.")


def checked_history(data, device_id, reference_model, models=MODELS, *, question=QUESTION, task_type="TEXT", category=None,
                    minimum_valid_coverage=None):
    require(data.get("stage_profiles") and data.get("pipeline_runs"), "Missing calibration records")
    from toolbar.performance_summary import build_performance_profiles
    from toolbar.device_router import estimate_accuracy
    from toolbar import config
    if minimum_valid_coverage is None:
        minimum_valid_coverage = config.CALIBRATION_MIN_VALID_COVERAGE

    profiles = build_performance_profiles(data, category=category, reference_model=reference_model)
    is_crop = category in CROP_CATEGORIES
    is_yolo = task_type in YOLO_TASK_TYPES.values() or is_crop
    backend = "ncnn" if is_yolo else "ollama"
    route_name = "CROP" if is_crop else "DETECTIONS" if is_yolo else "FULL_IMAGE"
    for model in models:
        memory = [p for p in profiles["memory"] if p["model_id"] == model
                  and p["device_id"] == device_id and p["model_state"] == "cold"
                  and p["inference_backend"] == backend
                  and p["benchmark_question"] == question
                  and p["observed_additional_memory_bytes"]["count"] >= 3]
        expected_models = [{"model_id": model, "inference_backend": backend}]
        if is_crop:
            expected_models.append({"model_id": reference_model, "inference_backend": "http_api"})
        routes = [p for p in profiles["routes"] if p["device_id"] == device_id
                  and p["task_type"] == task_type and p["route"] == route_name
                  and sorted(p["models"], key=lambda m: m["model_id"]) == sorted(expected_models, key=lambda m: m["model_id"])]
        require(len(memory) == 1 and len(routes) == 1,
                f"Missing calibration records for {model}. "
                + ("Crop calibration needs images with a visible target and a successful crop." if is_crop else ""))
        route = routes[0]
        require(route["end_to_end_latency_ms"]["count"] > 0, f"Missing E2E latency for {model}")
        method = accuracy_method_for_task(task_type)
        accuracy, samples = estimate_accuracy(route, reference_model, method)
        require(accuracy is not None and samples > 0,
                f"Missing compatible task accuracy for {model}; run migrate_accuracy.py on the calibration directory.")
        coverage_samples = samples
        if method == "word_f1" and not is_crop:
            # Preserve the scoring-coverage gate; Dual Validation is a separate subset.
            coverage = [entry for entry in route.get("evaluation_coverage", [])
                        if entry["reference_models"] == [reference_model]
                        and entry["accuracy_scoring_method"] == method
                        and entry["accuracy_schema_version"] == ACCURACY_SCHEMA_VERSION]
            require(len(coverage) == 1, f"Missing scoring coverage for {model}")
            coverage_samples = coverage[0]["valid"]
        require(coverage_samples / route["run_count"] >= minimum_valid_coverage,
                f"{model}: valid accuracy coverage {coverage_samples}/{route['run_count']} "
                f"is below {minimum_valid_coverage:.1%}.")
    return profiles


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("check", "calibrate", "validate", "publish", "all"), default="check")
    parser.add_argument("--category", choices=(*CATEGORY_QUESTIONS, "ocr", "vlm", "yolo", "all"))
    parser.add_argument("--strategy", choices=("fixed", "device-aware"), default="fixed")
    parser.add_argument("--question", default=None, help="Question to calibrate or validate (default: Read text).")
    parser.add_argument("--print-profile-dir", action="store_true",
                        help="Print category directory (or legacy question directory) without inference.")
    parser.add_argument("--cal-dir", type=Path, default=ROOT / "data/images_test",
                        help="Calibration images (default: data/images_test).")
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "data/images_test_all",
                        help="Validation images (default: data/images_test_all); overlap is allowed.")
    parser.add_argument("--profile-dir", type=Path, default=ROOT / "outputs/jetson_calibration",
                        help="Parent directory for the separate question calibrations.")
    parser.add_argument("--ollama-models", type=Path,
                        default=Path(os.getenv("OLLAMA_MODELS") or ROOT.parent / "ollama_models"))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--reference-retries", type=int, default=2,
                        help="Retry transient cloud reference failures 0-3 times (default: 2).")
    from toolbar import config
    parser.add_argument("--minimum-valid-coverage", "--min-coverage", type=float, default=config.CALIBRATION_MIN_VALID_COVERAGE,
                        help="Minimum valid accuracy fraction per model (default: 0.95).")
    parser.add_argument("--rescore", choices=("invalid", "all"), default="invalid",
                        help="Saved evaluations to recalculate during publish (default: invalid).")
    parser.add_argument("--retry-invalid-references", action="store_true",
                        help="During publish, request new cloud references only for failed/unparseable references.")
    parser.add_argument("--independent-references", action="store_true",
                        help="Keep separate detector references during publish instead of sharing by image/question.")
    args = parser.parse_args(argv)
    args.min_coverage = args.minimum_valid_coverage
    if args.category == "ocr":
        args.category = "text"
    args.calibration_category = args.category if args.category in LOCAL_CATEGORIES else None
    args.expected_task = LOCAL_TASK_TYPES.get(args.category)
    if args.category in {"all", "vlm", "yolo"} and args.question is not None:
        parser.error("--question requires a single category")
    args.question = (args.question if args.question is not None else CATEGORY_QUESTIONS.get(args.category, QUESTION)).strip()
    if not args.question:
        parser.error("--question must not be empty")
    if args.repetitions < 3:
        parser.error("--repetitions must be at least 3")
    if not 0 <= args.reference_retries <= 3:
        parser.error("--reference-retries must be between 0 and 3")
    if not 0 < args.minimum_valid_coverage <= 1:
        parser.error("--minimum-valid-coverage must be greater than 0 and at most 1")
    if args.stage == "publish" and args.category not in {*LOCAL_CATEGORIES, "yolo", "vlm"}:
        parser.error("--stage publish requires a local --category, yolo, or vlm")
    if args.retry_invalid_references and args.stage != "publish":
        parser.error("--retry-invalid-references requires --stage publish")
    for name in ("cal_dir", "eval_dir", "profile_dir", "ollama_models"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def category_result_summary(records, category, expected_count):
    require(len(records) == expected_count and records, "Missing or extra image results.")
    routes = {}
    successful = matched = 0
    payloads = []
    for record in records:
        route = record.get("route", "UNKNOWN")
        routes[route] = routes.get(route, 0) + 1
        if record.get("status") != "SUCCESS":
            continue
        successful += 1
        stages = {s.get("stage") for s in record.get("runtime_metrics", [])}
        required = {"yolo_detection"} if category in {*YOLO_CATEGORIES, *CROP_CATEGORIES} else ({"smolvlm_inference"} if category in VLM_CATEGORIES else {"deepseek_cloud_inference"})
        if route in CATEGORY_ROUTES[category] and required <= stages:
            matched += 1
        payload = record.get("payload_metrics", {}).get("network_payload_bytes")
        if isinstance(payload, (int, float)):
            payloads.append(payload)
    return {"images": len(records), "successful": successful, "route_matches": matched,
            "success_rate": successful / len(records), "route_match_rate": matched / len(records),
            "routes": routes, "mean_network_bytes": sum(payloads)/len(payloads) if payloads else None,
            "payload_samples": len(payloads), "status": "PASS" if matched == len(records) else "FAILED"}


def quality_valid(record, reference_model):
    from toolbar.calibration_quality import valid_evaluation
    return record.get("status") == "SUCCESS" and valid_evaluation(
        record.get("evaluation") or {}, reference_model, accuracy_method_for_task(record.get("task_type")))


def coverage_report(records, reference_model):
    from toolbar.calibration_quality import coverage_report as evaluation_coverage
    method = accuracy_method_for_task(records[0].get("task_type")) if records else None
    report = evaluation_coverage(records, reference_model, method)
    invalid = [r for r in records if not quality_valid(r, reference_model)]
    return {**report,
            "reference_failed": sum((r.get("evaluation") or {}).get("reference_status") == "FAILED"
                                    for r in invalid),
            "invalid_images": [r.get("image") for r in invalid]}


def inspect_saved_calibration(category, manifest, history, min_coverage, repetitions=3):
    """Validate existing measurements without any inference or cloud calls."""
    from toolbar.performance_summary import stage_identity
    task_type, route, backend = LOCAL_CATEGORIES[category]
    models = tuple(YOLO_MODELS) if backend == "ncnn" else MODELS
    require(manifest.get("status") in {"COMPLETE", "FAILED"},
            "Calibration is still running or has no final status")
    require(manifest.get("category") == category and manifest.get("task_type") == task_type,
            "Wrong calibration category or task type")
    require(manifest.get("accuracy_schema_version") == ACCURACY_SCHEMA_VERSION
            and history.get("accuracy_schema_version") == ACCURACY_SCHEMA_VERSION,
            "Incompatible accuracy schema")
    env = manifest["environment"]
    device_id, reference = env["device"]["device_id"], env["reference_model"]
    question = manifest["question"]
    inventory = manifest["datasets"]["calibration"]
    names = {Path(image["path"]).name for image in inventory}
    require(names and len(names) == len(inventory), "Missing or duplicate image basenames in inventory")
    # Calibration IDs isolate benchmark runs from later validation/normal runs.
    ids = manifest.get("calibration_run_ids")
    records = history.get("pipeline_runs", [])
    if ids is not None:
        require(len(ids) == len(set(ids)), "Duplicate calibration run IDs in manifest")
        selected_ids = set(ids)
        records = [r for r in records if r.get("run_id") in selected_ids]
        require(len(records) == len(ids), "Missing calibration run IDs")
    require(len(records) == len(names) * len(models), "Missing or extra calibration pipeline runs")
    require(all(r.get("run_id") for r in records)
            and len({r["run_id"] for r in records}) == len(records), "Missing or duplicate run IDs")
    groups = {m: [] for m in models}
    for record in records:
        image = record.get("image")
        actual_route = record.get("route")
        route_ok = (record.get("requested_route") == "CROP" and actual_route in CATEGORY_ROUTES[category]
                    if category in CROP_CATEGORIES else actual_route == route)
        require(record.get("status") == "SUCCESS" and record.get("device_id") == device_id
                and record.get("question") == question and record.get("task_type") == task_type
                and route_ok and image in names, f"Invalid pipeline run: {image}")
        latency = (record.get("summary") or {}).get("total_latency_ms")
        require(type(latency) in (int, float) and math.isfinite(latency) and latency >= 0,
                f"Invalid E2E latency: {image}")
        stage_name = "yolo_detection" if backend == "ncnn" else "smolvlm_inference"
        local = [stage_identity(s) for s in record.get("stages", []) if s.get("stage") == stage_name]
        require(local and all(identity == local[0] for identity in local)
                and local[0] is not None and local[0][0] in groups and local[0][1] == backend,
                f"Unexpected inference model: {image}")
        if backend == "ncnn":
            require(len(local) == 1, f"Unexpected number of YOLO calls: {image}")
        cloud = [s for s in record.get("stages", []) if s.get("stage") == "deepseek_cloud_inference"]
        if category in CROP_CATEGORIES and actual_route != "DETECTIONS":
            require(len(cloud) == 1 and cloud[0].get("model") == reference,
                    f"Unexpected cloud call: {image}")
        else:
            require(not cloud, f"Unexpected cloud call: {image}")
        groups[local[0][0]].append(record)
    reports = {}
    filtered = {**history, "pipeline_runs": records}
    # Check complete, identical inventories for each model before using coverage.
    for model, runs in groups.items():
        require(len(runs) == len(names) and {r["image"] for r in runs} == names,
                f"Missing or duplicate images for {model}")
        report = coverage_report(runs, reference)
        reports[model] = {"status": "PASS" if report["coverage"] >= min_coverage else "FAILED", **report}
        print(f"{category} {model}: {report['valid']}/{report['total']} valid evaluations "
              f"({report['coverage']:.2%}), invalid={report['invalid']}, "
              f"failures={report['failure_counts']}", flush=True)
    require(all(r["coverage"] >= min_coverage for r in reports.values()),
            f"Evaluation coverage below {min_coverage:.0%}: " + json.dumps(reports))
    for model in models:
        check_resource(filtered, model, device_id, manifest.get("repetitions", repetitions), question)
    checked_history(filtered, device_id, reference, models, question=question,
                    task_type=task_type, category=category, minimum_valid_coverage=min_coverage)
    checked_manifest = {**manifest, "status": "COMPLETE", "model_status": reports,
                        "min_coverage": min_coverage, "calibration_image_count": len(names),
                        "calibration_run_ids": [r["run_id"] for r in records]}
    if manifest["status"] == "FAILED":
        checked_manifest["revalidated_from_status"] = "FAILED"
    latest = max(str(r.get("recorded_at") or "") for r in records)
    compatibility = {"device_id": device_id, "reference_model": reference,
                     "settings": env["settings"], "models": list(models)}
    overall_coverage = sum(r["valid"] for r in reports.values()) / sum(r["total"] for r in reports.values())
    return (len(names), overall_coverage, latest), filtered, checked_manifest, compatibility


def publish_category_history(profile, category, history_dir=None, *, incomplete=False,
                             min_coverage=None, repetitions=3, history_data=None, manifest_data=None):
    """Prefer more images, then higher overall coverage; keep the incumbent on ties."""
    from toolbar import config
    if min_coverage is None:
        min_coverage = (manifest_data or {}).get("minimum_valid_coverage", config.CALIBRATION_MIN_VALID_COVERAGE)
    task_type, route, _ = LOCAL_CATEGORIES[category]
    models = tuple(YOLO_MODELS) if LOCAL_CATEGORIES[category][2] == "ncnn" else MODELS
    target = profile / "model_profiles.json"
    previous = read_json(target) if target.exists() else {}
    if incomplete:
        # Keep the last usable snapshot; otherwise expose progress without routing it.
        if previous and previous.get("calibration_status") != "INCOMPLETE":
            return target
        require(history_dir is not None, "Progress requires a question directory")
        manifest = read_json(history_dir / "calibration_manifest.json")
        raw = read_json(history_dir / "model_profiles.json")
        from toolbar.calibration_quality import atomic_json
        atomic_json(target, {"schema_version": 1, "accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
                            "category": category, "task_type": task_type, "route": route,
                            "calibration_status": "INCOMPLETE", "models": raw.get("models", {}),
                            "benchmark_questions": [manifest["question"]],
                            "question_calibrations": {manifest["question"]: {
                                "manifest": manifest, "history": raw, "source_dir": str(history_dir)}},
                            "calibration_progress": {"required_models": list(models),
                                                     "model_status": manifest.get("model_status", {})},
                            "stage_profiles": raw.get("stage_profiles", []),
                            "pipeline_runs": raw.get("pipeline_runs", [])})
        return target
    if previous and "category" not in previous:
        backup = profile / "legacy_model_profiles.json"
        if backup.exists():
            require(backup.read_bytes() == target.read_bytes(), "Legacy history backup already differs")
        else:
            shutil.copy2(target, backup)
        previous = {}
    if previous.get("calibration_status") == "INCOMPLETE":
        previous = {}
    require(not previous or previous.get("category") == category, "Wrong existing category profile")
    expected_compat = previous.get("compatibility") if previous else None
    # Prefer the currently published environment, or the just-calibrated environment
    # when no usable profile exists. Never combine incompatible measurements.
    if history_dir is not None:
        m = manifest_data if manifest_data is not None else read_json(history_dir / "calibration_manifest.json")
        e = m["environment"]
        requested_compat = {"device_id": e["device"]["device_id"], "reference_model": e["reference_model"],
                            "settings": e["settings"], "models": list(models)}
        if manifest_data is not None:
            require(expected_compat is None or expected_compat == requested_compat,
                    "Category profile has incompatible device/model settings; use a separate --profile-dir")
        if expected_compat is None:
            expected_compat = requested_compat
    candidates = []
    failures = []
    def consider(manifest, history, source_dir, on_disk):
        try:
            require(Path(source_dir) == question_profile_dir(profile, manifest["question"]),
                    "Question profile mismatch")
            rank, raw, checked, compat = inspect_saved_calibration(
                category, manifest, history, min_coverage, repetitions)
            require(expected_compat is None or compat == expected_compat,
                    "Category profile has incompatible device/model settings; use a separate --profile-dir")
            candidates.append((rank, raw, checked, compat, str(source_dir), on_disk))
        except Exception as error:
            failures.append(f"{source_dir}: {error}")
            print(f"SKIP {source_dir}: {error}", file=sys.stderr, flush=True)
    # A smaller rerun may have overwritten the raw question file; preserve the
    # previous published snapshot as a candidate in that case.
    for source in previous.get("question_calibrations", {}).values():
        consider(source["manifest"], source["history"], source["source_dir"], False)
    for path in sorted(profile.glob("*/calibration_manifest.json")):
        try:
            if history_dir is not None and path.parent == history_dir and history_data is not None:
                # Rechecked/scored data from debug's offline publication workflow.
                consider(manifest_data, history_data, path.parent, True)
            else:
                consider(read_json(path), read_json(path.parent / "model_profiles.json"), path.parent, True)
        except Exception as error:
            failures.append(f"{path}: {error}")
            print(f"SKIP {path}: {error}", file=sys.stderr, flush=True)
    require(candidates, "No eligible question profile; previous profile preserved. " + "; ".join(failures))
    if expected_compat is None:
        require(all(c[3] == candidates[0][3] for c in candidates),
                "Multiple incompatible environments; use a separate --profile-dir")
    rank, history, manifest, compatibility, source_dir, on_disk = max(
        candidates, key=lambda c: (c[0][:2], not c[5], c[0][2], c[4]))
    # An equal-size candidate must strictly improve coverage to replace the
    # published snapshot. Do not rewrite it merely because a rerun is newer.
    if not on_disk and len(previous.get("question_calibrations", {})) == 1:
        print(f"Keeping {category}: {rank[0]} images/model, coverage={rank[1]:.2%}; "
              "no eligible improvement", flush=True)
        return target
    question = manifest["question"]
    sources = {question: {"history": history, "manifest": manifest, "source_dir": source_dir}}
    print(f"Publishing {category}: {rank[0]} images/model, coverage={rank[1]:.2%}, question={question!r}, "
          f"source={'question history' if on_disk else 'previous published snapshot'}", flush=True)
    merged = {"schema_version": 1, "category": category,
              "calibration_status": "COMPLETE",
              "calibration_image_count": rank[0],
              "accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
              "task_type": task_type, "route": route,
              "compatibility": compatibility, "benchmark_questions": sorted(sources),
              "question_calibrations": sources, "models": {},
              "stage_profiles": [], "pipeline_runs": []}
    seen = set()
    for q, source in sorted(sources.items()):
        raw = source["history"]
        merged["models"].update(raw.get("models", {}))
        for key in ("stage_profiles", "pipeline_runs"):
            for record in raw[key]:
                if key == "pipeline_runs" and record.get("run_id") is not None:
                    run_id = record["run_id"]
                    require(run_id not in seen, f"Duplicate pipeline run ID: {run_id}")
                    seen.add(run_id)
                merged[key].append({**record, "category": category, "calibration_question": q})
    # Keep the prior published snapshot before replacing it. The raw question
    # profiles are never deleted by publishing.
    if target.exists():
        old_bytes = target.read_bytes()
        old_digest = hashlib.sha256(old_bytes).hexdigest()[:16]
        backup_dir = profile / "category_profile_backups"
        backup_dir.mkdir(exist_ok=True)
        backup_path = backup_dir / f"model_profiles-{old_digest}.json"
        if not backup_path.exists():
            backup_path.write_bytes(old_bytes)
    # Atomic replacement keeps the last good category profile on failure.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=profile, delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(merged, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    if on_disk:
        # Persist the actual successful recheck, not an unconditional COMPLETE override.
        manifest_path = Path(source_dir) / "calibration_manifest.json"
        from toolbar.calibration_quality import backup_files
        backup_files(profile, [manifest_path])
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=manifest_path.parent, delete=False) as f:
            temp_manifest = Path(f.name)
            try:
                json.dump(manifest, f, indent=2, ensure_ascii=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                temp_manifest.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp_manifest, manifest_path)
        finally:
            temp_manifest.unlink(missing_ok=True)
    return target


def run_categories(args):
    # Category is an experiment label, not a replacement for the router's task type.
    groups = {"all": tuple(CATEGORY_QUESTIONS), "vlm": VLM_CATEGORIES, "yolo": YOLO_CATEGORIES}
    categories = groups.get(args.category, (args.category,))
    root = args.profile_dir / "categories"
    if args.print_profile_dir:
        for category in categories:
            print(root / category)
        return 0
    os.environ["OLLAMA_MODELS"] = str(args.ollama_models)
    summaries = {}
    for category in categories:
        question = CATEGORY_QUESTIONS[category] if args.category in groups else args.question
        profile = root / category
        # Separate runs by stage and question; preserve history across benchmark runs.
        session = profile / "category_sessions" / question_profile_dir(Path("."), question).name / args.stage / args.strategy
        session.mkdir(parents=True, exist_ok=True)
        summary = {"category": category, "question": question, "stage": args.stage, "strategy": args.strategy}
        try:
            if args.stage == "publish":
                if category not in LOCAL_CATEGORIES:
                    summary.update(status="PASS", skipped="No local category profile to publish")
                else:
                    history_dir = question_profile_dir(profile, question)
                    manifest_path = history_dir / "calibration_manifest.json"
                    manifest = read_json(manifest_path) if manifest_path.exists() else {}
                    calibrated = Path(manifest.get("calibration_session", history_dir / "sessions/calibrate"))
                    if list(calibrated.glob("*_benchmark/**/results.json")):
                        from toolbar.calibration_publication import publish_existing
                        question_args = argparse.Namespace(**vars(args))
                        question_args.profile_dir = profile
                        question_args.question = question
                        question_args.calibration_category = category
                        require(publish_existing(question_args, sys.modules[__name__]) == 0,
                                "Saved evaluation/publication checks failed; see sessions/publish")
                        summary["category_history"] = str(profile / "model_profiles.json")
                    else:
                        require(not args.retry_invalid_references,
                                "Reference retry requires paired benchmark results for the selected question")
                        summary["category_history"] = str(publish_category_history(
                            profile, category, min_coverage=args.min_coverage, repetitions=args.repetitions))
                    published = read_json(summary["category_history"])
                    summary.update(status="PASS", selected_questions=published["benchmark_questions"],
                                   images_per_model=published["calibration_image_count"])
                write_json(session / "summary.json", summary)
                summaries[category] = summary
                print(json.dumps(summary, ensure_ascii=False), flush=True)
                continue
            # Local VLM and YOLO tasks use the same calibration and validation.
            if category in LOCAL_CATEGORIES:
                history_dir = question_profile_dir(profile, question)
                question_args = argparse.Namespace(**vars(args))
                question_args.category = None
                question_args.question = question
                question_args.profile_dir = profile
                question_args.expected_task = LOCAL_TASK_TYPES[category]
                question_args.calibration_category = category
                code = run_question(question_args)
                detail_path = history_dir / "sessions" / args.stage / "summary.json"
                summary["detail"] = str(detail_path)
                summary["profile_dir"] = str(profile)
                summary["question_profile_dir"] = str(history_dir)
                summary["strategy"] = "device-aware" if args.stage in {"validate", "all"} else "fixed"
                if code != 0 and args.stage in {"calibrate", "all"}:
                    manifest_path = history_dir / "calibration_manifest.json"
                    if manifest_path.exists() and read_json(manifest_path).get("status") != "COMPLETE":
                        summary["category_history"] = str(publish_category_history(
                            profile, category, history_dir, incomplete=True))
                require(code == 0, "Local calibration or validation failed")
                if args.stage in {"calibrate", "all"}:
                    summary["category_history"] = str(publish_category_history(profile, category, history_dir,
                        min_coverage=args.min_coverage, repetitions=args.repetitions))
                summary["status"] = "PASS"
                write_json(session / "summary.json", summary)
                summaries[category] = summary
                print(json.dumps(summary, ensure_ascii=False), flush=True)
                continue
            # Crop/cloud categories still only build route benchmark history.
            datasets = check_datasets(args.cal_dir, args.eval_dir, args.stage)
            write_json(session / "datasets.json", datasets)
            if args.stage == "check":
                write_json(session / "environment.json", preflight(args))
            else:
                history_dir = profile
                history_dir.mkdir(parents=True, exist_ok=True)
                phases = []
                if args.stage in {"calibrate", "all"}:
                    phases.append(("calibration", args.cal_dir, "fixed"))
                if args.stage in {"validate", "all"}:
                    phases.append(("evaluation", args.eval_dir, args.strategy))
                for phase, image_dir, strategy in phases:
                    from tempfile import mkdtemp
                    output = Path(mkdtemp(prefix=phase + "_", dir=session))
                    run_worker({"models": MODELS, "question": question, "profile_dir": str(history_dir),
                                "kind": "category", "strategy": strategy, "image_dir": str(image_dir),
                                "output_dir": str(output)}, output / "worker.log")
                    path = result_file(output)
                    stats = category_result_summary(read_json(path), category, len(datasets[phase]))
                    summary[phase] = {**stats, "results": str(path)}
                    require(stats["status"] == "PASS", f"{phase} route or inference checks failed")
            summary["status"] = "PASS"
        except Exception as error:
            summary.update(status="FAILED", error=str(error))
        write_json(session / "summary.json", summary)
        summaries[category] = summary
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    write_json(root / f"summary_{args.stage}_{args.category}_{args.strategy}.json", summaries)
    return int(any(s["status"] != "PASS" for s in summaries.values()))


def run_question(args):
    """Run one question's calibration/validation without reparsing CLI arguments."""
    is_crop = args.calibration_category in CROP_CATEGORIES
    is_yolo = args.expected_task in YOLO_TASK_TYPES.values() or is_crop
    models = tuple(YOLO_MODELS) if is_yolo else MODELS
    route_name = "CROP" if is_crop else "DETECTIONS" if is_yolo else "FULL_IMAGE"
    profile_dir = question_profile_dir(args.profile_dir, args.question)
    if args.print_profile_dir:
        print(profile_dir)
        return 0
    os.environ["OLLAMA_MODELS"] = str(args.ollama_models)
    session = prepare_session(profile_dir, args.stage, args.question)
    summary = {"status": "RUNNING", "stage": args.stage, "question": args.question,
               "accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
               "models": models, "profile_dir": str(profile_dir), "session": str(session), "completed": []}
    print(f"Question: {args.question}")
    print(f"Calibration directory: {profile_dir}")
    print(f"Artifacts: {session}", flush=True)
    try:
        environment = preflight(args)
        write_json(session / "environment.json", environment)
        datasets = check_datasets(args.cal_dir, args.eval_dir, stage=args.stage)
        write_json(session / "datasets.json", datasets)
        profile_path = profile_dir / "model_profiles.json"
        device_id = environment["device"]["device_id"]
        if args.stage != "check":
            from toolbar import config

        base = {"models": models, "family": "yolo" if is_yolo else "vlm",
                "reference_retries": args.reference_retries,
                "category": args.calibration_category,
                "question": args.question, "profile_dir": str(profile_dir)}
        task_type = args.expected_task
        if args.stage in {"calibrate", "all"}:
            # Reset only this question's history after preflight checks pass.
            write_json(profile_path, {"accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
                                      "models": {}, "stage_profiles": [], "pipeline_runs": []})
            manifest = {"datasets": datasets, "environment": environment,
                        "calibration_session": str(session),
                        "accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
                        "question": args.question, "category": args.calibration_category, "status": "IN_PROGRESS",
                        "repetitions": args.repetitions, "min_coverage": args.minimum_valid_coverage}
            write_json(profile_dir / "calibration_manifest.json", manifest)
            summary["model_status"] = {m: {"status": "NOT_RUN"} for m in models}
            print(f"Started fresh calibration history: {profile_path}", flush=True)
            for index, model in enumerate(models):
                print(f"Calibrating model {index + 1}/{len(models)}: {model}", flush=True)
                summary["model_status"][model] = {"status": "RUNNING"}
                try:
                    label = model if is_yolo else model.split(":")[1]
                    for repetition in range(1, args.repetitions + 1):
                        if not is_yolo:
                            unload_candidates(config.OLLAMA_HOST)
                        run_worker({**base, "kind": "resource", "model": model,
                                    "image": datasets["calibration"][0]["path"]},
                                   session / f"{label}_resource_{repetition}.log")
                        check_resource(read_json(profile_path), model, device_id, repetition, args.question)
                    if not is_yolo:
                        unload_candidates(config.OLLAMA_HOST)
                    output = session / f"{label}_benchmark"
                    run_worker({**base, "kind": "fixed", "model": model,
                                "image_dir": str(args.cal_dir), "output_dir": str(output)},
                               session / f"{label}_benchmark.log")
                    results_path = result_file(output)
                    results = read_json(results_path)
                    task_type = check_results(results, len(datasets["calibration"]), model=model, task_type=task_type,
                                              category=args.calibration_category)
                    history = read_json(profile_path)
                    associated = {r.get("run_id"): r for r in history.get("pipeline_runs", [])}
                    baseline_path = results_path.with_name("baseline_results.json")
                    references = {(r.get("image"), r.get("question")): r
                                  for r in read_json(baseline_path)} if baseline_path.exists() else {}
                    from toolbar.calibration_quality import coverage_report
                    records = [associated.get(r.get("run_id")) for r in results]
                    require(all(r is not None for r in records)
                            and len({r["run_id"] for r in records}) == len(results),
                            "Missing or duplicate benchmark association")
                    quality = coverage_report(records, environment["reference_model"],
                                              accuracy_method_for_task(task_type), len(results))
                    summary.setdefault("evaluation_coverage", {})[model] = quality
                    print(f"{model}: valid={quality['valid']}, invalid={quality['invalid']}, "
                          f"coverage={quality['coverage']:.2%}; failures={quality['failure_counts']}")
                    require(quality["coverage"] >= args.minimum_valid_coverage,
                            f"{model}: valid evaluation coverage {quality['valid']}/{quality['total']} "
                            f"is below {args.minimum_valid_coverage:.1%}: {quality['failure_counts']}")
                    checked_history(history, device_id, environment["reference_model"], (model,),
                                    question=args.question, task_type=task_type, category=args.calibration_category,
                                    minimum_valid_coverage=args.minimum_valid_coverage)
                    summary["completed"].append(model)
                    summary["model_status"][model] = {"status": "PASS", **quality}
                except Exception as error:
                    summary["model_status"][model] = {"status": "FAILED", "error": str(error)}
                    print(f"FAILED: {model}: {error}; continuing with remaining models.", file=sys.stderr)
                finally:
                    manifest.update(task_type=task_type, model_status=summary["model_status"],
                                    minimum_valid_coverage=args.minimum_valid_coverage,
                                    evaluation_coverage=summary.get("evaluation_coverage", {}))
                    write_json(profile_dir / "calibration_manifest.json", manifest)
                    write_json(session / "summary.json", summary)
            failures = {model: result["error"] for model, result in summary["model_status"].items()
                        if result["status"] == "FAILED"}
            if failures:
                manifest.update(status="FAILED")
                write_json(profile_dir / "calibration_manifest.json", manifest)
                raise RuntimeError("Calibration incomplete: " + "; ".join(f"{m}: {e}" for m, e in failures.items()))
            manifest.update(status="COMPLETE", task_type=task_type,
                            calibration_run_ids=[r["run_id"] for r in read_json(profile_path)["pipeline_runs"]])
            write_json(profile_dir / "calibration_manifest.json", manifest)

        elif args.stage == "validate":
            require(profile_path.is_file(),
                    f"No calibration for {args.question!r}. Run --stage calibrate with the same --question first.")
            manifest = read_json(profile_dir / "calibration_manifest.json")
            require(manifest.get("status") == "COMPLETE", "Calibration is incomplete; rerun --stage calibrate.")
            task_type = manifest["task_type"]
            require(args.expected_task is None or task_type == args.expected_task, "Calibration task type does not match category.")

        if args.stage != "check":
            profiles = checked_history(read_json(profile_path), device_id, environment["reference_model"], models,
                                       question=args.question, task_type=task_type, category=args.calibration_category,
                                    minimum_valid_coverage=args.minimum_valid_coverage)
            write_json(session / "performance_profiles.json", profiles)

        if args.stage in {"validate", "all"}:
            manifest = read_json(profile_dir / "calibration_manifest.json")
            require(manifest["question"] == args.question
                    and manifest["environment"]["device"]["device_id"] == device_id,
                    "Calibration question/device does not match.")
            require(manifest["environment"]["settings"] == environment["settings"],
                    "Model settings changed since calibration; rerun --stage calibrate.")
            local_routes = [r for r in profiles["routes"] if r["device_id"] == device_id
                            and r["task_type"] == task_type and r["route"] == route_name]
            require(all(r["end_to_end_latency_ms"]["p95"] > 1 for r in local_routes),
                    "1 ms negative control is not applicable: a measured candidate is <= 1 ms.")
            for kind in ("normal", "negative"):
                if not is_yolo:
                    unload_candidates(config.OLLAMA_HOST)
                output = session / kind
                run_worker({**base, "kind": kind, "image_dir": str(args.eval_dir),
                            "output_dir": str(output)}, session / f"{kind}.log")
                path = result_file(output)
                results = read_json(path)
                check_results(results, len(datasets["evaluation"]), negative=kind == "negative", task_type=task_type,
                              category=args.calibration_category)
                if kind == "negative":
                    check_negative_log(path.parent / "pipeline.log", len(results), models=models, route=route_name)
                summary[kind] = {"results": str(path), "images": len(results),
                                 "selected_models": [r.get("models") for r in results]}
                summary["completed"].append(kind)
        summary["status"] = "PASS"
        print(f"PASS: {args.stage}. See {session / 'summary.json'}")
        if args.stage != "check":
            print("Run main.py with this calibration:")
            print(shlex.join([sys.executable, "main.py", "--strategy", "device-aware", "--mode", "normal",
                              "--profile-dir", str(profile_dir), "--image-dir", str(args.eval_dir),
                              "--network", "available" if is_crop else "unavailable", "--question", args.question]))
        return 0
    except Exception as error:
        summary["status"] = "FAILED"
        summary["error"] = str(error)
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    finally:
        write_json(session / "summary.json", summary)


def main(argv=None):
    args = parse_args(argv)
    return run_categories(args) if args.category else run_question(args)


if __name__ == "__main__":
    sys.exit(main())
