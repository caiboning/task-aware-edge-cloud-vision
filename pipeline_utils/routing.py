import json
import time
from pathlib import Path

from toolbar import config
from toolbar.calibration_categories import CROP_CATEGORIES, LOCAL_CATEGORIES
from toolbar.logger import get_logger
from toolbar.payload_totals import model_key
from toolbar.router import route_task
from models.DEEPSEEK.deepseek import DEEPSEEK_MODEL

logger = get_logger()

def route_models(requested_route, route):
    """Return the answering/inference models used for a task route."""

    if requested_route == "CROP" and route == "CROP":
        return ["YOLO", "Cloud (DeepSeek)"]
    if requested_route == "CROP" and route == "CLOUD_ANSWER":
        return ["YOLO", "Cloud (DeepSeek)"]
    if route == "DETECTIONS":
        return ["YOLO"]
    if route == "CLOUD_ANSWER":
        return ["Cloud (DeepSeek)"]
    if route == "FULL_IMAGE":
        return ["SmolVLM"]
    return []

CATEGORY_BY_ROUTE = {(task, route): category
                     for category, (task, route, _) in LOCAL_CATEGORIES.items()}


def load_calibration_profiles(profile_dir):
    """Load published category snapshots or an explicitly supplied legacy history."""
    from toolbar.performance_summary import build_performance_profiles

    root = Path(profile_dir)

    def read(directory):
        path = directory / "model_profiles.json"
        return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}

    direct = read(root)
    category_root = root / "categories" if (root / "categories").is_dir() else root
    snapshots = {}
    for category, (task_type, route, backend) in LOCAL_CATEGORIES.items():
        directory = root if direct.get("category") == category else category_root / category
        data = direct if directory == root else read(directory)
        if not data:
            continue
        if data.get("calibration_status", "COMPLETE") != "COMPLETE":
            logger.warning("Incomplete %s calibration at %s; finish calibration before routing", category, directory)
            continue
        if "category" not in data:
            logger.warning("Unpublished %s history at %s; rerun jetson_validate.py "
                           "--category %s --stage calibrate", category, directory, category)
            continue
        if (data.get("category"), data.get("task_type"), data.get("route")) != (
                category, task_type, route):
            raise ValueError(f"Invalid {category} calibration: {directory}")
        # Publication adds category tags. Never mix another route/category's evidence.
        history = {
            "category": category,
            "compatibility": data.get("compatibility", {}),
            "pipeline_runs": [r for r in data.get("pipeline_runs", [])
                              if r.get("category") == category
                              and r.get("task_type") == task_type
                              and r.get("requested_route" if category in CROP_CATEGORIES else "route") == route],
            "stage_profiles": [r for r in data.get("stage_profiles", [])
                               if r.get("category") == category
                               and r.get("inference_backend") == backend],
        }
        snapshots[category] = {
            **build_performance_profiles(history),
            "calibration_category": category,
            "calibration": {"category": category, "profile_dir": str(directory.resolve()),
                            "memory_scope": "category_max",
                            "benchmark_questions": data.get("benchmark_questions", [])},
        }
        logger.info("Loaded %s calibration: %s", category, directory)
    # A direct category must not leak into other task routes as a legacy profile.
    manifest_path = root / "calibration_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig")) if manifest_path.is_file() else {}
    if not direct.get("category") and manifest.get("category") in LOCAL_CATEGORIES and manifest.get("status") != "COMPLETE":
        raise ValueError(f"Incomplete calibration: {root}")
    if not direct.get("category") and manifest.get("category") in CROP_CATEGORIES:
        if manifest.get("status") != "COMPLETE":
            raise ValueError(f"Incomplete crop calibration: {root}")
        legacy = build_performance_profiles(direct, category=manifest["category"],
                                            reference_model=manifest["environment"]["reference_model"])
        legacy["calibration"] = {"category": manifest["category"], "profile_dir": str(root.resolve()),
                                 "memory_scope": "exact_question", "benchmark_questions": [manifest["question"]]}
    else:
        legacy = build_performance_profiles(direct if not direct.get("category") else {})
    return legacy, snapshots


def create_routing_context(*, network_available=None, allow_unverified_cloud=False, profile_dir=None):
    """Prepare a fixed performance snapshot outside timed inference."""
    from toolbar.model_profiles import refresh_profiles

    performance, categories = load_calibration_profiles(profile_dir or config.OUTPUT_DIR)
    return {
        "model_profiles": refresh_profiles(),
        "performance_profiles": performance,
        "category_profiles": categories,
        "network_available": network_available,
        "allow_unverified_cloud": allow_unverified_cloud,
    }


def choose_device_route(decision, question, context):
    """Select a route before loading or executing its answering model."""
    import os
    from toolbar.device_profiles import collect_device_profile
    from toolbar.model_selection import select_model
    from toolbar.profiler import json_size_bytes, save_stage_profile

    started = time.perf_counter()
    device = collect_device_profile()

    device["network"]["available"] = context.get("network_available")

    if not os.getenv("DEEPSEEK_API_KEY"):
        device["constraints"]["cloud_allowed"] = False

    category = CATEGORY_BY_ROUTE.get((decision["task_type"], decision["route"]))
    performance = context.get("category_profiles", {}).get(category, context["performance_profiles"])

    inputs = {
        "decision": decision,
        "model_profiles": context["model_profiles"],
        "device_profile": device,
        "performance_profiles": performance,
        "question": question,
        "reference_model": DEEPSEEK_MODEL,
        "allow_unverified_cloud": context.get("allow_unverified_cloud", False),
    }

    selection = select_model(**inputs)
    if "calibration" in performance:
        selection["calibration"] = performance["calibration"]

    input_bytes = json_size_bytes(inputs)
    output_bytes = json_size_bytes(selection)

    save_stage_profile({
        "stage": "device_router_decision",
        "input_payload_bytes": input_bytes,
        "output_payload_bytes": output_bytes,
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        "selection": selection,
    })

    if selection["selected_candidate"] is None:
        logger.warning("DEVICE ROUTING | %s", json.dumps(selection))
        raise RuntimeError(selection["selection_status"])

    return selection

def plan_routes(task_plan, question, routing_context, yolo_model):
    router_start = time.perf_counter()

    decisions = [
        route_task(task, question=question)
        for task in task_plan["tasks"]
    ]

    selection = None
    vlm_model_id = None

    if routing_context is not None:
        if len(decisions) != 1:
            raise ValueError("Device-aware routing currently requires one semantic task.")

        decision = decisions[0]
        selection = choose_device_route(decision, question, routing_context)
        selected = selection["selected_candidate"]

        decision["requested_route"] = decision["route"]
        decision["route"] = selected["route"]

        for model in selected["models"]:
            model_id = model["model_id"]
            backend = model["inference_backend"]

            if backend == "ncnn":
                paths = (config.YOLO_MODEL, *config.YOLO_COMPARISON_MODELS)

                matches = [
                    p for p in paths
                    if model_key({
                        "stage": "yolo_detection",
                        "model": p.name
                    }) == model_id
                ]

                if len(matches) != 1:
                    raise RuntimeError(f"No unique YOLO path for {model_id}")

                yolo_model = matches[0]

            elif backend == "ollama":
                vlm_model_id = model_id

            elif backend == "http_api" and model_id != DEEPSEEK_MODEL:
                raise RuntimeError(f"Cloud model does not match configured API model: {model_id}")

    router_latency = (
        time.perf_counter() - router_start
    )
    return decisions, selection, vlm_model_id, yolo_model, router_latency
