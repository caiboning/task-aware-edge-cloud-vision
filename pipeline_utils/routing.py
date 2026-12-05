import json
import time

from toolbar import config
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

def create_routing_context(*, network_available=None, allow_unverified_cloud=False):
    """Prepare a fixed performance snapshot outside timed inference."""
    from toolbar.model_profiles import refresh_profiles
    from toolbar.performance_summary import build_performance_profiles

    return {
        "model_profiles": refresh_profiles(),
        "performance_profiles": build_performance_profiles(),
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

    inputs = {
        "decision": decision,
        "model_profiles": context["model_profiles"],
        "device_profile": device,
        "performance_profiles": context["performance_profiles"],
        "question": question,
        "reference_model": DEEPSEEK_MODEL,
        "allow_unverified_cloud": context.get("allow_unverified_cloud", False),
    }

    selection = select_model(**inputs)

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