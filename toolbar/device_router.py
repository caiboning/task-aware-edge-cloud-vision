"""Filter routing candidates using model, device and performance profiles."""

import time
from toolbar.accuracy import ACCURACY_SCHEMA_VERSION, accuracy_method_for_task, valid_accuracy_score

from toolbar.performance_summary import (
    query_routes,
    query_memory,
    valid_number,
)


# ==============================
# Task Compatibility
# ==============================

def supports_task(model, task_type, localization=False):
    field = (
        "localization_task_types"
        if localization
        else "supported_task_types"
    )

    return task_type in model.get(field, [])


# ==============================
# Candidate Generation
# ==============================

def generate_candidates(decision, model_profiles):
    task_type = decision["task_type"]
    preferred_route = decision["route"]

    candidates = []

    # Ignore compatibility aliases.
    models = [
        model for model in model_profiles.values()
        if not model.get("is_alias")
    ]

    detectors = [
        model for model in models
        if model.get("model_type") == "detector"
    ]

    vlms = [
        model for model in models
        if model.get("model_type") == "vlm"
    ]

    clouds = [
        model for model in models
        if model.get("model_type") == "cloud"
    ]

    # Normalize legacy cloud task names for compatibility checks.
    supported_task = {
        "COUNTING": "COUNT",
        "LISTING": "LIST",
    }.get(task_type, task_type)

    clouds = [
        model for model in clouds
        if supports_task(model, supported_task)
    ]

    def add(route, *selected_models):
        candidates.append({
            "route": route,
            "task_type": task_type,
            "preferred_route": route == preferred_route,
            "models": [
                {
                    "model_id": model["model_id"],
                    "inference_backend": model["inference_backend"],
                }
                for model in selected_models
            ],
        })

    # Preserve the semantic constraints of the task-aware router.
    if preferred_route == "DETECTIONS":
        for model in detectors:
            if supports_task(model, supported_task):
                add("DETECTIONS", model)

    elif preferred_route == "FULL_IMAGE":
        for model in vlms:
            if supports_task(model, supported_task):
                add("FULL_IMAGE", model)

    elif preferred_route == "CROP":
        for detector in detectors:
            if supports_task(
                detector,
                supported_task,
                localization=True
            ):
                for cloud in clouds:
                    add("CROP", detector, cloud)

    # Full-image cloud routing remains a fallback candidate.
    for cloud in clouds:
        add("CLOUD_ANSWER", cloud)

    return candidates


# ==============================
# Historical Route Performance
# ==============================

def model_signature(models):
    return tuple(sorted(
        (
            model["model_id"],
            model["inference_backend"],
        )
        for model in models
    ))


def find_route_profile(
    candidate,
    device_id,
    performance_profiles,
):
    profiles = query_routes(
        performance_profiles,
        device_id,
        candidate["task_type"],
    )

    signature = model_signature(candidate["models"])

    matches = [
        profile for profile in profiles
        if (
            profile["route"] == candidate["route"]
            and model_signature(profile["models"]) == signature
        )
    ]

    return matches[0] if len(matches) == 1 else {}


def estimate_accuracy(profile, reference_model, scoring_method):
    """Read Word F1 for crop OCR and Validated F1 for local VLM OCR."""
    is_crop_ocr = profile.get("task_type") == "TEXT" and profile.get("route") == "CROP"
    expected_basis = None if is_crop_ocr else "validated_f1"
    matches = [entry for entry in profile.get("accuracy", [])
               if reference_model is not None and entry.get("reference_models") == [reference_model]
               and entry.get("accuracy_scoring_method") == scoring_method
               and entry.get("accuracy_schema_version") == ACCURACY_SCHEMA_VERSION
               and (scoring_method != "word_f1" or entry.get("accuracy_basis") == expected_basis)
               and valid_accuracy_score(entry.get("mean")) and entry.get("count", 0) > 0]
    return (matches[0]["mean"], matches[0]["count"]) if len(matches) == 1 else (None, 0)


def estimate_agreement(profile, reference_model):
    """Legacy diagnostics only; not used to rank or filter candidates."""
    if reference_model is None:
        return None, 0

    matches = [
        entry
        for entry in profile.get("cloud_agreement", [])
        if entry["reference_models"] == [reference_model]
        and valid_number(entry.get("rate"))
        and entry["rate"] <= 1
        and entry.get("count", 0) > 0
    ]

    if len(matches) != 1:
        return None, 0

    return matches[0]["rate"], matches[0]["count"]


# ==============================
# Historical Memory Performance
# ==============================

def estimate_memory(
    model,
    device_id,
    question,
    performance_profiles,
    model_state,
):
    profiles = query_memory(
        performance_profiles,
        device_id,
        model["model_id"],
        model["inference_backend"],
        question,
        model_state,
    )

    values = [
        profile["observed_additional_memory_bytes"].get("max")
        for profile in profiles
        if profile["observed_additional_memory_bytes"].get("count", 0) > 0
    ]

    values = [
        value for value in values
        if valid_number(value)
    ]

    return max(values) if values else None


# ==============================
# Candidate Evaluation
# ==============================

def evaluate_candidate(
    candidate,
    model_profiles,
    device_profile,
    performance_profiles,
    question,
    reference_model=None,
    model_states=None,
    scoring_method=None,
):
    rejected = []
    unknown = []

    model_states = model_states or {}

    constraints = device_profile.get("constraints", {})
    dependencies = device_profile.get("backend_dependencies", {})
    network = device_profile.get("network", {})

    device_id = device_profile.get("device_id")

    local_memory = []
    memory_details = []

    # ------------------------------
    # Model and Backend Compatibility
    # ------------------------------

    for model in candidate["models"]:
        model_id = model["model_id"]
        backend = model["inference_backend"]

        profile = model_profiles[model_id]

        required_packages = dependencies.get(backend)

        if not required_packages:
            unknown.append(
                f"{model_id}: backend dependencies unknown"
            )

        elif any(
            value is False
            for value in required_packages.values()
        ):
            rejected.append(
                f"{model_id}: missing backend dependencies"
            )

        elif not all(
            value is True
            for value in required_packages.values()
        ):
            unknown.append(
                f"{model_id}: backend dependencies unknown"
            )

        if profile.get("execution_location") == "cloud":
            continue

        if profile.get("local_files_available") is not True:
            rejected.append(
                f"{model_id}: local model files not confirmed"
            )

        # ------------------------------
        # Local Memory Requirement
        # ------------------------------

        # Use cold measurements unless residency is confirmed.
        model_state = model_states.get(model_id, "cold")

        required_memory = estimate_memory(
            model,
            device_id,
            question,
            performance_profiles,
            model_state,
        )

        memory_details.append({
            "model_id": model_id,
            "model_state": model_state,
            "estimated_memory_bytes": required_memory,
        })

        local_memory.append(required_memory)

        if required_memory is None:
            unknown.append(
                f"{model_id}: historical memory unavailable"
            )

        # System RAM measurements alone cannot establish
        # independent GPU memory requirements on a PC.
        if (
            backend == "ollama"
            and device_profile.get("shared_memory") is not True
        ):
            unknown.append(
                f"{model_id}: GPU memory requirement unverified"
            )

    # Each currently supported route uses at most one local
    # execution model after question classification.
    if len(local_memory) > 1:
        estimated_memory = None
        unknown.append(
            "Combined local memory requirement unavailable"
        )

    elif local_memory:
        estimated_memory = local_memory[0]

    else:
        # No additional local model, not zero total edge memory.
        estimated_memory = 0

    memory_budget = constraints.get("memory_budget_bytes")

    if local_memory and not valid_number(memory_budget):
        unknown.append("Memory budget unavailable")

    elif (
        valid_number(estimated_memory)
        and valid_number(memory_budget)
        and estimated_memory > memory_budget
    ):
        rejected.append("Memory budget exceeded")

    # ------------------------------
    # Network Constraints
    # ------------------------------

    uses_cloud = candidate["route"] in {
        "CROP",
        "CLOUD_ANSWER",
    }

    if uses_cloud:

        if constraints.get("cloud_allowed") is False:
            rejected.append("Cloud routing disabled")

        if network.get("available") is False:
            rejected.append("Network unavailable")

        elif network.get("available") is not True:
            unknown.append("Network availability unknown")

    # ------------------------------
    # Historical Performance
    # ------------------------------

    historical = find_route_profile(
        candidate,
        device_id,
        performance_profiles,
    )

    latency_profile = historical.get(
        "end_to_end_latency_ms", {}
    )

    estimated_latency = latency_profile.get("p95")
    latency_budget = constraints.get("latency_budget_ms")

    if not valid_number(estimated_latency):
        estimated_latency = None
        unknown.append("Historical E2E latency unavailable")

    elif (
        valid_number(latency_budget)
        and estimated_latency > latency_budget
    ):
        rejected.append("Latency budget exceeded")

    method = scoring_method or accuracy_method_for_task(candidate["task_type"], question=question)
    accuracy, accuracy_count = estimate_accuracy(historical, reference_model, method)
    agreement, agreement_count = estimate_agreement(historical, reference_model)

    minimum_agreement = constraints.get(
        "minimum_agreement"
    )

    if accuracy is None:
        if (
            minimum_agreement is not None
            or not uses_cloud
        ):
            unknown.append("Historical accuracy unavailable; recalculate accuracy from paired results")

    elif (
        minimum_agreement is not None
        and accuracy < minimum_agreement
    ):
        rejected.append("Minimum accuracy not satisfied")

    # ------------------------------
    # Payload Estimates
    # ------------------------------

    payload = historical.get("payload", {})

    estimated_payload = {
        field: payload.get(field, {}).get("mean")
        for field in (
            "static_payload_bytes",
            "runtime_payload_bytes",
            "network_payload_bytes",
            "total_payload_bytes",
        )
    }

    # ------------------------------
    # Final Candidate Status
    # ------------------------------

    if rejected:
        status = "REJECTED"

    elif unknown:
        status = "PENDING"

    else:
        status = "ELIGIBLE"

    return {
        **candidate,

        "status": status,

        "rejection_reasons": rejected,

        "unknown_reasons": unknown,

        "estimated_memory_bytes": estimated_memory,

        "memory_details": memory_details,

        "estimated_latency_ms": estimated_latency,

        "latency_sample_count": latency_profile.get(
            "count", 0
        ),

        "estimated_agreement": agreement,
        "estimated_accuracy": accuracy,
        "accuracy_scoring_method": method,
        "accuracy_sample_count": accuracy_count,
        "accuracy_recalculation_required_count": historical.get("accuracy_recalculation_required_count", 0),
        "calibrated_execution_routes": historical.get("observed_execution_routes", []),

        "agreement_sample_count": agreement_count,

        "estimated_payload": estimated_payload,

        "historical_run_count": historical.get(
            "run_count", 0
        ),

        "historical_success_count": historical.get(
            "success_count", 0
        ),
    }


# ==============================
# Candidate Filtering
# ==============================

def filter_candidates(
    decision,
    model_profiles,
    device_profile,
    performance_profiles,
    question,
    reference_model=None,
    model_states=None,
):
    started = time.perf_counter()

    if reference_model is None:
        cloud_models = [
            model["model_id"]
            for model in model_profiles.values()
            if model.get("model_type") == "cloud"
            and not model.get("is_alias")
        ]

        if len(cloud_models) == 1:
            reference_model = cloud_models[0]

    candidates = generate_candidates(
        decision,
        model_profiles,
    )

    evaluated = [
        evaluate_candidate(
            candidate,
            model_profiles,
            device_profile,
            performance_profiles,
            question,
            reference_model=reference_model,
            model_states=model_states,
            scoring_method=accuracy_method_for_task(decision["task_type"], decision.get("semantic_type"), question),
        )
        for candidate in candidates
    ]

    return {
        "task_type": decision["task_type"],

        "preferred_route": decision["route"],

        "device_id": device_profile.get("device_id"),

        "reference_model": reference_model,

        "candidates": evaluated,

        "eligible_candidates": [
            candidate for candidate in evaluated
            if candidate["status"] == "ELIGIBLE"
        ],

        "pending_candidates": [
            candidate for candidate in evaluated
            if candidate["status"] == "PENDING"
        ],

        "rejected_candidates": [
            candidate for candidate in evaluated
            if candidate["status"] == "REJECTED"
        ],

        "decision_latency_ms": round(
            (time.perf_counter() - started) * 1000,
            3
        ),
    }
