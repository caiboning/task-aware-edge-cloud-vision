"""Select a routing candidate without running model inference."""

import time

from toolbar.device_router import filter_candidates
from toolbar.performance_summary import valid_number


# ==============================
# Candidate Ranking
# ==============================

def ranking_key(candidate):
    accuracy = candidate.get("estimated_accuracy")
    latency = candidate.get("estimated_latency_ms")
    payload = candidate.get("estimated_payload") or {}

    # Comparison runs may reuse classification and omit its payload.
    full_payload = (
        candidate.get("historical_success_count", 0) > 0
        and candidate.get("latency_sample_count")
        == candidate.get("historical_success_count")
    )

    def cost(field):
        value = payload.get(field) if full_payload else None
        return value if valid_number(value) else float("inf")

    return (
        -accuracy if valid_number(accuracy) and accuracy <= 1 else float("inf"),
        latency if valid_number(latency) else float("inf"),
        cost("network_payload_bytes"),
        cost("runtime_payload_bytes"),
        tuple(sorted(m["model_id"] for m in candidate["models"])),
    )


# ==============================
# Select Eligible Candidate
# ==============================

def select_from_candidates(
    filtered,
    device_profile,
    *,
    allow_unverified_cloud=False,
):
    started = time.perf_counter()

    preferred_route = filtered["preferred_route"]
    constraints = device_profile.get("constraints", {})
    network = device_profile.get("network", {})
    eligible = filtered["eligible_candidates"]

    preferred = [
        c for c in eligible
        if c["route"] == preferred_route
    ]

    cloud = [
        c for c in eligible
        if c["route"] == "CLOUD_ANSWER"
    ]

    selected = None
    status = "NO_FEASIBLE_ROUTE"
    reason = "No candidate satisfies the available constraints"

    if preferred:
        selected = min(preferred, key=ranking_key)
        status = "SELECTED"
        reason = "Best eligible preferred-route candidate by task accuracy, latency, then payload"

    elif cloud:
        selected = min(cloud, key=ranking_key)
        status = "SELECTED"
        reason = "No eligible preferred candidate; verified cloud fallback"

    elif (
        allow_unverified_cloud
        and constraints.get("cloud_allowed") is True
        and network.get("available") is not False
        and constraints.get("latency_budget_ms") is None
        and constraints.get("minimum_agreement") is None
    ):
        # Allow an explicit cloud fallback when historical data is unavailable.
        # Never override a rejected candidate or a hard constraint.
        allowed_unknowns = {
            "Network availability unknown",
            "Historical E2E latency unavailable",
        }

        provisional = [
            c for c in filtered["pending_candidates"]
            if c["route"] == "CLOUD_ANSWER"
            and not c["rejection_reasons"]
            and set(c["unknown_reasons"]).issubset(allowed_unknowns)
        ]

        if provisional:
            selected = min(provisional, key=ranking_key)
            status = "PROVISIONAL_CLOUD"
            reason = "Explicitly allowed unverified cloud fallback"

    return {
        **filtered,

        "selection_status": status,

        "selection_reason": reason,

        "selected_candidate": selected,

        "filtering_latency_ms": filtered["decision_latency_ms"],

        "selection_latency_ms": round(
            (time.perf_counter() - started) * 1000,
            3
        ),
    }


# ==============================
# Device-aware Model Selection
# ==============================

def select_model(
    decision,
    model_profiles,
    device_profile,
    performance_profiles,
    question,
    reference_model=None,
    model_states=None,
    *,
    allow_unverified_cloud=False,
):
    started = time.perf_counter()

    filtered = filter_candidates(
        decision,
        model_profiles,
        device_profile,
        performance_profiles,
        question,
        reference_model=reference_model,
        model_states=model_states,
    )

    result = select_from_candidates(
        filtered,
        device_profile,
        allow_unverified_cloud=allow_unverified_cloud,
    )

    result["decision_latency_ms"] = round(
        (time.perf_counter() - started) * 1000,
        3
    )

    return result
