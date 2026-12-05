import time

from toolbar import config
from toolbar.profiler import json_size_bytes, save_stage_profile
from pipeline_utils.model_manager import get_text_detector


def should_validate_ocr(decision, route, vlm_calls):
    target = str(decision.get("target") or "").strip().casefold()
    return (
        config.OCR_VALIDATION_ENABLED
        and decision["semantic_type"] == "ocr"
        and route == "FULL_IMAGE"
        and vlm_calls > 0
        and target in {"", "image", "picture", "scene", "photo", "null", "none"}
    )


def execute_ocr_validation(image, vlm_answer):
    total_start = time.perf_counter()
    detection_start = total_start
    import cv2
    import numpy as np
    from models.OCR.region_quality import assess_regions
    from models.OCR.ocr_validation import validate_ocr_answer

    detector = get_text_detector()
    bgr_image = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    detection = detector.detect(bgr_image)
    detection_wall_ms = (time.perf_counter() - detection_start) * 1000
    detection_latency = detection["latency_metrics"]
    model_load_ms = detection_latency["model_load_latency_ms"]
    regions = detection["regions"]
    save_stage_profile({
        "stage": "ocr_text_detection",
        "model": detection["model"],
        "model_path": str(detector.model_path),
        "inference_backend": detection["backend"],
        "device": detection["device"],
        **detection["payload_metrics"],
        "region_output_payload_bytes": json_size_bytes(regions),
        "latency_ms": round(detection_wall_ms, 3),
        "model_load_latency_ms": round(model_load_ms, 3),
        "detection_latency_ms": round(detection_latency["detection_latency_ms"], 3),
        "postprocessing_latency_ms": round(detection_latency["postprocessing_latency_ms"], 3),
    })
    assessment_start = time.perf_counter()
    assessment = assess_regions(regions)
    assessment_ms = (time.perf_counter() - assessment_start) * 1000
    save_stage_profile({
        "stage": "ocr_region_assessment",
        "input_payload_bytes": json_size_bytes(regions),
        "output_payload_bytes": json_size_bytes(assessment),
        "latency_ms": round(assessment_ms, 3),
    })
    validation_start = time.perf_counter()
    validation = validate_ocr_answer(vlm_answer, assessment)
    validation_ms = (time.perf_counter() - validation_start) * 1000
    save_stage_profile({
        "stage": "ocr_dual_validation",
        "input_payload_bytes": json_size_bytes({
            "vlm_answer": vlm_answer,
            "region_assessment": assessment,
        }),
        "output_payload_bytes": json_size_bytes(validation),
        "latency_ms": round(validation_ms, 3),
    })
    total_ms = (time.perf_counter() - total_start) * 1000
    return {
        **validation,
        "ocr_region_assessment": assessment,
        "ocr_latency_metrics": {
            "ocr_model_load_latency_ms": model_load_ms,
            "ocr_text_detection_latency_ms": max(0.0, detection_wall_ms - model_load_ms),
            "ocr_region_assessment_latency_ms": assessment_ms,
            "ocr_dual_validation_latency_ms": validation_ms,
            "ocr_total_latency_ms": total_ms,
        },
    }