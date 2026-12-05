from toolbar.accuracy import normalize_ocr, NO_READABLE_TEXT
from models.OCR.text_quality import filter_ocr_answer


# ==============================
# OCR Validation Configuration
# ==============================
NO_READABLE_TEXT_ANSWER = "No readable text."


def validate_ocr_answer(vlm_answer, region_assessment):
    detected_region_count = region_assessment["detected_region_count"]
    valid_region_count = region_assessment["valid_region_count"]
    rejected_region_count = region_assessment["rejected_region_count"]
    has_detected_regions = region_assessment["has_detected_regions"]
    has_valid_regions = region_assessment["has_valid_regions"]
    original_vlm_answer = vlm_answer
    vlm_answer = filter_ocr_answer(vlm_answer)
    fragments_filtered = vlm_answer != original_vlm_answer
    normalized_answer = (
        normalize_ocr(vlm_answer, preserve_structure=True)
        if isinstance(vlm_answer, str) and vlm_answer.strip()
        else None
    )
    vlm_has_text = (
        normalized_answer is not None
        and normalized_answer != NO_READABLE_TEXT
        and bool(normalized_answer.strip())
    )
    answer = vlm_answer
    manual_review_required = False
    accuracy_eligible = True
    reason = None
    if normalized_answer is None or not normalized_answer.strip():
        status = "OCR_RECOGNITION_FAILED"
        manual_review_required = True
        accuracy_eligible = False
        reason = "INVALID_VLM_ANSWER"
    elif not vlm_has_text:
        status = "NO_READABLE_TEXT"
        answer = NO_READABLE_TEXT_ANSWER
        if fragments_filtered:
            reason = "ISOLATED_LETTER_FRAGMENTS"
        elif has_valid_regions:
            reason = "VLM_FOUND_NO_READABLE_TEXT"
        elif has_detected_regions:
            reason = "ALL_REGIONS_REJECTED"
        else:
            reason = "NO_TEXT_DETECTED"
    elif not has_valid_regions:
        status = "UNVERIFIED_TEXT"
        manual_review_required = True
        accuracy_eligible = False
        if has_detected_regions:
            reason = "ALL_REGIONS_REJECTED"
        else:
            reason = "NO_TEXT_DETECTED"
    else:
        status = "REGION_SUPPORTED_TEXT"
        reason = "VALID_TEXT_REGION_DETECTED"
    return {
        "answer": answer,
        "ocr_metadata": {
            "status": status,
            "manual_review_required": manual_review_required,
            "accuracy_eligible": accuracy_eligible,
            "reason": reason,
            "vlm_has_text": vlm_has_text,
            "has_detected_regions": has_detected_regions,
            "has_valid_regions": has_valid_regions,
            "detected_region_count": detected_region_count,
            "valid_region_count": valid_region_count,
            "rejected_region_count": rejected_region_count,
            "region_assessment_status": region_assessment["status"],
            "validation_level": "IMAGE_LEVEL",
            "original_vlm_answer": original_vlm_answer,
            "text_fragments_filtered": fragments_filtered
        }
    }