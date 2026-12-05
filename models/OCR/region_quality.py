# ==============================
# Region Quality Configuration
# ==============================
MIN_TEXT_AREA_RATIO = 0.0005
MIN_TEXT_HEIGHT = 8.0


def assess_region(
    region,
    min_area_ratio=MIN_TEXT_AREA_RATIO,
    min_text_height=MIN_TEXT_HEIGHT
):
    area_ratio = float(region["polygon_area_ratio"])
    text_height = float(region["text_height"])
    rejection_reasons = []
    if area_ratio < min_area_ratio:
        rejection_reasons.append("AREA_TOO_SMALL")
    if text_height < min_text_height:
        rejection_reasons.append("HEIGHT_TOO_SMALL")
    return {
        **region,
        "quality_passed": not rejection_reasons,
        "rejection_reasons": rejection_reasons
    }


def assess_regions(
    regions,
    min_area_ratio=MIN_TEXT_AREA_RATIO,
    min_text_height=MIN_TEXT_HEIGHT
):
    if not 0.0 <= min_area_ratio <= 1.0:
        raise ValueError("Minimum area ratio must be between 0 and 1.")
    if min_text_height < 0.0:
        raise ValueError("Minimum text height must not be negative.")
    assessed_regions = []
    valid_regions = []
    rejected_regions = []
    for index, region in enumerate(regions, start=1):
        assessed_region = assess_region(
            region,
            min_area_ratio,
            min_text_height
        )
        assessed_region["region_id"] = index
        assessed_regions.append(assessed_region)
        if assessed_region["quality_passed"]:
            valid_regions.append(assessed_region)
        else:
            rejected_regions.append(assessed_region)
    if not assessed_regions:
        status = "NO_TEXT_DETECTED"
    elif not valid_regions:
        status = "NO_VALID_REGION"
    else:
        status = "VALID_REGION_DETECTED"
    return {
        "status": status,
        "detected_region_count": len(assessed_regions),
        "valid_region_count": len(valid_regions),
        "rejected_region_count": len(rejected_regions),
        "has_detected_regions": bool(assessed_regions),
        "has_valid_regions": bool(valid_regions),
        "has_rejected_regions": bool(rejected_regions),
        "thresholds": {
            "min_area_ratio": min_area_ratio,
            "min_text_height": min_text_height
        },
        "regions": assessed_regions,
        "valid_regions": valid_regions,
        "rejected_regions": rejected_regions
    }