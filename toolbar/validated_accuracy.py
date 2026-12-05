"""Summarize OCR agreement after validation without changing overall scores."""

import json
from collections import Counter
from pathlib import Path

from toolbar.accuracy import run_accuracy, summarize_ocr_metrics, summarize_accuracy_scores


def validation_details(pipeline_result, accuracy_result):
    tasks = pipeline_result.get("task_results") or []
    task = tasks[0] if len(tasks) == 1 else {}
    is_ocr = (
        accuracy_result.get("semantic_type") == "ocr"
        or accuracy_result.get("task_type") == "TEXT"
        or accuracy_result.get("similarity_metric") == "normalized_edit"
    )
    applied = is_ocr and task.get("ocr_validation_applied") is True
    metadata = task.get("ocr_metadata")
    if metadata is None:
        metadata = pipeline_result.get("ocr_metadata")
    metadata = metadata if applied and isinstance(metadata, dict) else {}
    manual_review = metadata.get("manual_review_required") is True
    eligible = (
        applied
        and metadata.get("accuracy_eligible") is True
        and metadata.get("manual_review_required") is False
    )
    if not is_ocr:
        state = "NOT_OCR"
    elif not applied:
        state = "NOT_APPLIED"
    elif manual_review:
        state = "MANUAL_REVIEW"
    elif eligible:
        state = "ELIGIBLE"
    elif metadata.get("accuracy_eligible") is False:
        state = "INELIGIBLE"
    else:
        state = "INVALID_METADATA"
    return {
        "is_ocr": is_ocr,
        "ocr_validation_applied": applied,
        "ocr_validation_status": metadata.get("status"),
        "ocr_validation_reason": metadata.get("reason"),
        "manual_review_required": manual_review,
        "accuracy_eligible": eligible if is_ocr else None,
        "validation_state": state,
        "included_in_validated_accuracy": (
            eligible and accuracy_result.get("accuracy_score") is not None
        ),
    }


def agreement_summary(rows):
    evaluated = [row for row in rows if row.get("agreement") is not None]
    correct = sum(row["agreement"] for row in evaluated)
    similarities = [
        row["similarity"] for row in evaluated
        if row.get("similarity_metric") == "normalized_edit"
        and row.get("similarity") is not None
    ]
    return {
        **summarize_accuracy_scores(rows),
        "evaluated_images": len(evaluated),
        "correct_images": correct,
        "incorrect_images": len(evaluated) - correct,
        "agreement_accuracy_percent": (
            round(correct / len(evaluated) * 100, 2) if evaluated else None
        ),
        "ocr_similarity_evaluated_images": len(similarities),
        "average_ocr_similarity_percent": (
            round(sum(similarities) / len(similarities) * 100, 2)
            if similarities else None
        ),
        "ocr_metrics": summarize_ocr_metrics(evaluated),
    }


def summarize_validated_accuracy(results):
    ocr_rows = [row for row in results if row["is_ocr"]]
    evaluated = [row for row in ocr_rows if row.get("accuracy_score") is not None]
    validated = [row for row in evaluated if row["included_in_validated_accuracy"]]
    applied = [row for row in ocr_rows if row["ocr_validation_applied"]]
    manual_review = [row for row in applied if row["manual_review_required"]]
    excluded = [row for row in evaluated if not row["included_in_validated_accuracy"]]
    return {
        "total_ocr_images": len(ocr_rows),
        "overall_evaluated_images": len(evaluated),
        "applied_images": len(applied),
        "eligible_images": sum(row["accuracy_eligible"] is True for row in ocr_rows),
        "manual_review_images": len(manual_review),
        "manual_review_evaluated_images": sum(
            row.get("accuracy_score") is not None for row in manual_review
        ),
        "excluded_evaluated_images": len(excluded),
        "exclusion_counts": dict(Counter(row["validation_state"] for row in excluded)),
        "validation_state_counts": dict(Counter(row["validation_state"] for row in ocr_rows)),
        "validation_coverage_percent": (
            round(len(validated) / len(evaluated) * 100, 2) if evaluated else None
        ),
        "overall_ocr": agreement_summary(evaluated),
        **agreement_summary(validated),
    }


def write_validated_report(output_dir, summary):
    validated = summary["validated_accuracy"]
    overall_ocr = validated["overall_ocr"]

    def percent(value):
        return f"{value}%" if value is not None else "N/A"

    lines = [
        "OCR Validation Accuracy Report",
        "=" * 30,
        "Reference: DeepSeek answers, not human ground truth.",
        "Overall accuracy includes all evaluable answers.",
        "Validated accuracy includes only eligible, actually validated OCR answers.",
        "Validation is image-level, not word-level verification.",
        "Latency and payload measurements are not filtered by validation eligibility.",
        "",
        "Primary accuracy: OCR Word F1; LIST Jaccard similarity; other tasks use legacy exact agreement.",
        f"Overall accuracy (all tasks): {percent(summary['accuracy_percent'])}",
        f"Overall accuracy evaluated images: {summary['accuracy_evaluated_images']}",
        f"Overall agreement (all tasks): {percent(summary['agreement_accuracy_percent'])}",
        f"Overall evaluated images (all tasks): {summary['evaluated_images']}",
        f"OCR images identified: {validated['total_ocr_images']}",
        f"OCR validation applied: {validated['applied_images']}",
        f"Manual review images: {validated['manual_review_images']}",
        f"Manual review among evaluable OCR images: {validated['manual_review_evaluated_images']}",
        f"Excluded evaluable OCR images: {validated['excluded_evaluated_images']}",
        f"Exclusion reasons: {json.dumps(validated['exclusion_counts'])}",
        f"Validation coverage: {percent(validated['validation_coverage_percent'])}",
        "Coverage denominator: all evaluable OCR images.",
    ]
    for title, group in (("Overall OCR", overall_ocr), ("Validated OCR", validated)):
        lines.extend([
            "",
            title,
            "-" * len(title),
            f"Accuracy (Word F1): {percent(group['accuracy_percent'])}",
            f"Accuracy evaluated images: {group['accuracy_evaluated_images']}",
            f"Evaluated images: {group['evaluated_images']}",
            f"Matched images: {group['correct_images']}",
            f"Mismatched images: {group['incorrect_images']}",
            f"Legacy exact agreement: {percent(group['agreement_accuracy_percent'])}",
            f"Average normalized edit similarity: {percent(group['average_ocr_similarity_percent'])}",
        ])
        for field, value in group["ocr_metrics"].items():
            label = field.replace("_", " ").capitalize()
            display = percent(value) if field.endswith("_percent") else value
            lines.append(f"{label}: {display}")
    (output_dir / "validated_accuracy_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_validated_accuracy(output_dir):
    """Preserve legacy results and add a separate validated OCR subset."""
    output_dir = Path(output_dir)
    summary, results = run_accuracy(output_dir)
    pipeline_results = json.loads(
        (output_dir / "results.json").read_text(encoding="utf-8")
    )
    if len(pipeline_results) != len(results):
        raise ValueError("Pipeline and accuracy result counts do not match.")
    for pipeline_result, result in zip(pipeline_results, results):
        if pipeline_result["image"] != result["image"]:
            raise ValueError("Pipeline and accuracy result order does not match.")
        result.update(validation_details(pipeline_result, result))
    summary["validated_accuracy"] = summarize_validated_accuracy(results)
    for filename, data in (
        ("validated_accuracy_summary.json", summary),
        ("validated_accuracy_results.json", results),
    ):
        (output_dir / filename).write_text(
            json.dumps(data, indent=4, ensure_ascii=False) + "\n",
            encoding="utf-8"
        )
    write_validated_report(output_dir, summary)
    print("\n========== Validated OCR Agreement Accuracy ==========")
    print(json.dumps(summary["validated_accuracy"], indent=4, ensure_ascii=False))
    return summary, results