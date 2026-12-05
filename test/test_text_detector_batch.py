import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.OCR.text_detector import TextDetector, INPUT_SIZE
from toolbar.accuracy import normalize_ocr, NO_READABLE_TEXT


# ==============================
# Test Configuration
# ==============================
DATA_DIR = ROOT / "data" / "coco128" / "images" / "train2017"
OUTPUT_DIR = ROOT / "outputs" / "text_detection_batch"
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff"
}

# ==============================
# Experimental Filtering Thresholds
# ==============================
AREA_THRESHOLDS = (0.0, 0.0005, 0.001, 0.002, 0.005)
HEIGHT_THRESHOLDS = (0.0, 6.0, 8.0, 10.0, 12.0, 16.0)


def find_images(image_dir):
    images = sorted(
        path for path in image_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(
            f"No supported images found in {image_dir}"
        )
    return images


def write_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def load_historical_results(accuracy_path):
    if accuracy_path is None:
        return {}
    if not accuracy_path.is_file():
        raise FileNotFoundError(
            f"Historical accuracy results not found: {accuracy_path}"
        )
    records = json.loads(
        accuracy_path.read_text(encoding="utf-8")
    )
    history = {}
    for record in records:
        image_name = Path(record["image"]).name
        metrics = record.get("ocr_metrics")
        if metrics is None:
            continue
        pipeline_answer = record.get("pipeline_answer")
        baseline_answer = record.get("baseline_answer")
        if not isinstance(pipeline_answer, str):
            continue
        if not isinstance(baseline_answer, str):
            continue
        pipeline_normalized = normalize_ocr(
            pipeline_answer,
            preserve_structure=True
        )
        baseline_normalized = normalize_ocr(
            baseline_answer,
            preserve_structure=True
        )
        if pipeline_normalized is None:
            continue
        if baseline_normalized is None:
            continue
        history[image_name] = {
            "pipeline_answer": pipeline_answer,
            "baseline_answer": baseline_answer,
            "pipeline_has_text": metrics["pipeline_has_text"],
            "baseline_has_text": metrics["baseline_has_text"]
        }
    return history


def save_annotated_image(detector, image_path, regions, output_path):
    image = detector.load_image(image_path)
    annotated_image = detector.draw_regions(
        image,
        regions
    )
    success, encoded_image = cv2.imencode(
        ".png",
        annotated_image
    )
    if not success:
        raise RuntimeError(
            f"Failed to encode annotated image: {output_path}"
        )
    encoded_image.tofile(str(output_path))


def filter_regions(regions, min_area_ratio, min_text_height):
    return [
        region for region in regions
        if region["polygon_area_ratio"] >= min_area_ratio
        and region["text_height"] >= min_text_height
    ]


def summarize_values(values):
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p95": None
        }
    values = np.asarray(values, dtype=np.float64)
    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95))
    }


def calculate_percentage(numerator, denominator):
    if denominator == 0:
        return None
    return round(numerator / denominator * 100.0, 2)


def compare_text_presence(results, history, min_area_ratio, min_text_height):
    comparisons = []
    for result in results:
        image_name = result["image"]
        historical = history.get(image_name)
        if historical is None:
            continue
        valid_regions = filter_regions(
            result["regions"],
            min_area_ratio,
            min_text_height
        )
        detector_has_text = bool(valid_regions)
        pipeline_has_text = historical["pipeline_has_text"]
        baseline_has_text = historical["baseline_has_text"]
        comparisons.append({
            "image": image_name,
            "detected_region_count": result["detected_region_count"],
            "valid_region_count": len(valid_regions),
            "detector_has_text": detector_has_text,
            "pipeline_has_text": pipeline_has_text,
            "baseline_has_text": baseline_has_text,
            "pipeline_answer": historical["pipeline_answer"],
            "baseline_answer": historical["baseline_answer"],
            "detector_pipeline_agreement": (
                detector_has_text == pipeline_has_text
            ),
            "detector_baseline_agreement": (
                detector_has_text == baseline_has_text
            )
        })
    return comparisons


def summarize_text_presence(comparisons, reference):
    reference_key = f"{reference}_has_text"
    true_positive = sum(
        row["detector_has_text"] and row[reference_key]
        for row in comparisons
    )
    false_positive = sum(
        row["detector_has_text"] and not row[reference_key]
        for row in comparisons
    )
    false_negative = sum(
        not row["detector_has_text"] and row[reference_key]
        for row in comparisons
    )
    true_negative = sum(
        not row["detector_has_text"] and not row[reference_key]
        for row in comparisons
    )
    precision = calculate_percentage(
        true_positive,
        true_positive + false_positive
    )
    recall = calculate_percentage(
        true_positive,
        true_positive + false_negative
    )
    f1 = calculate_percentage(
        2 * true_positive,
        2 * true_positive + false_positive + false_negative
    )
    return {
        "evaluated_images": len(comparisons),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision_percent": precision,
        "recall_percent": recall,
        "f1_percent": f1,
        "agreement_percent": calculate_percentage(
            true_positive + true_negative,
            len(comparisons)
        )
    }


def evaluate_filter_thresholds(results, history):
    evaluations = []
    total_regions = sum(
        result["detected_region_count"]
        for result in results
    )
    for min_area_ratio in AREA_THRESHOLDS:
        for min_text_height in HEIGHT_THRESHOLDS:
            valid_region_count = 0
            images_with_valid_regions = 0
            for result in results:
                valid_regions = filter_regions(
                    result["regions"],
                    min_area_ratio,
                    min_text_height
                )
                valid_region_count += len(valid_regions)
                if valid_regions:
                    images_with_valid_regions += 1
            comparisons = compare_text_presence(
                results,
                history,
                min_area_ratio,
                min_text_height
            )
            evaluations.append({
                "min_area_ratio": min_area_ratio,
                "min_area_ratio_percent": min_area_ratio * 100.0,
                "min_text_height": min_text_height,
                "total_regions": total_regions,
                "valid_regions": valid_region_count,
                "filtered_regions": (
                    total_regions - valid_region_count
                ),
                "region_retention_percent": calculate_percentage(
                    valid_region_count,
                    total_regions
                ),
                "images_with_valid_regions": images_with_valid_regions,
                "images_without_valid_regions": (
                    len(results) - images_with_valid_regions
                ),
                "pipeline_comparison": summarize_text_presence(
                    comparisons,
                    "pipeline"
                ),
                "baseline_comparison": summarize_text_presence(
                    comparisons,
                    "baseline"
                )
            })
    return evaluations


def build_summary(results, errors, history, batch_latency_ms):
    all_regions = [
        region
        for result in results
        for region in result["regions"]
    ]
    latency_keys = (
        "model_load_latency_ms",
        "detection_latency_ms",
        "postprocessing_latency_ms",
        "total_latency_ms",
        "image_load_latency_ms",
        "end_to_end_latency_ms"
    )
    payload_keys = (
        "model_static_payload_bytes",
        "image_input_payload_bytes",
        "model_input_tensor_payload_bytes",
        "detection_output_payload_bytes",
        "image_file_payload_bytes"
    )
    latency_summary = {
        key: summarize_values([
            result["latency_metrics"][key]
            for result in results
        ])
        for key in latency_keys
    }
    payload_summary = {
        key: summarize_values([
            result["payload_metrics"][key]
            for result in results
        ])
        for key in payload_keys
    }
    warm_results = [
        result for result in results
        if result["latency_metrics"]["model_load_latency_ms"] == 0.0
    ]
    comparisons = compare_text_presence(
        results,
        history,
        0.0,
        0.0
    )
    return {
        "model": (
            results[0]["model"]
            if results
            else None
        ),
        "input_size": list(INPUT_SIZE),
        "total_images": len(results) + len(errors),
        "successful_images": len(results),
        "failed_images": len(errors),
        "images_with_detected_regions": sum(
            result["detected_region_count"] > 0
            for result in results
        ),
        "images_without_detected_regions": sum(
            result["detected_region_count"] == 0
            for result in results
        ),
        "total_detected_regions": len(all_regions),
        "regions_per_image": summarize_values([
            result["detected_region_count"]
            for result in results
        ]),
        "region_statistics": {
            "confidence": summarize_values([
                region["confidence"]
                for region in all_regions
            ]),
            "text_height": summarize_values([
                region["text_height"]
                for region in all_regions
            ]),
            "polygon_area_ratio_percent": summarize_values([
                region["polygon_area_ratio"] * 100.0
                for region in all_regions
            ])
        },
        "latency_metrics": latency_summary,
        "warm_detection_latency_ms": summarize_values([
            result["latency_metrics"]["detection_latency_ms"]
            for result in warm_results
        ]),
        "warm_end_to_end_latency_ms": summarize_values([
            result["latency_metrics"]["end_to_end_latency_ms"]
            for result in warm_results
        ]),
        "payload_metrics": payload_summary,
        "batch_latency_ms": batch_latency_ms,
        "historical_comparison": {
            "matched_images": len(comparisons),
            "pipeline_comparison": summarize_text_presence(
                comparisons,
                "pipeline"
            ),
            "baseline_comparison": summarize_text_presence(
                comparisons,
                "baseline"
            )
        }
    }


def print_summary(summary, evaluations):
    print("\n========== Batch Text Detection Summary ==========")
    print("Total images:", summary["total_images"])
    print("Successful images:", summary["successful_images"])
    print("Failed images:", summary["failed_images"])
    print(
        "Images with detected regions:",
        summary["images_with_detected_regions"]
    )
    print(
        "Images without detected regions:",
        summary["images_without_detected_regions"]
    )
    print(
        "Total detected regions:",
        summary["total_detected_regions"]
    )

    print("\n========== Latency Metrics ==========")
    for name, metrics in summary["latency_metrics"].items():
        if metrics["mean"] is not None:
            print(
                f"{name}: "
                f"mean={metrics['mean']:.3f} ms, "
                f"p50={metrics['p50']:.3f} ms, "
                f"p95={metrics['p95']:.3f} ms"
            )

    print("\n========== Payload Metrics ==========")
    for name, metrics in summary["payload_metrics"].items():
        if metrics["mean"] is not None:
            print(f"{name}: {metrics['mean']:.2f} bytes")

    print("\n========== Historical Comparison ==========")
    print(json.dumps(
        summary["historical_comparison"],
        indent=4
    ))

    print("\n========== Filtering Threshold Evaluation ==========")
    for evaluation in evaluations:
        pipeline = evaluation["pipeline_comparison"]
        baseline = evaluation["baseline_comparison"]
        print(
            f"Area={evaluation['min_area_ratio_percent']:.2f}% | "
            f"Height={evaluation['min_text_height']:.1f}px | "
            f"Regions={evaluation['valid_regions']} | "
            f"Images={evaluation['images_with_valid_regions']} | "
            f"Pipeline Recall={pipeline['recall_percent']}% | "
            f"Baseline Recall={baseline['recall_percent']}% | "
            f"Baseline F1={baseline['f1_percent']}%"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Batch test local text region detection."
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing input images."
    )
    parser.add_argument(
        "--accuracy-results",
        type=Path,
        default=None,
        help="Historical OCR accuracy_results.json."
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Save annotated detection images."
    )
    args = parser.parse_args()
    image_dir = args.image_dir.resolve()
    images = find_images(image_dir)
    history = load_historical_results(
        args.accuracy_results
    )
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    output_dir = OUTPUT_DIR / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir = output_dir / "annotated_images"
    if args.save_images:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    detector = TextDetector()
    results = []
    errors = []
    annotation_errors = []
    batch_start = time.perf_counter()

    for index, image_path in enumerate(images, start=1):
        try:
            result = detector.detect_file(image_path)
            results.append(result)
            print(
                f"[{index}/{len(images)}] "
                f"{image_path.name} | "
                f"Regions: {result['detected_region_count']} | "
                f"Detection: "
                f"{result['latency_metrics']['detection_latency_ms']:.3f} ms"
            )
        except Exception as exc:
            errors.append({
                "image": image_path.name,
                "error": str(exc)
            })
            print(
                f"[{index}/{len(images)}] "
                f"{image_path.name} | FAILED: {exc}"
            )
            continue
        if args.save_images:
            try:
                relative_path = image_path.relative_to(image_dir)
                annotated_path = (
                    annotated_dir / relative_path
                ).with_suffix(".png")
                annotated_path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )
                save_annotated_image(
                    detector,
                    image_path,
                    result["regions"],
                    annotated_path
                )
            except Exception as exc:
                annotation_errors.append({
                    "image": image_path.name,
                    "error": str(exc)
                })

    batch_latency_ms = (
        time.perf_counter() - batch_start
    ) * 1000.0
    summary = build_summary(
        results,
        errors,
        history,
        batch_latency_ms
    )
    evaluations = evaluate_filter_thresholds(
        results,
        history
    )
    comparisons = compare_text_presence(
        results,
        history,
        0.0,
        0.0
    )
    pipeline_text_missed = [
        row for row in comparisons
        if row["pipeline_has_text"]
        and not row["detector_has_text"]
    ]
    baseline_text_missed = [
        row for row in comparisons
        if row["baseline_has_text"]
        and not row["detector_has_text"]
    ]
    both_text_missed = [
        row for row in comparisons
        if row["pipeline_has_text"]
        and row["baseline_has_text"]
        and not row["detector_has_text"]
    ]
    suspected_false_positives = [
        row for row in comparisons
        if row["detector_has_text"]
        and not row["pipeline_has_text"]
        and not row["baseline_has_text"]
    ]

    write_json(
        output_dir / "text_detection_results.json",
        results
    )
    write_json(
        output_dir / "text_detection_summary.json",
        summary
    )
    write_json(
        output_dir / "filter_threshold_evaluation.json",
        evaluations
    )
    write_json(
        output_dir / "historical_comparison.json",
        comparisons
    )
    write_json(
        output_dir / "pipeline_text_missed.json",
        pipeline_text_missed
    )
    write_json(
        output_dir / "baseline_text_missed.json",
        baseline_text_missed
    )
    write_json(
        output_dir / "both_text_missed.json",
        both_text_missed
    )
    write_json(
        output_dir / "suspected_false_positives.json",
        suspected_false_positives
    )
    write_json(
        output_dir / "errors.json",
        errors
    )
    write_json(
        output_dir / "annotation_errors.json",
        annotation_errors
    )

    print_summary(summary, evaluations)
    print("\n========== Output Directory ==========")
    print(output_dir)


if __name__ == "__main__":
    main()