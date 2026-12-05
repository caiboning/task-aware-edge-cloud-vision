import argparse
import json
import sys
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.OCR.text_detector import TextDetector


# ==============================
# Test Configuration
# ==============================
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "text_detection_test"
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff"
}


def find_image():
    images = sorted(
        path for path in DATA_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(
            f"No supported images found in {DATA_DIR}"
        )
    return images[0]


def save_annotated_image(detector, image_path, result, output_path):
    image = detector.load_image(image_path)
    annotated_image = detector.draw_regions(
        image,
        result["regions"]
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


def print_result(result):
    print("\n========== Text Detection Result ==========")
    print("Image:", result["image"])
    print("Model:", result["model"])
    print("Backend:", result["backend"])
    print("Device:", result["device"])
    print(
        "Image size:",
        f"{result['image_width']} x {result['image_height']}"
    )
    print("Detected regions:", result["detected_region_count"])

    for index, region in enumerate(result["regions"], start=1):
        print(f"\n---------- Region {index} ----------")
        print("Polygon:", region["polygon"])
        print("Bounding box:", region["bbox"])
        print(f"Confidence: {region['confidence']:.4f}")
        print(f"Width: {region['width']} px")
        print(f"Height: {region['height']} px")
        print(f"Text width: {region['text_width']:.2f} px")
        print(f"Text height: {region['text_height']:.2f} px")
        print(f"Polygon area: {region['polygon_area']:.2f} px²")
        print(f"Bounding box area: {region['bbox_area']} px²")
        print(
            "Polygon area ratio:",
            f"{region['polygon_area_ratio'] * 100:.4f}%"
        )
        print(
            "Bounding box area ratio:",
            f"{region['bbox_area_ratio'] * 100:.4f}%"
        )

    print("\n========== Latency Metrics ==========")
    for name, value in result["latency_metrics"].items():
        print(f"{name}: {value:.3f} ms")

    print("\n========== Payload Metrics ==========")
    for name, value in result["payload_metrics"].items():
        print(f"{name}: {value} bytes")


def main():
    parser = argparse.ArgumentParser(
        description="Test local text region detection."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to the input image."
    )
    args = parser.parse_args()
    image_path = (
        args.image.resolve()
        if args.image is not None
        else find_image()
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    detector = TextDetector()
    result = detector.detect_file(image_path)
    print_result(result)

    json_path = OUTPUT_DIR / f"{image_path.stem}_text_detection.json"
    annotated_path = OUTPUT_DIR / f"{image_path.stem}_text_detection.png"

    json_path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )
    save_annotated_image(
        detector,
        image_path,
        result,
        annotated_path
    )

    print("\n========== Output Files ==========")
    print("JSON result:", json_path)
    print("Annotated image:", annotated_path)


if __name__ == "__main__":
    main()