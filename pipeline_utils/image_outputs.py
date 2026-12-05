from toolbar import config

# ==============================
# Save YOLO Visualization
# ==============================

def save_yolo_visualization(
    raw_result,
    relative_path
):

    output_path = (
        config.PIPELINE_YOLO_DIR
        / relative_path.parent
        / (
            f"{relative_path.stem}_"
            f"{relative_path.suffix[1:]}_yolo.jpg"
        )
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Ultralytics plot() returns a BGR ndarray
    import cv2

    annotated = raw_result.plot()

    if not cv2.imwrite(
        str(output_path),
        annotated
    ):
        raise OSError(
            f"Failed to save YOLO image: {output_path}"
        )

    return str(output_path)


# ==============================
# Save Crops
# ==============================

def save_crops(crops, relative_path):
    """
    Save every eligible class-specific crop.
    """

    saved_paths = {}

    for class_name, cropped in crops.items():

        safe_class = class_name.replace(
            " ", "_"
        )

        output_path = (
            config.PIPELINE_CROP_DIR
            / relative_path.parent
            / (
                f"{relative_path.stem}_"
                f"{relative_path.suffix[1:]}_"
                f"{safe_class}_crop.jpg"
            )
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cropped.save(
            output_path,
            format="JPEG",
            quality=config.IMAGE_QUALITY
        )

        saved_paths[class_name] = str(output_path)

    return saved_paths