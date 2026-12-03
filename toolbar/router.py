import re
import time

from toolbar.profiler import json_size_bytes, save_stage_profile

# ==============================
# YOLO COCO Classes
# ==============================

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"
]

# ==============================
# Class Aliases
# ==============================

CLASS_ALIASES = {
    "person": [
        "people", "man", "men", "woman", "women",
        "boy", "girl", "human", "pedestrian"
    ],
    "car": ["cars", "automobile", "automobiles"],
    "bus": ["buses"],
    "truck": ["trucks", "lorry", "lorries"],
    "bicycle": ["bicycles", "bike", "bikes"],
    "motorcycle": ["motorcycles", "motorbike"],
    "dog": ["dogs", "puppy", "puppies"],
    "cat": ["cats", "kitten", "kittens"],
    "zebra": ["zebras"],
    "horse": ["horses"],
    "bird": ["birds"],
    "chair": ["chairs"],
    "bottle": ["bottles"],
    "laptop": ["laptops"],
    "cell phone": ["phone", "phones", "mobile phone"],
    "tv": ["television", "televisions"],
    "refrigerator": ["fridge", "fridges"]
}

OCR_INTENT_PATTERN = re.compile(
    r"\b(?:ocr|text|words?|writing|written|transcrib\w*|read|reads|says?)\b",
    re.IGNORECASE
)


# ==============================
# Text Utilities
# ==============================

def normalize_question(question):
    return re.sub(
        r"\s+",
        " ",
        question.lower()
    ).strip()


def contains_phrase(text, phrase):
    pattern = (
        r"(?<!\w)"
        + re.escape(phrase)
        + r"(?!\w)"
    )
    return re.search(pattern, text) is not None


def parse_presence_answer(answer):
    match = re.match(
        r"^\s*(yes|no|uncertain)\b",
        str(answer),
        re.IGNORECASE
    )
    if not match:
        return None

    value = match.group(1).lower()
    if value == "yes":
        return True
    if value == "no":
        return False
    return None


def asks_for_ocr(question):
    return bool(OCR_INTENT_PATTERN.search(str(question or "")))


# ==============================
# Target Recognition
# ==============================

def find_target_class(question, detections=None):
    """
    Identify a COCO target class from
    the target description produced by Qwen.

    Returns:
        class name if exactly one class is matched
        None otherwise
    """

    q = normalize_question(question)
    matches = set()

    for class_name in COCO_CLASSES:

        aliases = [class_name]
        aliases.extend(CLASS_ALIASES.get(class_name, []))

        for alias in aliases:

            if contains_phrase(q, alias):
                matches.add(class_name)
                break

    if len(matches) == 1:
        return next(iter(matches))

    return None


# ==============================
# Semantic Task Router
# ==============================

def route_task(task, detections=None, question=None):
    """
    Map one Qwen task to the existing
    pipeline route names.

    Input:
        {
            "task_type": str,
            "target": str | None,
            "attribute": str | None
        }

    Returns:
        {
            "route": str,
            "task_type": str,
            "target_class": str | None,
            "target": str | None,
            "attribute": str | None,
            "semantic_type": str
        }
    """

    if not isinstance(task, dict):
        raise TypeError(
            "route_task expects a Qwen task dictionary"
        )

    started = time.perf_counter()
    kind = task.get("task_type")
    if kind not in (
        "existence",
        "counting",
        "listing",
        "attribute",
        "ocr",
        "complex"
    ):
        kind = "complex"

    target = task.get("target")
    attribute = task.get("attribute")

    target_class = find_target_class(
        str(target or "")
    )

    uses_question = target_class is None and question and kind in (
        "existence",
        "counting",
        "ocr"
    )
    if uses_question:
        target_class = find_target_class(question)

    if kind in ("existence", "counting", "listing"):

        normalized_target = normalize_question(str(target or ""))
        general = (
            target is None
            or normalized_target in {
                "image",
                "picture",
                "scene",
                "object",
                "objects",
                "item",
                "items",
                "all objects",
                "everything"
            }
            or (
                kind == "listing"
                and re.fullmatch(
                    r"(?:(?:all|the)\s+)?"
                    r"(?:objects?|items?|things?)"
                    r"(?:\s+in\s+(?:(?:the|this)\s+)?"
                    r"(?:image|picture|photo|scene))?",
                    normalized_target
                ) is not None
            )
        )

        if kind == "listing" and general:
            route = "DETECTIONS"
            task_type = "LIST"

        elif target_class is None:
            route = "CLOUD_ANSWER"
            task_type = kind.upper()

        else:
            route = "DETECTIONS"
            task_type = {
                "existence": "EXISTENCE",
                "counting": "COUNT",
                "listing": "LIST"
            }[kind]

    elif kind == "attribute":

        if target_class:
            route = "CROP"
        else:
            route = "FULL_IMAGE"

        task_type = "ATTRIBUTE"

    elif kind == "ocr":

        route = "CROP" if target_class else "FULL_IMAGE"
        task_type = "TEXT"

    elif kind == "complex":

        route = "CLOUD_ANSWER"
        task_type = "COMPLEX"

    else:

        route = "CLOUD_ANSWER"
        task_type = "COMPLEX"

    decision = {
        "route": route,
        "task_type": task_type,
        "target_class": target_class,
        "target": target,
        "attribute": attribute,
        "semantic_type": kind
    }

    latency_ms = (time.perf_counter() - started) * 1000
    payload = {"task": task}
    if uses_question:
        payload["question"] = question

    save_stage_profile({
        "stage": "router_decision",
        "route": route,
        "input_payload_bytes": json_size_bytes(payload),
        "output_payload_bytes": json_size_bytes(decision),
        "latency_ms": round(latency_ms, 3)
    })
    return decision