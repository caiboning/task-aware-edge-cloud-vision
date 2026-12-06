"""Evaluate normalized answer agreement with the DeepSeek baseline."""

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

from toolbar.router import COCO_CLASSES, CLASS_ALIASES, asks_for_ocr


ACCURACY_SCHEMA_VERSION = 2


def valid_accuracy_score(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def accuracy_method_for_task(task_type, semantic_type="", question=""):
    task_type = str(task_type or "").upper()
    semantic_type = str(semantic_type or "").lower()
    if (task_type in {"TEXT", "OCR"} or semantic_type == "ocr"
            or (semantic_type == "attribute" and asks_for_ocr(question))):
        return "word_f1"
    if task_type in {"LIST", "LISTING"} or semantic_type in {"list", "listing"}:
        return "jaccard"
    return "exact_agreement"


NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20,
}


COLORS = {
    "red", "orange", "yellow", "green", "blue", "purple",
    "pink", "brown", "black", "white", "gray", "grey", "silver",
    "gold", "beige", "tan", "maroon", "navy", "cyan", "teal",
}

NO_TARGET = "__no_target__"
NO_READABLE_TEXT = "__no_readable_text__"


def normalize_existence(answer):
    text = str(answer).strip().lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = " ".join(text.split())

    if re.match(r"^(yes|yeah|yep)(\b|$)", text):
        return True

    if re.match(r"^(no|nope)(\b|$)", text):
        return False

    if re.search(r"\bthere does not appear to be\b", text):
        return False

    if re.search(r"\b(there (is|are)|i (can )?see)\b", text):
        if re.search(r"\b(no|not|none|zero)\b", text):
            return False
        return True

    return None


def normalize_counting(answer):
    text = str(answer).strip().lower().replace(",", "")

    if re.search(r"\b(no|none|zero)\b", text) and not re.search(r"\b\d+\b", text):
        return 0

    digits = re.findall(r"\b\d+\b", text)
    if digits:
        return int(digits[0])

    if re.search(r"\bnot a single\b", text):
        return 0
    if re.search(r"\b(?:there is|there appears to be) a single\b", text):
        return 1

    words = re.findall(
        r"\b(?:" + "|".join(NUMBER_WORDS) + r")\b",
        text
    )

    return NUMBER_WORDS[words[0]] if words else None


def normalize_color(answer):
    text = str(answer).strip().lower()

    no_target_patterns = (
        r"\bthere\s+(?:is|are)\s+no\b",
        r"\bno\s+(?:\w+\s+){0,3}(?:detected|found|visible|present)\b",
        r"\b(?:did not|didn't|could not|couldn't|cannot|can't)\s+"
        r"(?:detect|find|see|identify)\s+(?:any\s+)?"
        r"(?:\w+\s+){0,3}\w+\b",
    )
    if any(re.search(pattern, text) for pattern in no_target_patterns):
        return NO_TARGET

    if re.search(r"\b(unclear|unknown|unsure|cannot determine|can't tell)\b", text):
        return None

    if re.search(r"\b(not|isn't|aren't)\b", text):
        return None

    found = {
        "gray" if color == "grey" else color
        for color in re.findall(r"\b[a-z]+\b", text)
        if color in COLORS
    }

    if not found:
        return None

    return "|".join(sorted(found))


def object_name_forms(name):
    """Recognize plural object names in free-form list answers."""
    prefix, separator, word = name.rpartition(" ")
    irregular = {"person": "people", "mouse": "mice", "knife": "knives",
                 "sheep": "sheep", "skis": "skis", "scissors": "scissors"}
    if word in irregular:
        plural = irregular[word]
    elif word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
        plural = word[:-1] + "ies"
    elif word.endswith(("s", "x", "z", "ch", "sh")):
        plural = word + "es"
    else:
        plural = word + "s"
    return {name, prefix + separator + plural}


# Normalize LIST answers to COCO object class sets.
def normalize_list(answer):
    if answer is None:
        return None

    text = str(answer).strip().lower()
    if not text:
        return None

    # Structured cloud LIST answers distinguish an empty set from parse failure.
    structured = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    if structured.startswith("["):
        try:
            values = json.loads(structured)
        except (ValueError, TypeError):
            return None
        if not isinstance(values, list) or any(
            not isinstance(value, str) or value not in COCO_CLASSES
            for value in values
        ):
            return None
        return set(values)

    if re.fullmatch(r"(?:no (?:supported |coco )?objects(?: (?:are |were )?"
                    r"(?:visible|detected|found|present))?|none|nothing)\.?", text):
        return set()

    if re.fullmatch(r"yolo did not detect any supported objects\.?", text):
        return set()

    matches = []

    for class_name in COCO_CLASSES:
        aliases = {form for name in [class_name, *CLASS_ALIASES.get(class_name, [])]
                   for form in object_name_forms(name)}

        for alias in aliases:
            pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"

            matches.extend((m.start(), m.end(), class_name) for m in re.finditer(pattern, text))

    # A teddy bear is not also a bear; a hot dog is not also a dog.
    found = {name for start, end, name in matches
             if not any(other_start <= start and end <= other_end
                        and other_end - other_start > end - start
                        for other_start, other_end, _ in matches)}

    if not found:
        if re.search(
            r"\b(no objects?|nothing|none|empty)\b", text
        ):
            return set()
        return None

    return found


# NEW: Calculate Jaccard similarity for LIST answers.
def list_similarity(pipeline_value, baseline_value):
    union = pipeline_value | baseline_value

    if not union:
        return 1.0

    return len(pipeline_value & baseline_value) / len(union)


def normalize_ocr(answer, preserve_structure=False):
    if answer is None:
        return None

    text = unicodedata.normalize("NFKC", str(answer)).casefold().strip()
    if not text:
        return None

    uncertain_target_patterns = (
        r"\b(?:unable\s+to|cannot|can't|could not|couldn't)\s+"
        r"determine\s+whether\b.*\b(?:visible|present)\b",
        r"\buncertain\s+whether\b.*\b(?:visible|present)\b",
    )
    if any(re.search(pattern, text) for pattern in uncertain_target_patterns):
        return None

    no_text_patterns = (
        r"\bno\s+(?:clearly\s+)?(?:readable|visible)?\s*"
        r"(?:text|words?)\b",
        r"\bthere\s+is\s+no\s+(?:clearly\s+)?(?:readable|visible)?\s*"
        r"(?:text|words?)\b",
        r"\bno\s+(?:readable\s+)?(?:text|words?)\s+can\s+be\s+read\b",
        r"\bno\s+(?:\w+\s+){0,3}(?:text|writing|words?)\s+"
        r"(?:was|were|is|are)?\s*(?:detected|found|visible|readable)\b",
        r"\b(?:did not|didn't|could not|couldn't|cannot|can't)\s+"
        r"(?:detect|find|read)\s+(?:any\s+)?"
        r"(?:visible\s+)?(?:text|writing|words?)\b",
        r"\bnothing\s+(?:is\s+)?readable\b",
        r"\b(?:cannot|can't|unable\s+to)\s+read\s+(?:any\s+)?(?:visible\s+)?text\b",
        r"\b(?:its|the)\s+(?:text|word|writing)\s+"
        r"(?:cannot|can't)\s+be\s+read\b",
        r"\bno\s+(?:\w+\s+){0,3}(?:detected|found|visible|present)\b",
        r"\b(?:did not|didn't|could not|couldn't|cannot|can't)\s+"
        r"(?:detect|find|see|identify)\s+(?:any\s+)?"
        r"(?:\w+\s+){0,3}\w+\b",
    )
    quoted_text = re.search(
        r"\*\*(.+?)\*\*|[\"“]([^\"”]+)[\"”]",
        text
    )
    if quoted_text:
        if preserve_structure:
            # Remove formatting markers without discarding other text
            # or introducing artificial spaces between characters.
            quoted_matches = list(re.finditer(
                r"\*\*(.+?)\*\*|[\"“]([^\"”]+)[\"”]",
                text
            ))

            # Preserve all transcribed segments when the answer consists
            # entirely of quoted or Markdown-formatted text.
            remaining_text = re.sub(
                r"\*\*(.+?)\*\*|[\"“]([^\"”]+)[\"”]",
                "",
                text
            )

            if not remaining_text.strip():
                text = re.sub(
                    r"\*\*(.+?)\*\*|[\"“]([^\"”]+)[\"”]",
                    lambda match: match.group(1) or match.group(2),
                    text
                )

            elif re.search(
                r"\b(?:word|text|label|sign|writing)\b.*?"
                r"\b(?:reads?|says?|is)\b",
                text
            ):
                # Retain quoted transcriptions from explanatory answers.
                text = "".join(
                    match.group(1) or match.group(2)
                    for match in quoted_matches
                ) if len(quoted_matches) == 1 else text

            else:
                # Preserve mixed formatted and unformatted OCR text.
                text = re.sub(
                    r"\*\*(.+?)\*\*|[\"“]([^\"”]+)[\"”]",
                    lambda match: match.group(1) or match.group(2),
                    text
                )

        else:
            text = quoted_text.group(1) or quoted_text.group(2)

    else:
        if any(re.search(pattern, text) for pattern in no_text_patterns):
            return NO_READABLE_TEXT

        if preserve_structure:
            # Do not terminate transcription at internal punctuation,
            # such as decimal points or time separators.
            described_text = re.search(
                r"\b(?:word|text|label|sign|writing)\b.*?"
                r"\b(?:reads?|says?|is)\s*[:=]?\s*"
                r"(.+)$",
                text,
                flags=re.DOTALL
            )

        else:
            described_text = re.search(
                r"\b(?:word|text|label|sign|writing)\b.*?"
                r"\b(?:reads?|says?|is)\s*[:=]?\s*"
                r"(.+?)(?:[,.;!?]|$)",
                text
            )

        if described_text:
            text = described_text.group(1)

    if preserve_structure:
        # Preserve punctuation and existing character boundaries.
        # Normalize only whitespace already present in the answer.
        normalized = " ".join(text.split())

    else:
        # Preserve legacy normalization for historical agreement.
        normalized = " ".join(
            re.findall(r"[^\W_]+", text, flags=re.UNICODE)
        )

    return normalized or None


def normalized_edit_similarity(pipeline_text, baseline_text):
    if (pipeline_text == NO_READABLE_TEXT
            or baseline_text == NO_READABLE_TEXT):
        return float(pipeline_text == baseline_text)

    if not pipeline_text or not baseline_text:
        return 0.0

    if len(pipeline_text) > len(baseline_text):
        pipeline_text, baseline_text = baseline_text, pipeline_text

    previous_row = list(range(len(pipeline_text) + 1))
    for baseline_index, baseline_character in enumerate(baseline_text, start=1):
        current_row = [baseline_index]
        for pipeline_index, pipeline_character in enumerate(
            pipeline_text,
            start=1
        ):
            current_row.append(min(
                current_row[-1] + 1,
                previous_row[pipeline_index] + 1,
                previous_row[pipeline_index - 1]
                + (pipeline_character != baseline_character)
            ))
        previous_row = current_row

    edit_distance = previous_row[-1]
    return 1 - edit_distance / max(len(pipeline_text), len(baseline_text))


# ==============================
# OCR Evaluation Metrics
# ==============================

def character_edit_distance(pipeline_text, baseline_text):
    """Calculate the Levenshtein distance between two normalized texts."""

    if len(pipeline_text) > len(baseline_text):
        pipeline_text, baseline_text = baseline_text, pipeline_text

    previous_row = list(range(len(pipeline_text) + 1))

    for baseline_index, baseline_character in enumerate(
        baseline_text,
        start=1
    ):
        current_row = [baseline_index]

        for pipeline_index, pipeline_character in enumerate(
            pipeline_text,
            start=1
        ):
            current_row.append(min(
                current_row[-1] + 1,
                previous_row[pipeline_index] + 1,
                previous_row[pipeline_index - 1]
                + (pipeline_character != baseline_character)
            ))

        previous_row = current_row

    return previous_row[-1]


def calculate_ocr_metrics(pipeline_value, baseline_value):
    """Calculate additional OCR metrics from normalized answers only."""

    if pipeline_value is None or baseline_value is None:
        return None

    pipeline_has_text = pipeline_value != NO_READABLE_TEXT
    baseline_has_text = baseline_value != NO_READABLE_TEXT

    pipeline_text = pipeline_value if pipeline_has_text else ""
    baseline_text = baseline_value if baseline_has_text else ""

    pipeline_words = Counter(pipeline_text.split())
    baseline_words = Counter(baseline_text.split())

    pipeline_word_count = sum(pipeline_words.values())
    baseline_word_count = sum(baseline_words.values())

    matched_word_count = sum(
        (pipeline_words & baseline_words).values()
    )

    both_no_text = (
        not pipeline_has_text
        and not baseline_has_text
    )

    if both_no_text:
        word_precision = 1.0
        word_recall = 1.0
        word_f1 = 1.0

    else:
        word_precision = (
            matched_word_count / pipeline_word_count
            if pipeline_word_count else 0.0
        )

        word_recall = (
            matched_word_count / baseline_word_count
            if baseline_word_count else 0.0
        )

        word_f1 = (
            2 * word_precision * word_recall
            / (word_precision + word_recall)
            if word_precision + word_recall > 0
            else 0.0
        )

    edit_distance = character_edit_distance(
        pipeline_text,
        baseline_text
    )

    if both_no_text:
        character_error_rate = 0.0

    elif not baseline_text:
        character_error_rate = None

    else:
        character_error_rate = (
            edit_distance / len(baseline_text)
        )

    return {
        "exact_match": int(pipeline_value == baseline_value),
        "word_precision": word_precision,
        "word_recall": word_recall,
        "word_f1": word_f1,
        "character_error_rate": character_error_rate,
        "character_edit_distance": edit_distance,
        "pipeline_character_count": len(pipeline_text),
        "baseline_character_count": len(baseline_text),
        "pipeline_word_count": pipeline_word_count,
        "baseline_word_count": baseline_word_count,
        "matched_word_count": matched_word_count,
        "pipeline_has_text": pipeline_has_text,
        "baseline_has_text": baseline_has_text,
        "text_presence_match": (
            pipeline_has_text == baseline_has_text
        ),
        "both_no_text": both_no_text,
    }


def summarize_ocr_metrics(results):
    """Summarize OCR metrics without changing existing agreement fields."""

    metrics = [
        result["ocr_metrics"]
        for result in results
        if result.get("ocr_metrics") is not None
    ]

    text_only_metrics = [
        metric for metric in metrics
        if not metric["both_no_text"]
    ]

    cer_metrics = [
        metric for metric in metrics
        if metric["character_error_rate"] is not None
    ]

    text_only_cer_metrics = [
        metric for metric in text_only_metrics
        if metric["character_error_rate"] is not None
    ]

    def average_percent(rows, field):
        if not rows:
            return None

        return round(
            sum(row[field] for row in rows)
            / len(rows) * 100,
            2
        )

    return {
        "evaluated_images": len(metrics),

        "text_only_evaluated_images": len(
            text_only_metrics
        ),

        "cer_evaluated_images": len(cer_metrics),

        "cer_not_evaluated_images": (
            len(metrics) - len(cer_metrics)
        ),

        "text_only_cer_evaluated_images": len(
            text_only_cer_metrics
        ),

        "exact_match_percent": average_percent(
            metrics,
            "exact_match"
        ),

        "average_word_precision_percent": average_percent(
            metrics,
            "word_precision"
        ),

        "average_word_recall_percent": average_percent(
            metrics,
            "word_recall"
        ),

        "average_word_f1_percent": average_percent(
            metrics,
            "word_f1"
        ),

        "average_character_error_rate_percent": average_percent(
            cer_metrics,
            "character_error_rate"
        ),

        "text_presence_agreement_percent": average_percent(
            metrics,
            "text_presence_match"
        ),

        "text_only_word_precision_percent": average_percent(
            text_only_metrics,
            "word_precision"
        ),

        "text_only_word_recall_percent": average_percent(
            text_only_metrics,
            "word_recall"
        ),

        "text_only_word_f1_percent": average_percent(
            text_only_metrics,
            "word_f1"
        ),

        "text_only_character_error_rate_percent": average_percent(
            text_only_cer_metrics,
            "character_error_rate"
        ),

        "both_no_text_images": sum(
            metric["both_no_text"]
            for metric in metrics
        ),

        "both_have_text_images": sum(
            metric["pipeline_has_text"]
            and metric["baseline_has_text"]
            for metric in metrics
        ),

        "pipeline_only_text_images": sum(
            metric["pipeline_has_text"]
            and not metric["baseline_has_text"]
            for metric in metrics
        ),

        "baseline_only_text_images": sum(
            metric["baseline_has_text"]
            and not metric["pipeline_has_text"]
            for metric in metrics
        ),
    }


def evaluate_answer(pipeline_result, baseline_result):
    if (pipeline_result.get("status") != "SUCCESS"
            or not baseline_result
            or baseline_result.get("status") != "SUCCESS"):
        return None, None, None

    tasks = pipeline_result.get("task_results", [])
    if len(tasks) != 1:
        return None, None, None

    task = tasks[0]
    task_type = str(
        task.get("semantic_type") or task.get("task_type") or ""
    ).lower()

    question = str(pipeline_result.get("question") or "")

    if task_type == "attribute" and asks_for_ocr(question):
        task_type = "ocr"

    # Complex questions use the same full-image cloud route as the baseline.
    if task_type == "complex" and task.get("route") == "CLOUD_ANSWER":
        return 1, None, None

    if task_type == "existence":
        normalizer = normalize_existence

    elif task_type == "counting":
        normalizer = normalize_counting

    elif task_type == "attribute":
        plan_tasks = pipeline_result.get("task_plan", {}).get("tasks", [])

        attribute = (
            str(plan_tasks[0].get("attribute") or "").lower()
            if len(plan_tasks) == 1 else ""
        )

        if attribute not in {"color", "colour"} and not re.search(
            r"\bcolou?rs?\b", question, re.I
        ):
            return None, None, None

        normalizer = normalize_color

    elif task_type == "ocr":
        pipeline_value = normalize_ocr(task.get("answer", ""))
        baseline_value = normalize_ocr(baseline_result.get("answer", ""))

        if pipeline_value is None or baseline_value is None:
            return None, pipeline_value, baseline_value

        if (pipeline_value == NO_READABLE_TEXT
                or baseline_value == NO_READABLE_TEXT):
            return (
                int(pipeline_value == baseline_value),
                pipeline_value,
                baseline_value
            )

        return (
            normalized_edit_similarity(
                pipeline_value,
                baseline_value
            ),
            pipeline_value,
            baseline_value
        )

    # NEW: LIST is evaluated separately using Jaccard similarity.
    elif task_type in {"listing", "list"}:
        pipeline_value = normalize_list(task.get("answer", ""))
        baseline_value = normalize_list(baseline_result.get("answer", ""))

        if pipeline_value is None or baseline_value is None:
            return None, pipeline_value, baseline_value

        return (
            list_similarity(pipeline_value, baseline_value),
            pipeline_value,
            baseline_value
        )

    else:
        return None, None, None

    pipeline_value = normalizer(task.get("answer", ""))
    baseline_value = normalizer(baseline_result.get("answer", ""))

    if pipeline_value is None or baseline_value is None:
        return None, pipeline_value, baseline_value

    return int(pipeline_value == baseline_value), pipeline_value, baseline_value


def summarize_accuracy_scores(results):
    """Average per-image scores without rounding individual scores."""
    scores = [
        row["accuracy_score"] for row in results
        if row.get("accuracy_score") is not None
    ]
    return {
        "accuracy_evaluated_images": len(scores),
        "accuracy_percent": (
            round(sum(scores) / len(scores) * 100, 2)
            if scores else None
        ),
    }


def evaluate_accuracy_record(pipeline_result, baseline_result):
    """Evaluate one pair using the same primary metrics as the accuracy report."""
    accuracy, pipeline_value, baseline_value = evaluate_answer(
        pipeline_result, baseline_result
    )

    # NEW: Distinguish LIST similarity from exact-match accuracy.
    task_type = str(pipeline_result.get("task_type") or "").upper()
    task_results = pipeline_result.get("task_results", [])
    semantic_type = (
        str(task_results[0].get("semantic_type") or "").lower()
        if len(task_results) == 1 else ""
    )
    is_list = (
        task_type in {"LIST", "LISTING"}
        or semantic_type in {"list", "listing"}
    )
    is_ocr = (
        semantic_type == "ocr"
        or task_type == "TEXT"
        or (
            semantic_type == "attribute"
            and asks_for_ocr(pipeline_result.get("question"))
        )
    )
    compares_ocr_text = (
        is_ocr
        and accuracy is not None
        and pipeline_value != NO_READABLE_TEXT
        and baseline_value != NO_READABLE_TEXT
    )
    uses_similarity = is_list or compares_ocr_text
    agreement = (
        int(accuracy == 1.0)
        if uses_similarity and accuracy is not None
        else accuracy
    )

    # Calculate additional OCR metrics without changing exact agreement.
    ocr_metrics = None

    if (
        is_ocr
        and accuracy is not None
        and isinstance(pipeline_value, str)
        and isinstance(baseline_value, str)
    ):
        # Normalize original answers independently for OCR metrics.
        # Do not reuse legacy values that may contain artificial spaces.
        ocr_pipeline_value = normalize_ocr(
            task_results[0].get("answer", ""),
            preserve_structure=True
        )

        ocr_baseline_value = normalize_ocr(
            baseline_result.get("answer", ""),
            preserve_structure=True
        )

        ocr_metrics = calculate_ocr_metrics(
            ocr_pipeline_value,
            ocr_baseline_value
        )

        if ocr_metrics is not None:
            ocr_metrics["pipeline_normalized"] = (
                ocr_pipeline_value
            )

            ocr_metrics["baseline_normalized"] = (
                ocr_baseline_value
            )

    # Use OCR Word F1 and LIST Jaccard similarity as primary image scores;
    # keep binary agreement for all other task types and historical reporting.
    accuracy_score = (
        ocr_metrics["word_f1"] if ocr_metrics is not None
        else None if is_ocr
        else accuracy if is_list
        else agreement
    )
    return {
        "image": pipeline_result.get("image"),
        "accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
        "evaluation_valid": valid_accuracy_score(accuracy_score),
        "accuracy_score": accuracy_score,
        "accuracy_scoring_method": "word_f1" if is_ocr else "jaccard" if is_list else "exact_agreement",
        "task_type": pipeline_result.get("task_type"),
        "semantic_type": semantic_type,
        "pipeline_answer": pipeline_result.get("answer"),
        "baseline_answer": (
            baseline_result.get("answer")
            if baseline_result else None
        ),
        "pipeline_normalized": (
            sorted(pipeline_value)
            if is_list and isinstance(pipeline_value, set)
            else pipeline_value
        ),
        "baseline_normalized": (
            sorted(baseline_value)
            if is_list and isinstance(baseline_value, set)
            else baseline_value
        ),
        "accuracy": None if uses_similarity else accuracy,
        "agreement": agreement,
        "similarity": accuracy if uses_similarity else None,
        "similarity_metric": (
            "jaccard" if is_list
            else "normalized_edit" if is_ocr
            else None
        ),
        "ocr_metrics": ocr_metrics,
    }


def accuracy_failure_reasons(run, baseline, score=None):
    """Explain unevaluable answers separately from valid wrong answers."""
    reasons = []
    if run.get("status") != "SUCCESS":
        reasons.append("pipeline_failure")
    if baseline is None:
        reasons.append("missing_reference")
    elif baseline.get("status") != "SUCCESS":
        reasons.append("cloud_api_failure")
    if reasons:
        return reasons
    score = score or evaluate_accuracy_record(run, baseline)
    if score["evaluation_valid"]:
        return []
    if len(run.get("task_results", [])) != 1:
        return ["unsupported_task_structure"]
    if score["pipeline_normalized"] is None:
        reasons.append("local_answer_parse_failure")
    if score["baseline_normalized"] is None:
        reasons.append("reference_answer_parse_failure")
    return reasons or ["invalid_accuracy"]


def run_accuracy(output_dir):
    """Compare paired JSON results after both runs have completed."""

    output_dir = Path(output_dir)

    pipeline_results = json.loads(
        (output_dir / "results.json").read_text(encoding="utf-8")
    )

    baseline_results = json.loads(
        (output_dir / "baseline_results.json").read_text(encoding="utf-8")
    )

    baseline_by_image = {
        result["image"]: result
        for result in baseline_results
    }

    results = []

    for pipeline_result in pipeline_results:
        image = pipeline_result["image"]
        baseline_result = baseline_by_image.get(image)

        results.append(evaluate_accuracy_record(pipeline_result, baseline_result))

    evaluated = [
        result for result in results
        if result["agreement"] is not None
    ]

    correct = sum(result["agreement"] for result in evaluated)

    # NEW: Calculate batch average similarity for LIST tasks.
    list_results = [
        result for result in results
        if result["similarity_metric"] == "jaccard"
        and result["similarity"] is not None
    ]
    ocr_results = [
        result for result in results
        if result["similarity_metric"] == "normalized_edit"
        and result["similarity"] is not None
    ]

    summary = {
        "total_images": len(results),
        **summarize_accuracy_scores(results),
        "evaluated_images": len(evaluated),
        "not_evaluated_images": len(results) - len(evaluated),
        "correct_images": correct,
        "incorrect_images": len(evaluated) - correct,
        "agreement_accuracy_percent": (
            round(correct / len(evaluated) * 100, 2)
            if evaluated else None
        ),
        "task_counts": dict(
            Counter(result["task_type"] for result in evaluated)
        ),
        # NEW: LIST similarity summary.
        "list_evaluated_images": len(list_results),
        "average_similarity_percent": (
            round(
                sum(result["similarity"] for result in list_results)
                / len(list_results) * 100,
                2
            )
            if list_results else None
        ),
        "ocr_evaluated_images": len(ocr_results),
        "average_ocr_similarity_percent": (
            round(
                sum(result["similarity"] for result in ocr_results)
                / len(ocr_results) * 100,
                2
            )
            if ocr_results else None
        ),

        # Additional OCR evaluation summary.
        "ocr_metrics": summarize_ocr_metrics(results),
    }

    print("\n========== Cloud Agreement Accuracy ==========")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    return summary, results
