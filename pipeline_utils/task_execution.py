import re
import time

from toolbar import config
from toolbar.calibration_categories import CROP_CATEGORIES
from toolbar.logger import get_logger
from toolbar.router import parse_presence_answer
from toolbar.detection_answer import (
    answer_detection,
    answer_missing_target
)
from models.SmolVLM.vlm import ask_vlm
from models.DEEPSEEK.deepseek import ask_deepseek
from pipeline_utils.routing import route_models
from pipeline_utils.ocr_execution import should_validate_ocr, execute_ocr_validation
from models.OCR.text_quality import filter_ocr_answer

logger = get_logger()

def execute_tasks(
    decisions, question, image, detections, crops, crop_paths,
    relative_path, routing_context, selection, vlm_model_id
):
    task_results = []

    vlm_latency = 0.0
    vlm_preparation_latency = 0.0
    cloud_latency = 0.0
    cloud_preparation_latency = 0.0
    edge_to_cloud_bytes = 0

    used_image = "NONE"
    used_crop_path = None

    for decision in decisions:

        requested = decision["route"]
        route = requested

        target_class = decision["target_class"]
        task_type = decision["task_type"]

        task_status = "SUCCESS"
        vlm_calls = 0
        presence_answer = None
        current_crop_path = None
        current_used_image = "NONE"

        if route == "DETECTIONS":

            answer_part = answer_detection(
                decision,
                detections
            )

        elif route == "CROP" and target_class is not None and not any(
            detection["class"].lower() == target_class
            for detection in detections
        ):

            answer_part = answer_missing_target(
                decision,
                detections
            )
            route = "DETECTIONS"

        elif route == "CLOUD_ANSWER":

            current_used_image = "FULL_IMAGE"

            if len(decisions) == 1:
                cloud_question = question
            else:
                cloud_question = (
                    "Answer only this part of the "
                    "user's question: "
                    f"task={decision['semantic_type']}, "
                    f"target={decision['target']}, "
                    f"attribute={decision['attribute']}. "
                    f"Original question: {question}"
                )

            if decision["semantic_type"] == "ocr":
                cloud_question += "\n\n" + config.OCR_PROMPT

            cloud_call_start = time.perf_counter()
            answer_part, latency, request_body_bytes = ask_deepseek(
                image,
                cloud_question,
                return_request_bytes=True
            )
            cloud_preparation_latency += max(
                0.0,
                time.perf_counter() - cloud_call_start - latency
            )

            cloud_latency += latency
            edge_to_cloud_bytes += request_body_bytes

        else:

            target_image = image
            current_used_image = "FULL_IMAGE"
            crop_available = False

            if route == "CROP":

                if (
                    target_class is not None
                    and target_class in crops
                ):

                    target_image = crops[target_class]
                    current_used_image = "CROP"
                    crop_available = True

                    current_crop_path = crop_paths[
                        target_class
                    ]

                else:

                    candidate = (selection or {}).get("selected_candidate") or {}
                    calibrated_fallback = (
                        (selection or {}).get("calibration", {}).get("category") in CROP_CATEGORIES
                        and "CLOUD_ANSWER" in candidate.get("calibrated_execution_routes", [])
                    )
                    if routing_context is not None and not calibrated_fallback:
                        raise RuntimeError("Selected crop unavailable; unverified route change blocked.")

                    logger.warning(
                        "ROUTE FALLBACK | Image: %s | "
                        "Target: %s | Using FULL_IMAGE",
                        relative_path,
                        target_class
                    )

                    route = "CLOUD_ANSWER"

            if requested == "CROP":
                if decision["semantic_type"] == "ocr":
                    cloud_question = (
                        f"Read only clearly visible text on the {target_class} "
                        "in the provided image. Ignore text outside the target. "
                        f"Original question: {question}\n\n"
                        + config.OCR_PROMPT
                    )
                elif (
                    decision["semantic_type"] == "attribute"
                    and (
                        str(decision.get("attribute") or "").lower()
                        in {"color", "colour"}
                        or re.search(
                            r"\bcolou?rs?\b",
                            question,
                            re.IGNORECASE
                        )
                    )
                ):
                    cloud_question = (
                        f"Look at the {target_class} in the provided image and "
                        "report the main color of its own material or surface. "
                        "Ignore text, route numbers, signs, logos, labels, "
                        "windows, lights, reflections, and the background. "
                        "Do not read or repeat text. Give only a short color "
                        "description; if uncertain, answer 'unclear'."
                    )
                else:
                    cloud_question = (
                        "Answer the user's question using only the provided "
                        f"image of the {target_class}. Original question: "
                        f"{question}"
                    )
                if not crop_available:
                    cloud_question += (
                        " The requested target crop was unavailable, so this is "
                        "the full image; focus only on the requested target."
                    )
                cloud_call_start = time.perf_counter()
                answer_part, latency, request_body_bytes = ask_deepseek(
                    target_image,
                    cloud_question,
                    return_request_bytes=True
                )
                cloud_preparation_latency += max(
                    0.0,
                    time.perf_counter() - cloud_call_start - latency
                )
                cloud_latency += latency
                edge_to_cloud_bytes += request_body_bytes
            else:
                if len(decisions) == 1:
                    vlm_question = question
                else:
                    vlm_question = (
                        "Answer only this part of the user's question: "
                        f"task={decision['semantic_type']}, "
                        f"target={decision['target']}, "
                        f"attribute={decision['attribute']}. "
                        f"Original question: {question}"
                    )

                if decision["semantic_type"] == "ocr":
                    vlm_question += "\n\n" + config.OCR_PROMPT
                elif (
                    decision["semantic_type"] == "attribute"
                    and (
                        str(decision.get("attribute") or "").lower()
                        in {"color", "colour"}
                        or re.search(
                            r"\bcolou?rs?\b",
                            question,
                            re.IGNORECASE
                        )
                    )
                ):
                    target_name = decision.get("target") or "object"
                    vlm_question = (
                        f"Look at the {target_name} in the image and answer "
                        "the color question. Report the main color of the "
                        "object's own material or surface. Ignore text, signs, "
                        "labels, lights, reflections, and background. Reply "
                        "with a short color description or 'unclear'."
                    )

                target = str(decision.get("target") or "").strip()
                has_target = target.casefold() not in {
                    "", "image", "picture", "scene", "photo", "object", "null", "none",
                }
                prompts = [vlm_question]
                if decision["semantic_type"] == "attribute" and has_target:
                    prompts.insert(0, (
                        f"Is the target '{target}' clearly visible in the image? "
                        "Reply with exactly YES, NO, or UNCERTAIN."
                    ))

                for prompt in prompts:
                    vlm_call_start = time.perf_counter()
                    if vlm_model_id is None:
                        answer_part, latency = ask_vlm(target_image, prompt)
                    else:
                        answer_part, latency = ask_vlm(
                            target_image,
                            prompt,
                            model_id=vlm_model_id
                        )
                    vlm_preparation_latency += max(
                        0.0, time.perf_counter() - vlm_call_start - latency
                    )
                    vlm_latency += latency
                    vlm_calls += 1

                    if len(prompts) == 2 and vlm_calls == 1:
                        presence_answer = answer_part
                        visible = parse_presence_answer(presence_answer)
                        if visible is False:
                            answer_part = f"No {target} is visible."
                            break
                        if visible is None:
                            answer_part = f"Unclear whether the {target} is visible."
                            break

        ocr_result = None
        ocr_text_filter = {}
        if should_validate_ocr(decision, route, vlm_calls):
            ocr_result = execute_ocr_validation(image, answer_part)
            answer_part = ocr_result["answer"]
        elif decision["semantic_type"] == "ocr" and route != "DETECTIONS":
            original_answer = answer_part
            answer_part = filter_ocr_answer(answer_part)
            if answer_part != original_answer:
                ocr_text_filter = {
                    "ocr_original_answer": original_answer,
                    "ocr_text_fragments_filtered": True
                }

        # --------------------------
        # Validate Task Answer
        # --------------------------

        if not str(answer_part).strip():
            raise ValueError(
                "Model returned an empty answer"
            )

        used_models = route_models(requested, route)

        if selection is not None:
            used_models = [
                model["model_id"]
                for model in selection["selected_candidate"]["models"]
                if route != "DETECTIONS"
                or model["inference_backend"] != "http_api"
            ]

        if current_used_image != "NONE":
            used_image = current_used_image

        if current_crop_path is not None:
            used_crop_path = current_crop_path

        task_results.append({
            "task_type": task_type,
            "semantic_type": decision["semantic_type"],
            "route": route,
            "requested_route": decision.get("requested_route", requested),
            "execution_route": requested,
            "models": used_models,
            "target_class": target_class,
            "answer": answer_part,
            "status": task_status,
            "used_image": current_used_image,
            "used_crop_path": current_crop_path,
            "vlm_calls": vlm_calls,
            "vlm_presence_answer": presence_answer,
            "ocr_validation_applied": ocr_result is not None,
            **ocr_text_filter,
            **({
                key: value for key, value in ocr_result.items()
                if key != "answer"
            } if ocr_result is not None else {}),
        })
    return (
        task_results, used_image, used_crop_path, vlm_latency,
        vlm_preparation_latency, cloud_latency, cloud_preparation_latency,
        edge_to_cloud_bytes
    )
