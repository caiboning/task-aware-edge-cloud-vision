import io
import time
from pathlib import Path

from PIL import Image
from ollama import Client

from toolbar import config
from toolbar.profiler import file_size_bytes, payload_size_bytes, save_stage_profile


# ==============================
# Image Processing
# ==============================

def prepare_image(image):
    """
    Convert image to Ollama-compatible input.

    Accept:
        - str
        - Path
        - PIL.Image.Image
    """

    if isinstance(image, (str, Path)):
        return str(image)

    if isinstance(image, Image.Image):
        buffer = io.BytesIO()

        image.convert("RGB").save(
            buffer,
            format="JPEG",
            quality=config.IMAGE_QUALITY
        )

        return buffer.getvalue()

    raise TypeError(
        f"Unsupported image type: {type(image)}"
    )


# ==============================
# VLM Inference
# ==============================

def ask_vlm(image, question, client=None, *, model_id=None):
    """
    Run local VLM inference.

    Returns:
        answer: str
        latency: float (seconds)
    """

    # Use the selected model or preserve the configured default.
    selected_model = config.VLM_MODEL if model_id is None else model_id

    observed = {
        "request_bytes": None,
        "response_bytes": None
    }

    def capture_request(request):
        if request.url.path.endswith("/api/chat"):
            observed["request_bytes"] = len(request.content)

    def capture_response(response):
        if response.request.url.path.endswith("/api/chat"):
            response.read()
            observed["response_bytes"] = len(response.content)

    if client is None:
        client = Client(
            host=config.OLLAMA_HOST,
            event_hooks={
                "request": [capture_request],
                "response": [capture_response]
            }
        )

    image_data = prepare_image(image)

    start = time.perf_counter()

    response = client.chat(
        model=selected_model,
        messages=[
            {
                "role": "user",
                "content": question,
                "images": [image_data]
            }
        ],
        options={
            "temperature": config.VLM_TEMPERATURE,
            "num_predict": config.VLM_NUM_PREDICT,
            "num_ctx": config.VLM_NUM_CTX,
            "repeat_penalty": config.VLM_REPEAT_PENALTY
        }
    )

    latency = time.perf_counter() - start

    answer = (response.message.content or "").strip()

    if isinstance(image_data, bytes):
        image_representation = "jpeg_bytes"
        image_bytes = payload_size_bytes(image_data)
    else:
        try:
            image_bytes = file_size_bytes(image_data)
        except (OSError, ValueError):
            image_bytes = None
        image_representation = "image_file" if image_bytes is not None else None

    text_bytes = payload_size_bytes(question)

    # Read server-reported durations without making extra API calls.
    load_duration_ns = getattr(response, "load_duration", None)
    total_duration_ns = getattr(response, "total_duration", None)

    save_stage_profile({
        "stage": "smolvlm_inference",
        "model": selected_model,
        "image_input_representation": image_representation,
        "text_input_payload_bytes": text_bytes,
        "image_input_payload_bytes": image_bytes,
        "input_payload_bytes": text_bytes + image_bytes if image_bytes is not None else None,
        "output_payload_bytes": payload_size_bytes(answer),
        "input_tokens": getattr(response, "prompt_eval_count", None),
        "output_tokens": getattr(response, "eval_count", None),
        "latency_ms": round(latency * 1000, 3),

        # Additional timing metadata already included in API latency.
        "inference_backend": "ollama",
        "loading_latency_ms": (
            round(load_duration_ns / 1_000_000, 3)
            if type(load_duration_ns) is int and load_duration_ns >= 0 else None
        ),
        "server_total_latency_ms": (
            round(total_duration_ns / 1_000_000, 3)
            if type(total_duration_ns) is int and total_duration_ns >= 0 else None
        ),

        "local_api_request_bytes": observed["request_bytes"],
        "local_api_response_bytes": observed["response_bytes"],
        "peak_ram_bytes": None
    })

    return answer, latency