"""Sample local model resources without running the cloud baseline."""

import argparse
import json
import os
import platform
import time
from pathlib import Path
from threading import Event, Thread
from urllib.parse import urlsplit
from uuid import uuid4

import psutil
from PIL import Image

from toolbar import config
from toolbar.profiler import save_stage_profile


SAMPLE_INTERVAL_SECONDS = 0.02
YOLO_MODELS = {
    "YOLO11n": "yolo11n_ncnn_model",
    "YOLO11s": "yolo11s_ncnn_model",
    "YOLOv8n": "yolov8n_ncnn_model"
}


def system_available_bytes():
    """Read system-wide available memory, not process RSS."""
    try:
        return psutil.virtual_memory().available
    except (psutil.Error, OSError):
        return None


def measure(stage, model, operation, read_rss, scope, process, **fields):
    """Measure one operation and sample RSS while it runs."""
    stopped = Event()
    samples = []
    available_samples = []

    def sample():
        while not stopped.wait(SAMPLE_INTERVAL_SECONDS):
            value = read_rss()
            if value is not None:
                samples.append(value)

            available = system_available_bytes()
            if available is not None:
                available_samples.append(available)

    before = read_rss()
    available_before = system_available_bytes()

    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    started = time.perf_counter()
    try:
        result = operation()
        elapsed_ms = (time.perf_counter() - started) * 1000
    finally:
        stopped.set()
        after = read_rss()
        available_after = system_available_bytes()
        sampler.join()

    peak = None
    if samples:
        peak = max(value for value in [before, *samples, after] if value is not None)

    # Measure the observed reduction in available system memory.
    # Do not combine this value with process RSS.
    minimum_available = None
    additional_memory = None

    if available_before is not None and available_after is not None:
        minimum_available = min(
            available_before,
            *available_samples,
            available_after
        )
        additional_memory = max(
            0,
            available_before - minimum_available
        )

    return result, {
        "stage": stage,
        "model": model,
        "latency_ms": round(elapsed_ms, 3),
        "memory_scope": scope,
        "memory_pid": process.pid if process is not None else None,
        "sample_interval_ms": SAMPLE_INTERVAL_SECONDS * 1000,
        "memory_sample_count": len(samples),
        "rss_before_bytes": before,
        "peak_ram_bytes": peak,
        "rss_after_bytes": after,

        "system_memory_scope": "system_available_ram",
        "system_available_before_bytes": available_before,
        "system_available_min_bytes": minimum_available,
        "system_available_after_bytes": available_after,
        "system_memory_intermediate_sample_count": len(available_samples),
        "peak_additional_system_memory_bytes": additional_memory,

        **fields
    }


def python_rss(process):
    try:
        return process.memory_info().rss
    except psutil.Error:
        return None


def find_ollama_server():
    host = urlsplit(config.OLLAMA_HOST)
    if host.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return None

    port = host.port or (443 if host.scheme == "https" else 80)
    try:
        connections = psutil.net_connections(kind="tcp")
    except (psutil.Error, OSError):
        return None

    servers = {}
    for connection in connections:
        if (
            connection.status != psutil.CONN_LISTEN
            or connection.pid is None
            or connection.laddr.port != port
            or connection.laddr.ip not in {"127.0.0.1", "::1", "0.0.0.0", "::"}
        ):
            continue
        try:
            process = psutil.Process(connection.pid)
            if process.name().lower() in {"ollama", "ollama.exe"}:
                servers[process.pid] = process
        except psutil.Error:
            continue

    return next(iter(servers.values())) if len(servers) == 1 else None


def ollama_tree_rss(server, runner_seen):
    if server is None:
        return None
    try:
        children = server.children(recursive=True)
        values = [process.memory_info().rss for process in [server, *children]]
    except psutil.Error:
        return None

    for child in children:
        try:
            name = child.name().lower()
            if (
                name in {"llama-server", "llama-server.exe"}
                or "ollama_llama_server" in name
                or "runner" in child.cmdline()[1:]
            ):
                runner_seen.set()
        except psutil.Error:
            continue

    return sum(values)


def ollama_model_residency(client, model):
    """Check whether Ollama reports the configured model as loaded."""
    try:
        models = client.ps().models
        names = [entry.model or entry.name for entry in models]

        if any(not isinstance(name, str) or not name for name in names):
            return None

        return "loaded" if model in names else "not_loaded"

    except Exception:
        # Residency is optional; failure must not prevent inference.
        return None


def emit(profile):
    save_stage_profile(profile)
    print(json.dumps(profile, ensure_ascii=False, indent=4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["Qwen", *YOLO_MODELS, "SmolVLM"])
    parser.add_argument("--image", type=Path)
    parser.add_argument("--question", default="Is there a car?")
    args = parser.parse_args()

    # Associate resource measurements with the current benchmark and device.
    benchmark_fields = {
        "benchmark_id": uuid4().hex,
        "device_id": os.environ.get("EDGE_DEVICE_ID") or platform.node() or None,
        "inference_backend": (
            "ollama" if args.model == "SmolVLM" else
            "llama.cpp" if args.model == "Qwen" else "ncnn"
        ),
        "question": args.question,
    }

    if args.model != "Qwen" and (args.image is None or not args.image.is_file()):
        parser.error("--image must point to an existing image for YOLO or SmolVLM")

    if args.model == "SmolVLM":
        from ollama import Client
        from models.SmolVLM.vlm import ask_vlm

        class ResourceClient(Client):
            def chat(self, *args, **kwargs):
                response = super().chat(*args, **kwargs)
                self.load_duration_ns = getattr(response, "load_duration", None)
                return response

        server = find_ollama_server()
        runner_seen = Event()
        client = ResourceClient(host=config.OLLAMA_HOST)
        with Image.open(args.image) as source:
            image = source.convert("RGB")

        # Check model residency before starting the timed operation.
        residency = ollama_model_residency(client, config.VLM_MODEL)

        (_, api_seconds), profile = measure(
            "smolvlm_resources", config.VLM_MODEL,
            lambda: ask_vlm(image, args.question, client=client),
            lambda: ollama_tree_rss(server, runner_seen),
            "ollama_server_process_tree", server, **benchmark_fields
        )
        load_ns = client.load_duration_ns
        profile["loading_latency_ms"] = round(load_ns / 1_000_000, 3) if load_ns is not None else None
        profile["api_latency_ms"] = round(api_seconds * 1000, 3)
        profile["model_residency_before"] = residency
        profile["runner_observed"] = runner_seen.is_set()
        if not runner_seen.is_set():
            profile["peak_ram_bytes"] = None
        emit(profile)
        return

    process = psutil.Process()

    def read_rss():
        return python_rss(process)

    if args.model == "Qwen":
        from models.Qwen.llm import LocalLLM

        llm, profile = measure(
            "qwen_model_loading", args.model, LocalLLM, read_rss,
            "python_process", process, **benchmark_fields
        )
        profile["loading_latency_ms"] = profile["latency_ms"]
        emit(profile)
        _, profile = measure(
            "qwen_classification_resources", args.model,
            lambda: llm.understand_task(args.question), read_rss,
            "python_process", process, **benchmark_fields
        )
        emit(profile)
        return

    from models.YOLO.detector import YOLODetector

    model_path = config.YOLO_MODEL.parent / YOLO_MODELS[args.model]
    detector, profile = measure(
        "yolo_constructor", args.model,
        lambda: YOLODetector(model_path=model_path), read_rss,
        "python_process", process, **benchmark_fields
    )
    emit(profile)
    for phase in ("first_prediction", "subsequent_prediction"):
        (_, predict_seconds, result), profile = measure(
            "yolo_detection_resources", args.model,
            lambda: detector.detect(args.image, return_result=True),
            read_rss, "python_process", process, phase=phase, **benchmark_fields
        )
        profile["predict_latency_ms"] = round(predict_seconds * 1000, 3)
        profile["inference_latency_ms"] = result.speed.get("inference")
        profile["loading_latency_ms"] = None
        emit(profile)


if __name__ == "__main__":
    main()