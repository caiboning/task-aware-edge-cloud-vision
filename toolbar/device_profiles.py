"""Collect device identity and system memory information."""

import csv
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from importlib.util import find_spec

import psutil

from toolbar import config


# ==============================
# System Information
# ==============================

def read_system_file(path):
    try:
        return (
            Path(path)
            .read_text(encoding="utf-8", errors="replace")
            .replace("\x00", " ")
            .strip()
            or None
        )
    except OSError:
        return None


# ==============================
# GPU Information
# ==============================

def mib_to_bytes(value):
    try:
        return int(value.strip()) * 1024 ** 2
    except (ValueError, AttributeError):
        return None


def collect_gpu_profile(device_type):

    # Jetson uses shared system memory for its integrated GPU.
    if device_type == "jetson":
        return {
            "shared_memory": True,
            "gpu_devices": None,
            "gpu_detection_source": "device_tree",
            "tegrastats_available": (
                shutil.which("tegrastats") is not None
            ),
        }

    # Unknown GPU information must not be treated as zero.
    profile = {
        "shared_memory": None,
        "gpu_devices": None,
        "gpu_detection_source": None,
        "tegrastats_available": None,
    }

    command = shutil.which("nvidia-smi")

    if not command:
        return profile

    try:
        result = subprocess.run(
            [
                command,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            check=True,
        )

    except (OSError, subprocess.SubprocessError):
        return profile

    devices = []

    for row in csv.reader(result.stdout.splitlines()):

        if len(row) != 3:
            continue

        name, total, free = row

        devices.append({
            "name": name.strip(),
            "reported_total_memory_bytes": mib_to_bytes(total),
            "reported_free_memory_bytes": mib_to_bytes(free),
        })

    if devices:
        profile["gpu_devices"] = devices
        profile["gpu_detection_source"] = "nvidia-smi"

    return profile


# ==============================
# Inference Backend Information
# ==============================

def collect_backend_dependencies():

    packages = {
        "llama.cpp": ("llama_cpp",),
        "ncnn": ("ultralytics", "ncnn"),
        "ollama": ("ollama",),
        "http_api": ("openai",),
    }

    return {
        backend: {
            package: find_spec(package) is not None
            for package in names
        }
        for backend, names in packages.items()
    }


# ==============================
# Routing Constraints
# ==============================

def collect_routing_constraints(memory):

    headroom_ratio = config.ROUTING_MEMORY_HEADROOM_RATIO

    if not 0 <= headroom_ratio < 1:
        raise ValueError(
            "Memory headroom ratio must be between 0 and 1."
        )

    reserved_memory = int(
        memory.available * headroom_ratio
    )

    return {
        "latency_budget_ms": config.ROUTING_LATENCY_BUDGET_MS,

        "memory_headroom_ratio": headroom_ratio,

        "reserved_memory_bytes": reserved_memory,

        "memory_budget_bytes": max(
            0,
            memory.available - reserved_memory
        ),

        "minimum_agreement": config.ROUTING_MINIMUM_AGREEMENT,

        "cloud_allowed": config.ROUTING_CLOUD_ALLOWED,
    }


# ==============================
# Device Profile
# ==============================

def collect_device_profile():
    system = platform.system()
    architecture = platform.machine()

    device_model = None
    compatible = ""

    # Read hardware identification on Linux devices.
    if system == "Linux":
        device_model = read_system_file(
            "/proc/device-tree/model"
        )

        compatible = read_system_file(
            "/proc/device-tree/compatible"
        ) or ""

    board_info = (
        f"{device_model or ''} {compatible}"
    ).lower()

    # Identify the device type.
    if "jetson" in board_info or "nvidia,tegra" in board_info:
        device_type = "jetson"

    elif "raspberry pi" in board_info or "raspberrypi," in board_info:
        device_type = "raspberry_pi"

    elif (
        system in {"Windows", "Darwin"}
        or architecture.lower() in {
            "x86_64", "amd64", "i386", "i686"
        }
    ):
        device_type = "pc"

    else:
        device_type = "unknown"

    # Collect current system memory information.
    memory = psutil.virtual_memory()

    return {
        "device_id": (
            os.environ.get("EDGE_DEVICE_ID")
            or platform.node()
            or None
        ),
        "device_type": device_type,
        "device_model": device_model,
        "os": system,
        "architecture": architecture,
        "cpu_name": platform.processor() or None,
        "physical_cpu_cores": psutil.cpu_count(logical=False),
        "logical_cpu_cores": psutil.cpu_count(logical=True),
        "total_ram_bytes": memory.total,
        "available_ram_bytes": memory.available,
        "memory_usage_percent": memory.percent,

        **collect_gpu_profile(device_type),

        "backend_dependencies": collect_backend_dependencies(),

        "constraints": collect_routing_constraints(memory),

        "network": {
            "available": None,
            "rtt_ms": None,
            "upload_mbps": None,
            "download_mbps": None,
            "measurement_source": None,
        },
    }


# ==============================
# Standalone Test
# ==============================

if __name__ == "__main__":
    print(
        json.dumps(
            collect_device_profile(),
            indent=4
        )
    )