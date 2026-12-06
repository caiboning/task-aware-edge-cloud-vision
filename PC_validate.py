"""
PC calibration and validation entry point.

Reuse the existing Jetson calibration workflow with
PC-specific environment settings and model candidates.
"""

import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys

import jetson_validate as validator


# ==============================
# Configuration
# ==============================

ROOT = Path(__file__).resolve().parent

PC_PROFILE_DIR = ROOT / "outputs" / "pc_calibration"

PC_OLLAMA_MODELS = Path(
    os.getenv("OLLAMA_MODELS")
    or Path.home() / ".ollama" / "models"
)

PC_MODELS = (
    "qwen3-vl:2b-instruct",
    "qwen3-vl:4b-instruct",
    "qwen3-vl:8b-instruct",
)

ORIGINAL_PARSE_ARGS = validator.parse_args
ORIGINAL_CHECKED_HISTORY = validator.checked_history


# ==============================
# PC Argument Configuration
# ==============================

def parse_args(argv=None):
    arguments = list(
        sys.argv[1:] if argv is None else argv
    )

    if not any(
        arg == "--profile-dir"
        or arg.startswith("--profile-dir=")
        for arg in arguments
    ):
        arguments.extend([
            "--profile-dir",
            str(PC_PROFILE_DIR),
        ])

    if not any(
        arg == "--ollama-models"
        or arg.startswith("--ollama-models=")
        for arg in arguments
    ):
        arguments.extend([
            "--ollama-models",
            str(PC_OLLAMA_MODELS),
        ])

    return ORIGINAL_PARSE_ARGS(arguments)


# ==============================
# Environment Information
# ==============================

def command_output(command):
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )

        return {
            "returncode": result.returncode,
            "output": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }

    except (
        OSError,
        subprocess.TimeoutExpired,
    ) as error:
        return {
            "unavailable": str(error),
        }


def collect_package_versions():
    versions = {}

    packages = (
        "llama-cpp-python",
        "ollama",
        "psutil",
        "ncnn",
        "ultralytics",
        "torch",
    )

    for package in packages:
        try:
            versions[package] = (
                importlib.metadata.version(package)
            )

        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    return versions


def collect_gpu_information():
    return command_output([
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv",
    ])


# ==============================
# PC Calibration History
# ==============================

def checked_history(
    data,
    device_id,
    reference_model,
    models=None,
    *,
    question=validator.QUESTION,
    task_type="TEXT",
    category=None,
    minimum_valid_coverage=None,
):
    selected_models = (
        PC_MODELS if models is None else models
    )

    return ORIGINAL_CHECKED_HISTORY(
        data,
        device_id,
        reference_model,
        selected_models,
        question=question,
        task_type=task_type,
        category=category,
        minimum_valid_coverage=minimum_valid_coverage,
    )


# ==============================
# PC Preflight Check
# ==============================

def preflight(args):
    from dotenv import load_dotenv

    from toolbar import config
    from toolbar.device_profiles import (
        collect_device_profile,
    )
    from toolbar.model_profiles import collect_profiles

    load_dotenv(
        ROOT / "models" / "DEEPSEEK" / ".env"
    )

    models = PC_MODELS

    config.VLM_COMPARISON_MODELS = models
    config.VLM_MODEL = models[1]

    config.ROUTING_LATENCY_BUDGET_MS = None
    config.ROUTING_MEMORY_HEADROOM_RATIO = 0.10
    config.ROUTING_MINIMUM_AGREEMENT = None
    config.ROUTING_CLOUD_ALLOWED = True

    # Detect the actual device.

    device = collect_device_profile()

    validator.require(
        device["device_type"] == "pc",
        "This validation requires a detected PC.",
    )

    # Validate backend dependencies.

    for backend, packages in (
        device["backend_dependencies"].items()
    ):
        validator.require(
            all(packages.values()),
            f"Missing {backend} dependencies: {packages}",
        )

    # Validate local model files.

    profiles = collect_profiles(
        args.ollama_models
    )["models"]

    for name in ("Qwen", *models):
        validator.require(
            profiles[name]["local_files_available"] is True,
            f"Missing local files for {name}; "
            "check --ollama-models and model downloads.",
        )

    # Validate Ollama service and installed models.

    tags = validator.ollama_api(
        config.OLLAMA_HOST,
        "/api/tags",
    )

    installed = {
        model.get("name") or model.get("model")
        for model in tags.get("models", [])
    }

    validator.require(
        set(models).issubset(installed),
        f"Ollama is missing: {set(models) - installed}",
    )

    # Validate cloud evaluation configuration.

    key_present = bool(
        os.environ.get("DEEPSEEK_API_KEY")
    )

    if args.stage in {"all", "calibrate"}:
        validator.require(
            key_present,
            "Set DEEPSEEK_API_KEY in "
            "models/DEEPSEEK/.env for benchmark evaluation.",
        )

    # Collect PC-specific resource information.

    gpu_information = collect_gpu_information()

    if device.get("shared_memory") is not True:
        print(
            "WARNING: Independent GPU memory requirements "
            "are not calibrated by the existing resource "
            "measurement workflow.",
            flush=True,
        )

    print(
        f"PC calibration candidates: {', '.join(models)}",
        flush=True,
    )

    # Preserve the original environment schema.

    return {
        "device": device,

        "python": sys.version,

        "python_executable": sys.executable,

        "versions": collect_package_versions(),

        "git": command_output([
            "git",
            "rev-parse",
            "HEAD",
        ]),

        "git_status": command_output([
            "git",
            "status",
            "--short",
        ]),

        "gpu_inventory": gpu_information,

        "memory_measurement_scope": (
            "system_available_ram; "
            "independent GPU memory requirement "
            "is unverified"
        ),

        "ollama_version": validator.ollama_api(
            config.OLLAMA_HOST,
            "/api/version",
        ),

        "ollama_tags": tags,

        "ollama_ps": validator.ollama_api(
            config.OLLAMA_HOST,
            "/api/ps",
        ),

        "ollama_models": str(args.ollama_models),

        "models": {
            model: profiles[model]
            for model in models
        },

        "reference_model": os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-flash",
        ),

        "cloud_key_configured": key_present,

        "settings": {
            name: getattr(config, name)
            for name in (
                "VLM_TEMPERATURE",
                "VLM_NUM_PREDICT",
                "VLM_NUM_CTX",
                "VLM_REPEAT_PENALTY",
                "IMAGE_QUALITY",
                "ROUTING_MEMORY_HEADROOM_RATIO",
                "OCR_PROMPT",
            )
        },
    }


# ==============================
# PC Validation Entry Point
# ==============================

def main(argv=None):
    original_models = validator.MODELS
    original_parse_args = validator.parse_args
    original_preflight = validator.preflight
    original_checked_history = validator.checked_history

    # Apply PC-specific overrides in the current
    # Python process only.

    validator.MODELS = PC_MODELS
    validator.parse_args = parse_args
    validator.preflight = preflight
    validator.checked_history = checked_history

    try:
        return validator.main(argv)

    finally:
        # Restore the original validation configuration.

        validator.MODELS = original_models
        validator.parse_args = original_parse_args
        validator.preflight = original_preflight
        validator.checked_history = original_checked_history


if __name__ == "__main__":
    sys.exit(main())
