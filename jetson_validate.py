"""Calibrate local Jetson VLMs and keep one calibration per question.

Use the project's Jetson Python environment. The default action is a preflight
check; inference and cloud evaluation require --stage calibrate or --stage all.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODELS = tuple(f"qwen3-vl:{size}b-instruct" for size in (2, 4, 8, 32))
QUESTION = "Read text"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Each measurement gets a new Python process. Changes to configuration are
# process-local; the user's config.py and classifier prompt are never edited.
WORKER = '''
import json, sys
from pathlib import Path
from toolbar import config
job = json.loads(sys.argv[1])
config.VLM_COMPARISON_MODELS = tuple(job["models"])
config.VLM_MODEL = job.get("model") or job["models"][1]
config.OUTPUT_DIR = Path(job["profile_dir"])
config.ROUTING_LATENCY_BUDGET_MS = 1 if job["kind"] == "negative" else None
config.ROUTING_MEMORY_HEADROOM_RATIO = 0.10
config.ROUTING_MINIMUM_AGREEMENT = None
config.ROUTING_CLOUD_ALLOWED = True
if job["kind"] == "resource":
    sys.argv = ["resources", "SmolVLM", "--image", job["image"],
                "--question", job["question"]]
    from test.test_model_resources import main
    main()
else:
    import main
    main.OUTPUT_DIR = Path(job["output_dir"])
    args = ["--profile-dir", job["profile_dir"], "--image-dir", job["image_dir"],
            "--question", job["question"]]
    if job["kind"] == "fixed":
        args += ["--strategy", "fixed", "--mode", "benchmark",
                 "--vlm-model", job["model"]]
    else:
        args += ["--strategy", "device-aware", "--mode", "normal",
                 "--network", "unavailable"]
    main.main(args)
'''


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")


def question_profile_dir(root, question):
    # Keep exact wording in the hash: case, punctuation, and internal whitespace
    # matter to the existing memory lookup. Only trim the ends, as main.py does.
    question = question.strip()
    require(question, "Question must not be empty.")
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:48] or "question"
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
    return Path(root) / f"{slug}--{digest}"


def prepare_session(profile_dir, stage, question):
    manifest_path = profile_dir / "calibration_manifest.json"
    if manifest_path.exists():
        require(read_json(manifest_path).get("question") == question,
                "Existing calibration belongs to another question; refusing to overwrite it.")
    session = profile_dir / "sessions" / stage
    if session.exists():
        shutil.rmtree(session)
    session.mkdir(parents=True, exist_ok=False)
    return session


def image_inventory(directory):
    from PIL import Image

    paths = sorted(p for p in directory.rglob("*")
                   if p.is_file() and p.suffix.lower() in EXTENSIONS)
    require(paths, f"No images in {directory}. Add OCR images before running.")
    inventory = []
    for path in paths:
        with Image.open(path) as image:
            image.verify()
        # Pixel hashes also catch a copied image saved under a different name.
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        inventory.append({"path": str(path.resolve()), "pixel_sha256": digest})
    return inventory


def check_datasets(cal_dir, eval_dir, stage="all"):
    # Overlap is allowed for the current workflow checks. Each stage only
    # requires the images it actually uses; validation can reuse saved history.
    datasets = {}
    if stage in {"check", "calibrate", "all"}:
        datasets["calibration"] = image_inventory(cal_dir)
    if stage in {"check", "validate", "all"}:
        datasets["evaluation"] = image_inventory(eval_dir)
    return datasets


def ollama_api(host, endpoint, data=None):
    request = Request(host.rstrip("/") + endpoint,
                      data=json.dumps(data).encode() if data is not None else None,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def unload_candidates(host):
    loaded = ollama_api(host, "/api/ps").get("models", [])
    names = {m.get("name") or m.get("model") for m in loaded}
    require(not names.difference(MODELS),
            f"Other models are loaded: {names.difference(MODELS)}. Stop other inference jobs first.")
    for name in sorted(names):
        ollama_api(host, "/api/generate", {"model": name, "keep_alive": 0, "stream": False})
    require(not ollama_api(host, "/api/ps").get("models"),
            "Ollama still has loaded models; cold measurement cannot begin.")


def preflight(args):
    from dotenv import load_dotenv
    from toolbar import config
    from toolbar.device_profiles import collect_device_profile
    from toolbar.model_profiles import collect_profiles

    load_dotenv(ROOT / "models/DEEPSEEK/.env")
    config.VLM_COMPARISON_MODELS = MODELS
    config.VLM_MODEL = MODELS[1]
    config.ROUTING_LATENCY_BUDGET_MS = None
    config.ROUTING_MEMORY_HEADROOM_RATIO = 0.10
    config.ROUTING_MINIMUM_AGREEMENT = None
    config.ROUTING_CLOUD_ALLOWED = True
    device = collect_device_profile()
    require(device["device_type"] == "jetson" and device["shared_memory"] is True,
            "This validation requires a detected shared-memory Jetson.")
    for backend, packages in device["backend_dependencies"].items():
        require(all(packages.values()), f"Missing {backend} dependencies: {packages}")
    profiles = collect_profiles(args.ollama_models)["models"]
    for name in ("Qwen", *MODELS):
        require(profiles[name]["local_files_available"] is True,
                f"Missing local files for {name}; check --ollama-models and model downloads.")
    tags = ollama_api(config.OLLAMA_HOST, "/api/tags")
    installed = {m.get("name") or m.get("model") for m in tags.get("models", [])}
    require(set(MODELS).issubset(installed), f"Ollama is missing: {set(MODELS) - installed}")
    key_present = bool(os.environ.get("DEEPSEEK_API_KEY"))
    if args.stage in {"all", "calibrate"}:
        require(key_present, "Set DEEPSEEK_API_KEY in models/DEEPSEEK/.env for benchmark evaluation.")
    versions = {}
    for package in ("llama-cpp-python", "ollama", "psutil", "ncnn", "ultralytics", "torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    def command_output(command):
        try:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=10)
            return {"returncode": result.returncode, "output": result.stdout.strip(),
                    "stderr": result.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as error:
            return {"unavailable": str(error)}

    release = Path("/etc/nv_tegra_release")
    return {
        "device": device, "python": sys.version, "python_executable": sys.executable,
        "versions": versions, "git": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--short"]),
        "l4t": release.read_text() if release.exists() else None,
        "power_mode": command_output(["nvpmodel", "-q"]),
        "ollama_version": ollama_api(config.OLLAMA_HOST, "/api/version"),
        "ollama_tags": tags, "ollama_ps": ollama_api(config.OLLAMA_HOST, "/api/ps"),
        "ollama_models": str(args.ollama_models), "models": {m: profiles[m] for m in MODELS},
        "reference_model": os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        "cloud_key_configured": key_present,
        "settings": {name: getattr(config, name) for name in (
            "VLM_TEMPERATURE", "VLM_NUM_PREDICT", "VLM_NUM_CTX", "VLM_REPEAT_PENALTY",
            "IMAGE_QUALITY", "ROUTING_MEMORY_HEADROOM_RATIO", "OCR_PROMPT")},
    }


def run_worker(job, log):
    print(f"Running {job['kind']} {job.get('model', '')}; log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run([sys.executable, "-u", "-c", WORKER, json.dumps(job)],
                                cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    require(result.returncode == 0, f"Command failed ({result.returncode}); see {log}")


def result_file(directory):
    paths = list(directory.rglob("results.json"))
    require(len(paths) == 1, f"Expected one results.json in {directory}, found {len(paths)}")
    return paths[0]


def check_results(records, expected_count, model=None, negative=False, task_type=None):
    require(len(records) == expected_count and records, "Missing or extra image results.")
    observed_tasks = set()
    for record in records:
        if negative:
            require(record.get("status") == "FAILED"
                    and record.get("error_message") == "NO_FEASIBLE_ROUTE",
                    f"Negative control did not fail with NO_FEASIBLE_ROUTE: {record.get('image')}")
            continue
        actual_task = record.get("task_type")
        require(record.get("status") == "SUCCESS" and record.get("route") == "FULL_IMAGE"
                and actual_task in {"TEXT", "ATTRIBUTE"}
                and (task_type is None or actual_task == task_type),
                f"Expected a successful local VLM FULL_IMAGE task: {record.get('image')}. "
                "This script does not calibrate YOLO, crop, cloud, or multi-task routes.")
        observed_tasks.add(actual_task)
        stages = record.get("runtime_metrics", [])
        answering = [s for s in stages if s.get("stage") in
                     {"smolvlm_inference", "deepseek_cloud_inference", "yolo_detection"}]
        expected_calls = sum(t.get("vlm_calls", 1) for t in record.get("task_results", [{}]))
        require(answering and len(answering) == expected_calls
                and all(s["stage"] == "smolvlm_inference" for s in answering),
                "Expected only the local VLM calls declared by the task; no cloud/YOLO inference.")
        selected = model
        if model is None:
            decisions = [s for s in stages if s.get("stage") == "device_router_decision"]
            require(len(decisions) == 1, "Expected exactly one device_router_decision.")
            selection = record.get("device_selection") or {}
            candidate = selection.get("selected_candidate") or {}
            require(selection.get("selection_status") == "SELECTED"
                    and candidate.get("status") == "ELIGIBLE", "Selected candidate is not eligible.")
            models = candidate.get("models", [])
            require(len(models) == 1, "Expected one selected model.")
            selected = models[0]["model_id"]
        require(selected in MODELS and all(s.get("model") == selected for s in answering),
                "Actual inference model does not match the selected model.")
        require(record.get("payload_metrics", {}).get("network_payload_bytes") == 0,
                "Local VLM route must have zero network payload.")
    require(len(observed_tasks) <= 1, "The question produced inconsistent task classifications.")
    return next(iter(observed_tasks), None)


def check_resource(data, model, device_id, repetition, question=QUESTION):
    records = [s for s in data.get("stage_profiles", [])
               if s.get("stage") == "smolvlm_resources" and s.get("model") == model]
    require(len(records) == repetition, f"Expected {repetition} resource records for {model}")
    for record in records:
        require(record.get("device_id") == device_id and record.get("question") == question
                and record.get("model_residency_before") == "not_loaded"
                and (record.get("system_memory_intermediate_sample_count") or 0) > 0
                and isinstance(record.get("peak_additional_system_memory_bytes"), (int, float)),
                f"Invalid cold memory measurement for {model}")


def check_negative_log(path, expected_count):
    decisions = [json.loads(line.split("DEVICE ROUTING | ", 1)[1])
                 for line in path.read_text(encoding="utf-8").splitlines()
                 if "DEVICE ROUTING | " in line]
    require(len(decisions) == expected_count, "Missing negative-control routing evidence.")
    for decision in decisions:
        rejected = decision.get("rejected_candidates", [])
        local = [c for c in rejected if c.get("route") == "FULL_IMAGE"]
        require(len(local) == len(MODELS)
                and all("Latency budget exceeded" in c.get("rejection_reasons", []) for c in local),
                "Negative control must reject all calibrated local candidates for latency.")


def checked_history(data, device_id, reference_model, models=MODELS, *, question=QUESTION, task_type="TEXT"):
    from toolbar.performance_summary import build_performance_profiles

    profiles = build_performance_profiles(data)
    for model in models:
        memory = [p for p in profiles["memory"] if p["model_id"] == model
                  and p["device_id"] == device_id and p["model_state"] == "cold"
                  and p["benchmark_question"] == question
                  and p["observed_additional_memory_bytes"]["count"] >= 3]
        routes = [p for p in profiles["routes"] if p["device_id"] == device_id
                  and p["task_type"] == task_type and p["route"] == "FULL_IMAGE"
                  and p["models"] == [{"model_id": model, "inference_backend": "ollama"}]]
        require(len(memory) == 1 and len(routes) == 1, f"Missing calibration records for {model}")
        route = routes[0]
        require(route["end_to_end_latency_ms"]["count"] > 0, f"Missing E2E latency for {model}")
        require(any(a["reference_models"] == [reference_model] and a["count"] > 0
                    for a in route["cloud_agreement"]), f"Missing reference agreement for {model}")
    return profiles


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("check", "calibrate", "validate", "all"), default="check")
    parser.add_argument("--question", default=QUESTION, help="Question to calibrate or validate (default: Read text).")
    parser.add_argument("--print-profile-dir", action="store_true",
                        help="Print this question's profile directory and exit without checks or inference.")
    parser.add_argument("--cal-dir", type=Path, default=ROOT / "data/images_test",
                        help="Calibration images (default: data/images_test).")
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "data/images_test_all",
                        help="Validation images (default: data/images_test_all); overlap is allowed.")
    parser.add_argument("--profile-dir", type=Path, default=ROOT / "outputs/jetson_calibration",
                        help="Parent directory for the separate question calibrations.")
    parser.add_argument("--ollama-models", type=Path,
                        default=Path(os.getenv("OLLAMA_MODELS") or ROOT.parent / "ollama_models"))
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args(argv)
    args.question = args.question.strip()
    if not args.question:
        parser.error("--question must not be empty")
    if args.repetitions < 3:
        parser.error("--repetitions must be at least 3")
    for name in ("cal_dir", "eval_dir", "profile_dir", "ollama_models"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def main(argv=None):
    args = parse_args(argv)
    profile_dir = question_profile_dir(args.profile_dir, args.question)
    if args.print_profile_dir:
        print(profile_dir)
        return 0
    os.environ["OLLAMA_MODELS"] = str(args.ollama_models)
    session = prepare_session(profile_dir, args.stage, args.question)
    summary = {"status": "RUNNING", "stage": args.stage, "question": args.question,
               "models": MODELS, "profile_dir": str(profile_dir), "session": str(session), "completed": []}
    print(f"Question: {args.question}")
    print(f"Calibration directory: {profile_dir}")
    print(f"Artifacts: {session}", flush=True)
    try:
        environment = preflight(args)
        write_json(session / "environment.json", environment)
        datasets = check_datasets(args.cal_dir, args.eval_dir, stage=args.stage)
        write_json(session / "datasets.json", datasets)
        profile_path = profile_dir / "model_profiles.json"
        device_id = environment["device"]["device_id"]
        from toolbar import config

        base = {"models": MODELS, "question": args.question, "profile_dir": str(profile_dir)}
        task_type = None
        if args.stage in {"calibrate", "all"}:
            # Reset only this question's history after preflight checks pass.
            write_json(profile_path, {"models": {}, "stage_profiles": [], "pipeline_runs": []})
            manifest = {"datasets": datasets, "environment": environment,
                        "question": args.question, "status": "IN_PROGRESS"}
            write_json(profile_dir / "calibration_manifest.json", manifest)
            print(f"Started fresh calibration history: {profile_path}", flush=True)
            for index, model in enumerate(MODELS):
                label = model.split(":")[1]
                for repetition in range(1, args.repetitions + 1):
                    unload_candidates(config.OLLAMA_HOST)
                    run_worker({**base, "kind": "resource", "model": model,
                                "image": datasets["calibration"][0]["path"]},
                               session / f"{label}_resource_{repetition}.log")
                    check_resource(read_json(profile_path), model, device_id, repetition, args.question)
                unload_candidates(config.OLLAMA_HOST)
                output = session / f"{label}_benchmark"
                run_worker({**base, "kind": "fixed", "model": model,
                            "image_dir": str(args.cal_dir), "output_dir": str(output)},
                           session / f"{label}_benchmark.log")
                results = read_json(result_file(output))
                task_type = check_results(results, len(datasets["calibration"]), model=model, task_type=task_type)
                history = read_json(profile_path)
                associated = {r.get("run_id"): r for r in history.get("pipeline_runs", [])}
                for result in results:
                    record = associated.get(result.get("run_id"), {})
                    evaluation = record.get("evaluation", {})
                    require(evaluation.get("quality_profile_eligible") is True
                            and evaluation.get("reference_status") == "SUCCESS"
                            and evaluation.get("reference_models") == [environment["reference_model"]],
                            "Benchmark association/quality evaluation failed; inspect benchmark logs.")
                checked_history(history, device_id, environment["reference_model"], MODELS[:index + 1],
                                question=args.question, task_type=task_type)
                summary["completed"].append(model)
            manifest.update(status="COMPLETE", task_type=task_type)
            write_json(profile_dir / "calibration_manifest.json", manifest)

        elif args.stage == "validate":
            require(profile_path.is_file(),
                    f"No calibration for {args.question!r}. Run --stage calibrate with the same --question first.")
            manifest = read_json(profile_dir / "calibration_manifest.json")
            require(manifest.get("status") == "COMPLETE", "Calibration is incomplete; rerun --stage calibrate.")
            task_type = manifest["task_type"]

        if args.stage != "check":
            profiles = checked_history(read_json(profile_path), device_id, environment["reference_model"],
                                       question=args.question, task_type=task_type)
            write_json(session / "performance_profiles.json", profiles)

        if args.stage in {"validate", "all"}:
            manifest = read_json(profile_dir / "calibration_manifest.json")
            require(manifest["question"] == args.question
                    and manifest["environment"]["device"]["device_id"] == device_id,
                    "Calibration question/device does not match.")
            require(manifest["environment"]["settings"] == environment["settings"],
                    "Model settings changed since calibration; rerun --stage calibrate.")
            local_routes = [r for r in profiles["routes"] if r["device_id"] == device_id
                            and r["task_type"] == task_type and r["route"] == "FULL_IMAGE"]
            require(all(r["end_to_end_latency_ms"]["p95"] > 1 for r in local_routes),
                    "1 ms negative control is not applicable: a measured candidate is <= 1 ms.")
            for kind in ("normal", "negative"):
                unload_candidates(config.OLLAMA_HOST)
                output = session / kind
                run_worker({**base, "kind": kind, "image_dir": str(args.eval_dir),
                            "output_dir": str(output)}, session / f"{kind}.log")
                path = result_file(output)
                results = read_json(path)
                check_results(results, len(datasets["evaluation"]), negative=kind == "negative", task_type=task_type)
                if kind == "negative":
                    check_negative_log(path.parent / "pipeline.log", len(results))
                summary[kind] = {"results": str(path), "images": len(results),
                                 "selected_models": [r.get("models") for r in results]}
                summary["completed"].append(kind)
        summary["status"] = "PASS"
        print(f"PASS: {args.stage}. See {session / 'summary.json'}")
        if args.stage != "check":
            print("Run main.py with this calibration:")
            print(shlex.join([sys.executable, "main.py", "--strategy", "device-aware", "--mode", "normal",
                              "--profile-dir", str(profile_dir), "--image-dir", str(args.eval_dir),
                              "--network", "unavailable", "--question", args.question]))
        return 0
    except Exception as error:
        summary["status"] = "FAILED"
        summary["error"] = str(error)
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    finally:
        write_json(session / "summary.json", summary)


if __name__ == "__main__":
    sys.exit(main())
