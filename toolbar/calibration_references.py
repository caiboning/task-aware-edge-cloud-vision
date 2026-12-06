"""Retry failed calibration references without rerunning local inference."""

import json
from pathlib import Path
from tempfile import mkdtemp

from toolbar import config


def transient_reference_failure(record):
    if record.get("status") != "FAILED":
        return False
    kind = record.get("error_type", "")
    message = record.get("error_message", "").lower()
    return (kind in {"APITimeoutError", "APIConnectionError", "RateLimitError", "InternalServerError"}
            or "timeout" in message or "timed out" in message
            or "-token output limit before producing an answer" in message)


def run_calibration_baseline(run_baseline, *, reference_retries=2, **kwargs):
    """Calibration-only adapter; preserve each attempt and all successful answers.

    Output-limit failures double the cloud token budget, up to 16384 (or the
    user's larger original limit). Other failures retry at the original limit.
    Ordinary main.py benchmarks do not install this adapter.
    """
    from models.DEEPSEEK import deepseek
    from baseline import get_report_path, write_report

    summary = run_baseline(**kwargs)
    output = config.PIPELINE_OUTPUT_DIR
    path = output / "baseline_results.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    pipelines = kwargs.get("pipeline_results") or []
    def identity(record):
        return record.get("image"), record.get("question")

    eligible = {identity(r) for r in pipelines
                if r.get("task_type") in {"TEXT", "EXISTENCE", "COUNT", "LIST"} and r.get("status") == "SUCCESS"}
    keys = [identity(r) for r in records]
    if len(set(keys)) != len(keys):
        raise RuntimeError("Ambiguous baseline identities; reference retry refused.")
    original_limit = deepseek.DEEPSEEK_MAX_TOKENS
    limit = original_limit
    attempts = []
    try:
        for attempt in range(reference_retries):
            failed = [r for r in records if transient_reference_failure(r) and identity(r) in eligible]
            if not failed:
                break
            exhausted = any("-token output limit before producing an answer" in r.get("error_message", "")
                            for r in failed)
            limit = min(limit * 2, max(original_limit, 16384)) if exhausted else original_limit
            directory = Path(mkdtemp(prefix="reference_retry_", dir=output))
            (directory / "baseline_before_retry.json").write_bytes(path.read_bytes())
            images = []
            for record in failed:
                image = (config.IMAGE_DIR / record["image"]).resolve()
                if not image.is_relative_to(config.IMAGE_DIR.resolve()) or not image.is_file():
                    raise RuntimeError(f"Reference retry image unavailable: {record['image']}")
                images.append(image)
            info = {"attempt": attempt + 1, "max_tokens": limit,
                    "images": [r["image"] for r in failed]}
            (directory / "attempt.json").write_text(json.dumps(info, indent=2) + "\n")
            print(f"Retrying {len(failed)} failed reference(s), attempt {attempt + 1}, max_tokens={limit}")
            config.PIPELINE_OUTPUT_DIR = directory
            deepseek.DEEPSEEK_MAX_TOKENS = limit
            try:
                retry_summary = run_baseline(**{**kwargs, "image_paths": images})
            finally:
                config.PIPELINE_OUTPUT_DIR = output
                deepseek.DEEPSEEK_MAX_TOKENS = original_limit
            replacements = json.loads((directory / "baseline_results.json").read_text(encoding="utf-8"))
            replacement_keys = [identity(r) for r in replacements]
            if len(set(replacement_keys)) != len(replacements) or set(replacement_keys) != {identity(r) for r in failed}:
                raise RuntimeError("Reference retry returned missing, extra, or ambiguous results.")
            by_key = {identity(r): r for r in replacements}
            records = [by_key.get(identity(r), r) for r in records]
            temporary = directory / "merged_baseline.json"
            temporary.write_text(json.dumps(records, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary.replace(path)
            attempts.append({**info, "directory": str(directory)})
            summary["batch_latency_s"] += retry_summary["batch_latency_s"]
    finally:
        config.PIPELINE_OUTPUT_DIR = output
        deepseek.DEEPSEEK_MAX_TOKENS = original_limit
    if attempts:
        successful = [r for r in records if r.get("status") == "SUCCESS"]
        count = len(successful)
        summary.update(successful_images=count, failed_images=len(records) - count,
                       total_request_bytes=sum(r["request_bytes"] for r in successful),
                       reference_retries=attempts)
        for target, source in (("average_api_latency_ms", "api_latency_ms"),
                               ("average_end_to_end_latency_ms", "end_to_end_latency_ms"),
                               ("average_request_bytes", "request_bytes")):
            summary[target] = round(sum(r[source] for r in successful) / count, 2) if count else 0
        write_report(records, summary, get_report_path("baseline_after_reference_retry"))
    return summary


def retry_saved_references(references, results, manifest, output, attempts):
    """Repair only invalid references, retaining every request/answer attempt."""
    import baseline
    from models.DEEPSEEK import deepseek
    from toolbar.calibration_quality import reference_valid, unique_index, atomic_json

    expected_model = manifest["environment"]["reference_model"]
    if deepseek.DEEPSEEK_MODEL != expected_model:
        raise ValueError("Configured cloud model differs from calibration reference model")
    if manifest["environment"]["settings"].get("IMAGE_QUALITY", config.IMAGE_QUALITY) != config.IMAGE_QUALITY:
        raise ValueError("Image encoding settings changed since calibration")
    runs = unique_index(results, "image")
    records = list(references)
    old_output, old_images = config.PIPELINE_OUTPUT_DIR, config.IMAGE_DIR
    old_limit = deepseek.DEEPSEEK_MAX_TOKENS
    limit = old_limit
    try:
        for attempt in range(attempts):
            invalid = [r for r in records if not reference_valid(r, runs[r["image"]], expected_model)
                       and (r.get("status") == "SUCCESS" or transient_reference_failure(r))]
            if not invalid:
                break
            if any("-token output limit" in r.get("error_message", "") for r in invalid):
                limit = min(limit * 2, max(old_limit, 16384))
            directory = Path(mkdtemp(prefix="reference_retry_", dir=output))
            atomic_json(directory / "baseline_before_retry.json", records)
            atomic_json(directory / "attempt.json", {"attempt": attempt + 1, "max_tokens": limit,
                                                      "images": [r["image"] for r in invalid]})
            replacements = {}
            for index, reference in enumerate(invalid):
                image = reference["image"]
                matches = [r for r in manifest["datasets"]["calibration"]
                           if Path(r["path"]).as_posix().endswith("/" + image)]
                if len(matches) != 1:
                    raise ValueError(f"Missing or ambiguous image path: {image}")
                record = matches[0]
                # Do not evaluate a different image under the saved name.
                from PIL import Image
                import hashlib
                with Image.open(record["path"]) as source:
                    rgb = source.convert("RGB")
                    digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                if digest != record["pixel_sha256"]:
                    raise ValueError(f"Calibration image changed: {image}")
                config.IMAGE_DIR = Path(record["path"]).resolve().parents[len(Path(image).parts) - 1]
                config.PIPELINE_OUTPUT_DIR = directory / str(index)
                deepseek.DEEPSEEK_MAX_TOKENS = limit
                baseline.run_baseline(question=manifest["question"], image_paths=[Path(record["path"])],
                                      pipeline_results=[runs[image]])
                recovered = json.loads((config.PIPELINE_OUTPUT_DIR / "baseline_results.json").read_text())[0]
                if (recovered.get("image"), recovered.get("question")) != (image, manifest["question"]):
                    raise ValueError("Retry reference identity mismatch")
                replacements[image] = recovered
            records = [replacements.get(r["image"], r) for r in records]
            atomic_json(directory / "baseline_results.json", records)
    finally:
        config.PIPELINE_OUTPUT_DIR, config.IMAGE_DIR = old_output, old_images
        deepseek.DEEPSEEK_MAX_TOKENS = old_limit
    return records
