"""Retry failed OCR calibration references without rerunning local inference."""

import json
from pathlib import Path
from tempfile import mkdtemp

from toolbar import config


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
                if r.get("task_type") == "TEXT" and r.get("status") == "SUCCESS"}
    keys = [identity(r) for r in records]
    if len(set(keys)) != len(keys):
        raise RuntimeError("Ambiguous baseline identities; reference retry refused.")
    original_limit = deepseek.DEEPSEEK_MAX_TOKENS
    limit = original_limit
    attempts = []
    try:
        for attempt in range(reference_retries):
            failed = [r for r in records if r.get("status") == "FAILED" and identity(r) in eligible]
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
            print(f"Retrying {len(failed)} failed OCR reference(s), attempt {attempt + 1}, max_tokens={limit}")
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
