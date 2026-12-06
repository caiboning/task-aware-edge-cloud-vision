"""Recompute saved calibration accuracy offline; dry-run unless --apply is given."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from toolbar.accuracy import ACCURACY_SCHEMA_VERSION, accuracy_method_for_task
from toolbar.calibration_categories import LOCAL_CATEGORIES
from toolbar.performance_profiles import performance_evaluation
from toolbar.performance_summary import build_performance_profiles


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def files_under(root, filename):
    return sorted(p for p in root.rglob(filename)
                  if not {".accuracy_backups", ".publication_backups"}.intersection(p.parts)
                  and p.resolve().is_relative_to(root))


def paired_sources(root):
    """Index exact run identities; never guess among conflicting answers."""
    sources = defaultdict(dict)
    for path in files_under(root, "results.json"):
        baseline_path = path.with_name("baseline_results.json")
        if not baseline_path.is_file():
            continue
        references = defaultdict(list)
        for reference in read_json(baseline_path):
            references[(reference.get("image"), reference.get("question"))].append(reference)
        for primary in read_json(path):
            for run in (primary, *primary.get("yolo_comparisons", [])):
                if not run.get("run_id"):
                    continue
                matches = references[(run.get("image"), run.get("question"))]
                pair = (run, matches[0] if len(matches) == 1 else None)
                fingerprint = json.dumps(pair, sort_keys=True, ensure_ascii=False)
                sources[run["run_id"]][fingerprint] = pair
    return sources


def migrate_history(data, sources):
    counts = Counter()
    issues = []
    for record in data.get("pipeline_runs", []):
        pairs = list(sources.get(record.get("run_id"), {}).values())
        reason = None
        if len(pairs) != 1:
            reason = "missing_paired_results" if not pairs else "ambiguous_paired_results"
        else:
            run, baseline = pairs[0]
            if not record.get("device_id") or any(record.get(k) != run.get(k) for k in (
                    "device_id", "image", "question", "route", "task_type", "status")):
                reason = "run_identity_mismatch"
            elif baseline is None:
                reason = "missing_or_ambiguous_reference"
        if reason is None:
            record["evaluation"] = performance_evaluation(run, baseline)
            counts["rescored"] += 1
            if record["evaluation"]["automatic_agreement"]:
                counts["automatic_excluded"] += 1
            elif not record["evaluation"]["quality_profile_eligible"]:
                issues.append({"run_id": record.get("run_id"), "image": record.get("image"),
                               "reason": "invalid_evaluation_or_reference"})
                counts["invalid"] += 1
        else:
            record["evaluation"] = {
                **record.get("evaluation", {}), "accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
                "accuracy_score": None, "accuracy_scoring_method": accuracy_method_for_task(record.get("task_type")),
                "evaluation_valid": False, "quality_profile_eligible": False,
                "accuracy_recalculation_required": True, "accuracy_migration_reason": reason,
            }
            counts["unresolved"] += 1
            issues.append({"run_id": record.get("run_id"), "image": record.get("image"), "reason": reason})
    data["accuracy_schema_version"] = ACCURACY_SCHEMA_VERSION
    # Published categories embed source histories as well as aggregate copies.
    for source in data.get("question_calibrations", {}).values():
        embedded_counts, embedded_issues = migrate_history(source["history"], sources)
        source["manifest"]["accuracy_schema_version"] = ACCURACY_SCHEMA_VERSION
        source["manifest"]["accuracy_recalculation_required"] = source["history"]["accuracy_recalculation_required"]
        counts["embedded_rescored"] += embedded_counts["rescored"]
        counts["embedded_unresolved"] += embedded_counts["unresolved"]
        counts["embedded_invalid"] += embedded_counts["invalid"]
        issues.extend(embedded_issues)
    data["accuracy_recalculation_required"] = bool(
        counts["unresolved"] or counts["embedded_unresolved"]
        or any(r.get("evaluation", {}).get("accuracy_recalculation_required")
               for r in data.get("pipeline_runs", []))
        or any(s["history"].get("accuracy_recalculation_required")
               for s in data.get("question_calibrations", {}).values()))
    return counts, issues


def route_key(route):
    return (route["device_id"], route["task_type"], route["route"],
            tuple(sorted((m["model_id"], m["inference_backend"]) for m in route["models"])))


def plan_migration(root, artifacts_root=None):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Calibration directory does not exist: {root}")
    artifacts = Path(artifacts_root).expanduser().resolve() if artifacts_root else root
    if not artifacts.is_dir():
        raise ValueError(f"Artifacts directory does not exist: {artifacts}")
    history_paths = files_under(root, "model_profiles.json")
    if not history_paths:
        raise ValueError(f"No model_profiles.json files found under: {root}")
    sources = paired_sources(artifacts)
    changes, histories = {}, {}
    report = {"root": str(root), "accuracy_schema_version": ACCURACY_SCHEMA_VERSION, "profiles": []}

    def plan(path, data):
        before = path.read_bytes()
        after = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        if json.loads(before.decode("utf-8-sig")) != data:
            changes[path] = (before, after)

    for path in history_paths:
        data = read_json(path)
        counts, issues = migrate_history(data, sources)
        plan(path, data)
        histories[path.parent] = data
        report["profiles"].append({"path": str(path), **counts, "issues": issues})

    for path in files_under(root, "calibration_manifest.json"):
        history = histories.get(path.parent)
        if history is not None:
            manifest = read_json(path)
            manifest["accuracy_schema_version"] = ACCURACY_SCHEMA_VERSION
            manifest["accuracy_recalculation_required"] = history["accuracy_recalculation_required"]
            plan(path, manifest)

    for path in files_under(root, "performance_profiles.json"):
        parent = next((p for p in path.parents if p in histories), None)
        if parent is None:
            continue
        data = histories[parent]
        manifest_path = parent / "calibration_manifest.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        category = data.get("category") or manifest.get("category")
        if category is None and parent.parent.name in LOCAL_CATEGORIES:
            category = parent.parent.name
        reference = manifest.get("environment", {}).get("reference_model")
        updated = build_performance_profiles(data, category=category, reference_model=reference)
        by_route = {route_key(r): r for r in updated["routes"]}
        snapshot = read_json(path)
        for route in snapshot.get("routes", []):
            accuracy = by_route.get(route_key(route), {})
            route["accuracy"] = accuracy.get("accuracy", [])
            route["accuracy_recalculation_required_count"] = accuracy.get("accuracy_recalculation_required_count", 1)
            if "evaluation_coverage" in accuracy:
                route["evaluation_coverage"] = accuracy["evaluation_coverage"]
        snapshot["accuracy_schema_version"] = ACCURACY_SCHEMA_VERSION
        plan(path, snapshot)
    report["changed_files"] = len(changes)
    return changes, report


def apply_changes(root, changes, report):
    """Back up exact original bytes and replace each file atomically."""
    root = Path(root).expanduser().resolve()
    if not changes:
        return None
    for path, (before, _) in changes.items():
        if path.read_bytes() != before:
            raise RuntimeError(f"File changed during migration planning: {path}")
    backup = root / ".accuracy_backups" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    backup.mkdir(parents=True, exist_ok=False)
    for path, (before, _) in changes.items():
        saved = backup / path.relative_to(root)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(before)
    (backup / "migration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    for path, (before, after) in changes.items():
        if path.read_bytes() != before:
            raise RuntimeError(f"Concurrent update detected: {path}; originals saved in {backup}")
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(after)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, path.stat().st_mode & 0o777)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return backup


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Calibration root or question/category directory.")
    parser.add_argument("--artifacts-dir", type=Path, help="Search elsewhere for original paired result files.")
    parser.add_argument("--apply", action="store_true", help="Write changes after backing up all affected files.")
    args = parser.parse_args(argv)
    changes, report = plan_migration(args.root, args.artifacts_dir)
    report["applied"] = args.apply
    if args.apply:
        report["backup_dir"] = str(apply_changes(args.root, changes, report)) if changes else None
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(any(p.get("unresolved") or p.get("embedded_unresolved") or p.get("invalid")
                   or p.get("embedded_invalid") for p in report["profiles"]))


if __name__ == "__main__":
    raise SystemExit(main())
