"""Benchmark the real Qwen classifier and initial router against fixed labels.

Run from the project environment: python test_router.py
This does not run detectors, visual answering, cloud APIs, or device selection.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

from toolbar.profiler import collect_stage_profiles
from toolbar.router import route_task


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "test/data/router_questions.json"
CATEGORIES = ("existence", "counting", "listing", "attribute", "ocr", "complex")
ROUTES = ("DETECTIONS", "CROP", "FULL_IMAGE", "CLOUD_ANSWER")


def load_dataset(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = data["cases"]
    if data.get("schema_version") != 1 or not cases:
        raise ValueError("Expected a nonempty schema-version-1 dataset")
    ids, questions = set(), set()
    for case in cases:
        if (not case.get("id") or case["id"] in ids or not case.get("question", "").strip()
                or case["question"].strip().casefold() in questions):
            raise ValueError("Missing/duplicate case ID or question")
        if case.get("expected_category") not in CATEGORIES or case.get("expected_route") not in ROUTES:
            raise ValueError(f"Invalid expected label: {case['id']}")
        for key in ("expected_target", "expected_attribute"):
            if key not in case or (case[key] is not None and not isinstance(case[key], str)):
                raise ValueError(f"Invalid {key}: {case['id']}")
        ids.add(case["id"])
        questions.add(case["question"].strip().casefold())
    return data


def evaluate_case(case, classify):
    """Use independently authored labels; never derive gold labels from predictions."""
    row = {**case, "task_plan": None, "decisions": [], "predicted_category": "ERROR",
           "predicted_route": "ERROR", "classification_correct": False, "route_correct": False,
           "error": None, "oracle_error": None, "oracle_route": None, "oracle_route_correct": False}
    with collect_stage_profiles() as stages:
        try:
            gold_task = {"task_type": case["expected_category"], "target": case["expected_target"],
                         "attribute": case["expected_attribute"]}
            row["oracle_decision"] = route_task(gold_task, question=case["question"])
            row["oracle_route"] = row["oracle_decision"]["route"]
            row["oracle_route_correct"] = row["oracle_route"] == case["expected_route"]
        except Exception as error:
            row["oracle_error"] = f"{type(error).__name__}: {error}"
        started = time.perf_counter()
        try:
            row["task_plan"] = classify(case["question"])
            row["classification_latency_ms"] = (time.perf_counter() - started) * 1000
            tasks = row["task_plan"]["tasks"]
            if not isinstance(tasks, list) or not tasks:
                raise ValueError("Classifier returned no task list")
            if any(not isinstance(task, dict) or task.get("task_type") not in CATEGORIES for task in tasks):
                raise ValueError("Classifier returned an invalid semantic category")
            row["predicted_category"] = tasks[0]["task_type"] if len(tasks) == 1 else "MULTIPLE"
            row["classification_correct"] = row["predicted_category"] == case["expected_category"]
            route_started = time.perf_counter()
            row["decisions"] = [route_task(task, question=case["question"]) for task in tasks]
            row["routing_latency_ms"] = (time.perf_counter() - route_started) * 1000
            row["predicted_route"] = row["decisions"][0]["route"] if len(tasks) == 1 else "MULTIPLE"
            row["route_correct"] = row["predicted_route"] == case["expected_route"]
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        row.setdefault("classification_latency_ms", (time.perf_counter() - started) * 1000)
        row["stage_profiles"] = list(stages)
    row["joint_correct"] = row["classification_correct"] and row["route_correct"]
    return row


def confusion_matrix(rows, expected_key, predicted_key, labels):
    predicted_labels = [*labels, "MULTIPLE", "ERROR"]
    counts = [[0 for _ in predicted_labels] for _ in labels]
    for row in rows:
        predicted = row.get(predicted_key)
        if predicted not in predicted_labels:
            predicted = "ERROR"
        counts[labels.index(row[expected_key])][predicted_labels.index(predicted)] += 1
    return {"expected_labels": list(labels), "predicted_labels": predicted_labels, "counts": counts}


def metrics(rows):
    total = len(rows)
    result = {"questions": total, "errors": sum(r["error"] is not None for r in rows),
              "multiple_task_predictions": sum(r["predicted_category"] == "MULTIPLE" for r in rows)}
    for metric, key in (("classification", "classification_correct"), ("route", "route_correct"),
                        ("joint", "joint_correct"), ("oracle_route", "oracle_route_correct")):
        correct = sum(r[key] for r in rows)
        result[f"{metric}_correct"] = correct
        result[f"{metric}_accuracy"] = correct / total if total else None
    return result


def summarize(rows, planned):
    return {"status": "COMPLETE" if len(rows) == planned else "INCOMPLETE", "planned_questions": planned,
            **metrics(rows),
            "per_category": {label: metrics([r for r in rows if r["expected_category"] == label]) for label in CATEGORIES},
            "per_variant": {label: metrics([r for r in rows if r.get("variant") == label])
                            for label in sorted({r.get("variant", "unspecified") for r in rows})},
            "classification_confusion": confusion_matrix(rows, "expected_category", "predicted_category", CATEGORIES),
            "route_confusion": confusion_matrix(rows, "expected_route", "predicted_route", ROUTES)}


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row.get(key), ensure_ascii=False) if isinstance(row.get(key), (list, dict))
                             else row.get(key) for key in fields})


def write_report(output, rows, summary):
    write_json(output / "results.json", rows)
    write_json(output / "summary.json", summary)
    fields = ["id", "question", "variant", "expected_category", "predicted_category", "classification_correct",
              "expected_route", "predicted_route", "route_correct", "joint_correct", "expected_target",
              "expected_attribute", "task_plan", "decisions", "oracle_route", "oracle_route_correct",
              "classification_latency_ms", "error"]
    write_csv(output / "results.csv", rows, fields)
    mistakes = [r for r in rows if not r["joint_correct"]]
    write_csv(output / "mistakes.csv", mistakes, fields)
    for name in ("classification", "route"):
        matrix = summary[f"{name}_confusion"]
        with (output / f"{name}_confusion.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["expected / predicted", *matrix["predicted_labels"]])
            writer.writerows([label, *counts] for label, counts in zip(matrix["expected_labels"], matrix["counts"]))
    def rate(value):
        return f"{value:.2%}" if value is not None else "N/A"
    lines = ["Question Classification and Initial Routing Benchmark", "=" * 52,
             f"Status: {summary['status']}; attempted/planned: {len(rows)}/{summary['planned_questions']}",
             "Labels: assistant-authored before inference; not independently human-reviewed.",
             "Scope: questions only; no visual answering or device-aware model selection.",
             "Each question expects exactly one task. Multiple predictions and errors stay in the denominator.",
             "Route accuracy is scored independently of classification; joint accuracy requires both.",
             "Oracle route accuracy supplies the annotated task/target directly to the real router.", ""]
    for name in ("classification", "route", "joint", "oracle_route"):
        lines.append(f"{name}: {summary[name + '_correct']}/{len(rows)} = {rate(summary[name + '_accuracy'])}")
    lines.extend(["", "Per category (classification / route / joint):"])
    for label, group in summary["per_category"].items():
        lines.append(f"  {label:12} n={group['questions']:3}  " + " / ".join(
            rate(group[f"{name}_accuracy"]) for name in ("classification", "route", "joint")))
    lines.extend(["", "Mistakes:"])
    for row in mistakes:
        lines.extend([f"{row['id']}: {row['question']}",
                      f"  expected: {row['expected_category']} / {row['expected_route']}",
                      f"  predicted: {row['predicted_category']} / {row['predicted_route']}",
                      f"  task plan: {json.dumps(row['task_plan'], ensure_ascii=False)}"])
        if row["error"]:
            lines.append(f"  error: {row['error']}")
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_matrices(output, summary):
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    for name in ("classification", "route"):
        matrix = summary[f"{name}_confusion"]
        # Plot only real categories/routes; retain failure columns in saved statistics.
        predicted_labels = list(matrix["expected_labels"])
        columns = [matrix["predicted_labels"].index(label) for label in predicted_labels]
        values = np.array(matrix["counts"])[:, columns]
        fig, ax = plt.subplots(figsize=(10, 6.5))
        graphic = ax.imshow(values, cmap="Blues", vmin=0)
        ax.set(xticks=range(values.shape[1]), yticks=range(values.shape[0]),
               xticklabels=predicted_labels, yticklabels=matrix["expected_labels"],
               xlabel="Predicted", ylabel="Expected", title=f"{name.title()} confusion matrix")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, str(value), ha="center", va="center", color="white" if value > values.max() / 2 else "black")
        fig.colorbar(graphic, ax=ax, label="Questions")
        fig.tight_layout()
        for extension in ("png", "svg"):
            fig.savefig(output / f"{name}_confusion.{extension}", dpi=180)
        plt.close(fig)


class RecordingBackend:
    """Delegate unchanged inference arguments while retaining the raw model response."""
    def __init__(self, backend):
        self.backend = backend
        self.response = None

    def create_chat_completion(self, *args, **kwargs):
        self.response = self.backend.create_chat_completion(*args, **kwargs)
        return self.response

    def __getattr__(self, name):
        return getattr(self.backend, name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, help="New directory; existing runs are never overwritten.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N questions for a smoke test.")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    dataset = load_dataset(args.dataset)
    cases = dataset["cases"][:args.limit]
    output = (args.output_dir or ROOT / "outputs/router_test" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "questions.json", {**dataset, "cases": cases})
    print(f"Artifacts: {output}", flush=True)
    from models.Qwen import llm as module
    import llama_cpp
    metadata = {"status": "RUNNING", "started_at": datetime.now(timezone.utc).isoformat(),
                "dataset": str(args.dataset.resolve()), "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                "questions": len(cases), "category_counts": dict(Counter(c["expected_category"] for c in cases)),
                "python": platform.python_version(), "platform": platform.platform(), "llama_cpp_version": llama_cpp.__version__,
                "model_path": str(module.MODEL_PATH), "model_size_bytes": module.MODEL_PATH.stat().st_size,
                "n_ctx": module.N_CTX, "n_threads": module.N_THREADS, "max_tokens": module.MAX_TOKENS,
                "temperature": 0.0, "n_gpu_layers": 0,
                "prompt_sha256": hashlib.sha256(module.TASK_SYSTEM_PROMPT.encode()).hexdigest(),
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (ROOT / "models/Qwen/llm.py", ROOT / "toolbar/router.py", Path(__file__).resolve())}}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    metadata["git_commit"] = head.stdout.strip() if head.returncode == 0 else None
    write_json(output / "metadata.json", metadata)
    rows, model = [], None
    try:
        started = time.perf_counter()
        model = module.LocalLLM()
        recorder = RecordingBackend(model.model)
        model.model = recorder
        metadata["model_load_ms"] = (time.perf_counter() - started) * 1000
        with (output / "results.jsonl").open("x", encoding="utf-8") as checkpoint:
            for index, case in enumerate(cases, 1):
                recorder.response = None
                row = evaluate_case(case, model.understand_task)
                row["raw_response"] = recorder.response
                rows.append(row)
                checkpoint.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                checkpoint.flush()
                print(f"[{index}/{len(cases)}] {case['id']}: {row['predicted_category']} / {row['predicted_route']} "
                      f"category={'OK' if row['classification_correct'] else 'WRONG'} "
                      f"route={'OK' if row['route_correct'] else 'WRONG'} "
                      f"{row['classification_latency_ms'] / 1000:.2f}s", flush=True)
    except KeyboardInterrupt:
        metadata["interrupted"] = True
        print("Interrupted; completed predictions are retained.", flush=True)
    except Exception as error:
        metadata["error"] = f"{type(error).__name__}: {error}"
        print(metadata["error"], flush=True)
    finally:
        summary = summarize(rows, len(cases))
        metadata.update(status=summary["status"], finished_at=datetime.now(timezone.utc).isoformat())
        write_json(output / "metadata.json", metadata)
        write_report(output, rows, summary)
        if model is not None:
            model.model.close()
    if not args.no_plots:
        plot_matrices(output, summary)
    print(json.dumps({key: summary[key] for key in ("status", "questions", "classification_accuracy",
                                                   "route_accuracy", "joint_accuracy", "oracle_route_accuracy")}, indent=2))
    print(f"Report: {output / 'report.txt'}")
    return 0 if summary["status"] == "COMPLETE" and not summary["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
