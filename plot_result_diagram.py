#!/usr/bin/env python3
"""Generate latency breakdown and relative payload–accuracy diagrams from published calibration profiles. Run in the project repository; uses its existing decision accuracy implementation."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

CATEGORIES = ('existence', 'counting', 'listing', 'attribute_vlm',
              'attribute_yolo', 'text', 'text_yolo', 'cloud')
CATEGORY_TITLES = {
    'existence': 'Existence', 'counting': 'Counting', 'listing': 'Listing',
    'attribute_vlm': 'Attribute (VLM)', 'attribute_yolo': 'Attribute (YOLO)',
    'text': 'OCR (VLM)', 'text_yolo': 'OCR (YOLO)', 'cloud': 'Cloud',
}
METHODS = {'EXISTENCE': 'exact_agreement', 'COUNT': 'exact_agreement',
           'LIST': 'jaccard', 'ATTRIBUTE': 'exact_agreement', 'TEXT': 'word_f1'}
STAGES = {'qwen_classification': 'Qwen classifier', 'yolo_detection': 'YOLO',
          'smolvlm_inference': 'VLM', 'deepseek_cloud_inference': 'Cloud',
          'image_crop': 'Crop / OCR', 'ocr_text_detection': 'Crop / OCR',
          'ocr_region_assessment': 'Crop / OCR', 'ocr_dual_validation': 'Crop / OCR',
          'router_decision': 'Routing / answer', 'device_router_decision': 'Routing / answer',
          'local_detection_answer': 'Routing / answer'}
PARTS = ('Qwen classifier', 'YOLO', 'VLM', 'Cloud', 'Crop / OCR',
         'Routing / answer', 'Other / overhead')
COLORS = ('#4777b2', '#e39a38', '#319e89', '#9970ab', '#a9a45d', '#8494a2', '#d4d8dd')
ROOT = Path(__file__).resolve().parent


def number(v):
    return type(v) in (int, float) and math.isfinite(v) and v >= 0


def model_name(value):
    if not value:
        return 'Unknown model'
    name = str(value).replace('\\', '/').rsplit('/', 1)[-1]
    return {'yolo11n_ncnn_model': 'YOLO11n', 'yolo11s_ncnn_model': 'YOLO11s',
            'yolov8n_ncnn_model': 'YOLOv8n'}.get(name.lower(), str(value))


def candidate(run):
    # Group by the actual local model, irrespective of fallback route.
    # Keep cloud-only runs separate; never attribute them to a local model.
    local, cloud = [], []
    for stage in run.get('stages', []):
        kind = stage.get('stage')
        if kind not in ('yolo_detection', 'smolvlm_inference', 'deepseek_cloud_inference'):
            continue
        name = model_name(stage.get('model') or stage.get('model_path'))
        names = cloud if kind == 'deepseek_cloud_inference' else local
        if name not in names:
            names.append(name)
    return (' + '.join(local or cloud) if local or cloud else 'Unknown model', 'ALL_ROUTES')


def natural_key(value):
    return tuple(int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', value))


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1] if values else None


def latency_parts(run):
    """Add each logged stage once. Include Qwen loading only from residual budget."""
    total = (run.get('summary') or {}).get('total_latency_ms')
    if not number(total) or run.get('classification_reused') is not False:
        return None
    stages = run.get('stages', [])
    if not stages or any(not number(s.get('latency_ms')) for s in stages):
        return None
    parts = dict.fromkeys(PARTS, 0.0)
    for s in stages:
        parts[STAGES.get(s.get('stage'), 'Other / overhead')] += s['latency_ms']
    remainder = total - sum(parts.values())
    # Do not fabricate a breakdown when timers overlap materially.
    if remainder < -0.05:
        return None
    qload = (run.get('summary') or {}).get('qwen_model_loading_ms')
    if number(qload) and 0 < qload <= remainder + 0.001:
        parts['Qwen classifier'] += qload
        remainder -= qload
    parts['Other / overhead'] += max(0, remainder)
    return parts


def setup_plot():
    import matplotlib
    matplotlib.use('Agg')  # Works on a headless Jetson over SSH.
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'figure.dpi': 130})
    return plt





# ============================================================
# Configuration
# ============================================================

MIB = 1024 ** 2

DEFAULT_PROFILE_DIR = (
    ROOT / "outputs" / "jetson_calibration"
)

DEFAULT_OUTPUT_DIR = (
    ROOT / "result_diagram"
)

MODEL_COLORS = {
    "YOLO": "#4777B2",
    "VLM": "#E3A447",
    "Cloud": "#319E89",
    "Other": "#8494A2",
}

QUESTION_COLORS = dict(zip(CATEGORIES, ("#4477AA", "#EE7733", "#228833", "#AA3377", "#AA3377", "#0099AA", "#0099AA", "#777777")))
CATEGORY_ALIASES = {
    "ocr": ("text",),
    "yolo": ("existence", "counting", "listing"),
    "vlm": ("attribute_vlm", "text"),
    "all": CATEGORIES,
}

ACCURACY_LABELS = {
    "word_f1": "Stored Word-level F1",
    "jaccard": "Jaccard Similarity",
    "exact_agreement": "Exact Agreement",
}


# ============================================================
# Model Identification
# ============================================================

def display_model_name(name):

    name = re.sub(
        r"qwen3-vl:(\d+)b-instruct",
        r"Qwen3-VL \1B",
        name,
        flags=re.I,
    )

    return name


def model_family(runs):

    stages = {
        stage.get("stage")
        for run in runs
        for stage in run.get("stages", [])
    }

    if "smolvlm_inference" in stages:
        return "VLM"

    if "yolo_detection" in stages:
        return "YOLO"

    if "deepseek_cloud_inference" in stages:
        return "Cloud"

    return "Other"


def uses_cloud(run):

    return any(
        stage.get("stage") == "deepseek_cloud_inference"
        for stage in run.get("stages", [])
    )


# ============================================================
# Accuracy Measurement
# ============================================================

def valid_accuracy(run, reference):

    evaluation = run.get("evaluation") or {}

    task = run.get("task_type")

    method = METHODS.get(task)

    if method is None:
        return None

    if run.get("status") != "SUCCESS":
        return None

    if evaluation.get("accuracy_schema_version") != 2:
        return None

    if evaluation.get("accuracy_scoring_method") != method:
        return None

    if evaluation.get("evaluation_valid") is not True:
        return None

    if evaluation.get("quality_profile_eligible") is not True:
        return None

    if evaluation.get("reference_status") != "SUCCESS":
        return None

    if evaluation.get("accuracy_recalculation_required") is True:
        return None

    if evaluation.get("automatic_agreement") is True:
        return None

    if not reference:
        return None

    if evaluation.get("reference_models") != [reference]:
        return None

    # Plot the stored original score, not the decision-only validated F1.
    score = evaluation.get("accuracy_score")

    if not number(score):
        return None

    if score > 1:
        return None

    # Valid zero-score samples are retained.

    return float(score)


# ============================================================
# Payload Measurement
# ============================================================

def valid_payload(run):

    if run.get("status") != "SUCCESS":
        return None

    payload = run.get("payload_metrics")

    if not isinstance(payload, dict):
        return None

    if payload.get("measurement_complete") is not True:
        return None

    fields = (
        "static_payload_bytes",
        "runtime_payload_bytes",
        "network_payload_bytes",
        "total_payload_bytes",
    )

    if any(
        not number(payload.get(field))
        for field in fields
    ):
        return None

    return {
        field: float(payload[field])
        for field in fields
    }


# ============================================================
# Reference Model
# ============================================================

def resolve_reference(data):

    reference = (
        data.get("compatibility") or {}
    ).get("reference_model")

    if reference:
        return reference

    references = {
        reference
        for run in data.get("pipeline_runs", [])
        for reference in (
            run.get("evaluation") or {}
        ).get("reference_models", [])
        if reference
    }

    if len(references) == 1:
        return next(iter(references))

    return None


# ============================================================
# Calibration Record Grouping
# ============================================================

def group_records(data):

    runs = data.get("pipeline_runs", [])

    run_ids = Counter(
        run.get("run_id")
        for run in runs
    )

    groups = defaultdict(list)

    for run in runs:

        run_id = run.get("run_id")

        if not run_id:
            continue

        if run_ids[run_id] != 1:
            continue

        device = run.get("device_id")
        question = run.get("question")
        task = run.get("task_type")

        if not device or not question or not task:
            continue

        if run.get("task_types") != [task]:
            continue

        groups[
            (device, question, task)
        ].append(run)

    return groups


def group_models(records):

    groups = defaultdict(list)

    for run in records:

        model, route = candidate(run)

        if model == "Unknown model":
            continue

        groups[(model, route)].append(run)

    return groups


# ============================================================
# Model Statistics
# ============================================================

def summarize_model(
    model,
    route,
    runs,
    reference,
    target,
):

    accuracy_scores = []
    payload_records = []

    paired_accuracy = []
    paired_payloads = []

    cloud_runs = 0
    reused_classification_runs = 0

    for run in runs:

        if uses_cloud(run):
            cloud_runs += 1

        if run.get("classification_reused") is True:
            reused_classification_runs += 1

        score = valid_accuracy(
            run,
            reference,
        )

        payload = valid_payload(run)

        if score is not None:
            accuracy_scores.append(score)

        if payload is not None:
            payload_records.append(payload)

        # Use the same sample population for both axes.
        # Missing payloads and invalid stored scores
        # must not be replaced with zero.

        if score is not None and payload is not None:

            paired_accuracy.append(score)

            paired_payloads.append(payload)

    def average_payload(field):

        if not paired_payloads:
            return None

        return mean(
            payload[field]
            for payload in paired_payloads
        )

    accuracy = (
        mean(paired_accuracy)
        if paired_accuracy
        else None
    )

    static_bytes = average_payload(
        "static_payload_bytes"
    )

    runtime_bytes = average_payload(
        "runtime_payload_bytes"
    )

    network_bytes = average_payload(
        "network_payload_bytes"
    )

    total_bytes = average_payload(
        "total_payload_bytes"
    )

    total_mib = (
        total_bytes / MIB
        if total_bytes is not None
        else None
    )

    accuracy_percent = (
        accuracy * 100
        if accuracy is not None
        else None
    )

    meets_target = (
        accuracy >= target
        if accuracy is not None
        and target is not None
        else None
    )

    family = model_family(runs)

    return {
        "model": model,

        "display_model": display_model_name(model),

        "model_family": family,

        "route": route,

        "total_runs": len(runs),

        "successful_runs": sum(
            run.get("status") == "SUCCESS"
            for run in runs
        ),

        "accuracy_samples": len(
            accuracy_scores
        ),

        "payload_samples": len(
            payload_records
        ),

        "paired_samples": len(
            paired_accuracy
        ),

        "paired_coverage_percent": (
            len(paired_accuracy)
            / len(runs)
            * 100
            if runs
            else None
        ),

        "cloud_runs": cloud_runs,

        "classification_reused_runs": (
            reused_classification_runs
        ),

        "accuracy_percent": accuracy_percent,

        "all_valid_accuracy_percent": (
            mean(accuracy_scores) * 100
            if accuracy_scores
            else None
        ),

        "average_static_payload_bytes": static_bytes,

        "average_runtime_payload_bytes": runtime_bytes,

        "average_network_payload_bytes": network_bytes,

        "average_total_payload_bytes": total_bytes,

        "average_total_payload_mib": total_mib,

        "accuracy_target_percent": (
            target * 100
            if target is not None
            else None
        ),

        "meets_accuracy_target": meets_target,

        "plottable": (
            accuracy_percent is not None
            and total_mib is not None
        ),
    }


# ============================================================
# CSV Output
# ============================================================

def write_csv(
    directory,
    category,
    device,
    question,
    task,
    reference,
    statistics,
):

    output_path = (
        directory / "payload_accuracy.csv"
    )

    fields = [
        "category",
        "device",
        "question",
        "task",
        "reference_model",
        "accuracy_method",
        "model",
        "display_model",
        "model_family",
        "route",
        "total_runs",
        "successful_runs",
        "accuracy_samples",
        "payload_samples",
        "paired_samples",
        "paired_coverage_percent",
        "cloud_runs",
        "classification_reused_runs",
        "accuracy_percent",
        "all_valid_accuracy_percent",
        "average_static_payload_bytes",
        "average_runtime_payload_bytes",
        "average_network_payload_bytes",
        "average_total_payload_bytes",
        "average_total_payload_mib",
        "accuracy_target_percent",
        "meets_accuracy_target",
        "plottable",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for row in statistics:

            writer.writerow({
                "category": category,
                "device": device,
                "question": question,
                "task": task,
                "reference_model": reference,
                "accuracy_method": (
                    ACCURACY_LABELS.get(
                        METHODS.get(task),
                        "Unavailable",
                    )
                ),
                **row,
            })

    return output_path


# ============================================================
# Scatter Label Placement
# ============================================================

def place_labels(fig, ax, points):
    """Place labels in display coordinates, avoiding other labels and all markers."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer)
    positions = [ax.transData.transform((p['average_total_payload_mib'], p['accuracy_percent'])) for p in points]
    radius = max(12, (10+5*(max(Counter(tuple(p) for p in positions).values(), default=1)-1))/2+3) * fig.dpi / 72
    occupied = [Bbox.from_extents(x-radius, y-radius, x+radius, y+radius) for x,y in positions]
    annotations = []
    # Try nearby placements first, then progressively wider offsets.
    offsets = [(0,18),(0,-18),(24,18),(-24,18),(24,-18),(-24,-18)]
    offsets += [(dx,dy) for r in (35,55,80,110,150,200,250) for dx,dy in ((0,r),(0,-r),(r,0),(-r,0),(r,r),(-r,r),(r,-r),(-r,-r))]
    for point in points:
        xy = (point['average_total_payload_mib'], point['accuracy_percent'])
        for dx,dy in offsets:
            ann = ax.annotate(point['display_model'], xy=xy, xytext=(dx,dy),
                textcoords='offset points', ha='center', va='center', fontsize=11,
                color=QUESTION_COLORS.get(point.get('category'), '#202020'), zorder=10, annotation_clip=False)
            box = ann.get_window_extent(renderer).expanded(1.10, 1.25)
            if (bounds.contains(box.x0, box.y0) and bounds.contains(box.x1, box.y1)
                    and not any(box.overlaps(other) for other in occupied)):
                occupied.append(box)
                annotations.append(ann)
                break
            ann.remove()
        else:
            # Use a separate legend for dense or exactly coincident points.
            for ann in annotations:
                ann.remove()
            from matplotlib.lines import Line2D
            handles = []
            coincident = defaultdict(list)
            for p in points:
                coincident[(p['average_total_payload_mib'], p['accuracy_percent'])].append(p)
            for i,(xy, members) in enumerate(coincident.items(), 1):
                marker = '$'+str(i)+'$'
                color = QUESTION_COLORS[members[0]['category']] if 'category' in members[0] else MODEL_COLORS.get(members[0]['model_family'], MODEL_COLORS['Other'])
                ax.scatter(*xy, marker=marker, s=80, color='white', zorder=12)
                handles.append(Line2D([], [], marker=marker, linestyle='none', color=color,
                                      markersize=10, label=' / '.join(p['display_model'] + (' (' + CATEGORY_TITLES[p['category']] + ')' if 'category' in p else '') for p in members)))
            ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02,1),
                      frameon=False, fontsize=9)
            return
    # Draw leader lines for more distant labels, beneath text and markers.
    for ann in annotations:
        dx,dy = ann.get_position()
        if abs(dx)>24 or abs(dy)>24:
            ax.annotate('', xy=ann.xy, xytext=(dx,dy), textcoords='offset points',
                        arrowprops={'arrowstyle':'-', 'color':'#888888', 'lw':.7}, zorder=3)


# ============================================================
# Payload–Accuracy Trade-off Diagram
# ============================================================

def draw_diagram(
    plt,
    directory,
    category,
    task,
    statistics,
    target,
    xscale,
):

    from matplotlib.ticker import (
        PercentFormatter,
        MaxNLocator,
        FuncFormatter,
    )

    points = [
        row
        for row in statistics
        if row["plottable"]
    ]

    if not points:

        print(
            f"SKIP diagram {category}: "
            "no paired valid accuracy and payload samples"
        )

        return False

    points.sort(
        key=lambda row: (
            row["average_total_payload_mib"],
            row["accuracy_percent"],
        )
    )

    fig, ax = plt.subplots(
        figsize=(13, 8.5),
    )

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    fig.subplots_adjust(
        left=0.14,
        right=0.94,
        top=0.84,
        bottom=0.25,
    )

    # --------------------------------------------------------
    # Title
    # --------------------------------------------------------

    fig.suptitle(
        f"{CATEGORY_TITLES.get(category, category)} -- Payload–Accuracy Trade-off",
        fontsize=17,
        fontweight="bold",
        y=0.96,
    )

    category_title = CATEGORY_TITLES.get(
        category,
        category,
    )

    accuracy_label = ACCURACY_LABELS.get(
        METHODS.get(task),
        "Accuracy",
    )

    # --------------------------------------------------------
    # Scatter Points
    # --------------------------------------------------------

    coincident_counts = Counter((p["average_total_payload_mib"], p["accuracy_percent"]) for p in points)
    seen_positions = Counter()
    for point in points:

        x = point[
            "average_total_payload_mib"
        ]

        y = point[
            "accuracy_percent"
        ]

        color = QUESTION_COLORS.get(point.get("category"), MODEL_COLORS.get(point["model_family"], MODEL_COLORS["Other"]))

        xy = (x, y)
        seen_positions[xy] += 1
        rank = seen_positions[xy]
        if rank == 1:
            ax.scatter(x, y, s=100, color=color, edgecolors="white", linewidths=.8, zorder=5)
        else:
            ax.scatter(x, y, s=(10 + 5*(rank-1))**2, facecolors="none", edgecolors=color, linewidths=1.5, zorder=5)


    # --------------------------------------------------------
    # X Axis
    # --------------------------------------------------------

    x_values = [
        point["average_total_payload_mib"]
        for point in points
    ]

    x_min, x_max = min(x_values), max(x_values)
    if xscale == 'log':
        if x_min <= 0:
            raise ValueError('Logarithmic payload axis requires positive payload values. Use --xscale linear.')
        ax.set_xscale('log')
        lo, hi = math.log(x_min), math.log(x_max)
        span = hi-lo if hi>lo else 0.2
        lower, upper = math.exp(lo-.25*span), math.exp(hi+.25*span)
        mid = math.sqrt(x_min*x_max)
    else:
        span = x_max-x_min if x_max>x_min else max(abs(x_max)*.02, .001)
        lower, upper = max(0, x_min-.25*span), x_max+.25*span
        mid = (x_min+x_max)/2
    ax.set_xlim(lower, upper)
    if x_min == x_max:
        ax.set_xticks([x_min], ['Medium'])
    else:
        ax.set_xticks([x_min, mid, x_max], ['Low', 'Medium', 'High'])
    from matplotlib.ticker import NullLocator, NullFormatter
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    x_label = 'Relative Payload' + (' (log scale)' if xscale == 'log' else '')

    ax.set_xlabel(
        x_label,
        fontsize=15,
        labelpad=15,
    )

    # --------------------------------------------------------
    # Y Axis
    # --------------------------------------------------------

    y_values = [
        point["accuracy_percent"]
        for point in points
    ]

    if target is not None:

        y_values.append(
            target * 100
        )

    y_min = max(
        0,
        int((min(y_values) - 10) // 10) * 10,
    )

    ax.set_ylim(
        y_min,
        108,
    )

    ax.set_yticks(
        range(y_min, 101, 10)
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(
            xmax=100,
            decimals=0,
        )
    )

    ax.set_ylabel(
        "Accuracy",
        fontsize=15,
        labelpad=12,
    )

    # --------------------------------------------------------
    # Accuracy Constraint
    # --------------------------------------------------------

    if target is not None:

        target_percent = (
            target * 100
        )

        ax.axhline(
            y=target_percent,
            color="#319E89",
            linestyle=(0, (5, 4)),
            linewidth=1.8,
            zorder=2,
        )

        ax.text(
            0.98,
            1.015,
            f"Accuracy target ({target_percent:g}%)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            color="#319E89",
            fontsize=12,
        )

    # --------------------------------------------------------
    # Grid and Axis Style
    # --------------------------------------------------------

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        color="#DDDDDD",
        linewidth=1.0,
        alpha=0.85,
    )

    ax.grid(
        axis="x",
        visible=False,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for side in ("left", "bottom"):

        ax.spines[side].set_color(
            "#888888"
        )

        ax.spines[side].set_linewidth(
            1.3
        )

    ax.tick_params(
        axis="both",
        labelsize=12,
        length=0,
        pad=8,
    )

    # --------------------------------------------------------
    # Model Labels
    # --------------------------------------------------------

    place_labels(
        fig,
        ax,
        points,
    )

    from matplotlib.lines import Line2D
    cats = [c for c in CATEGORIES if any(p.get("category") == c for p in points)]
    if cats:
        fig.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=QUESTION_COLORS[c], label=CATEGORY_TITLES[c], markersize=8) for c in cats], loc="upper center", bbox_to_anchor=(.53,.91), ncol=min(5,len(cats)), frameon=False, fontsize=10)

    # --------------------------------------------------------
    # Measurement Notes
    # --------------------------------------------------------

    notes = [
        "Low / Medium / High are relative to this model-family chart, not fixed thresholds.",
        "Payload = observable static + runtime + network bytes.",
        "Accuracy uses stored accuracy_score (OCR is not necessarily validated F1).",
    ]

    if any(
        point["cloud_runs"] > 0
        for point in points
    ):

        notes.append(
            "Cloud internal model and inference costs are excluded."
        )

    if any(
        point["classification_reused_runs"] > 0
        for point in points
    ):

        notes.append(
            "Some comparison runs reuse question classification."
        )

    if target is None:

        notes.append(
            "No minimum accuracy constraint configured."
        )

    fig.text(
        0.5,
        0.035,
        "\n".join(notes),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#666666",
        linespacing=1.4,
    )

    # --------------------------------------------------------
    # Save Diagram
    # --------------------------------------------------------

    output_path = (
        directory / "payload_accuracy.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(
        f"Diagram: {output_path}"
    )

    return True




def _draw_tradeoff_axis(fig, ax, category, task, points, target, xscale, show_legend=True):

    from matplotlib.ticker import PercentFormatter
    if not points:
        ax.text(0.5, 0.5, 'No plottable data', transform=ax.transAxes, ha='center', va='center', color='#555555')
        ax.set_axis_off()
        return []

    points = sorted(points, key=lambda row: (row["average_total_payload_mib"], row["accuracy_percent"]))

    category_title = CATEGORY_TITLES.get(category, category)

    coincident_counts = Counter((p["average_total_payload_mib"], p["accuracy_percent"]) for p in points)
    seen_positions = Counter()
    for point in points:
        x = point["average_total_payload_mib"]
        y = point["accuracy_percent"]
        color = QUESTION_COLORS.get(point.get("category"), MODEL_COLORS.get(point["model_family"], MODEL_COLORS["Other"]))
        xy = (x, y)
        seen_positions[xy] += 1
        rank = seen_positions[xy]
        if rank == 1:
            ax.scatter(x, y, s=100, color=color, edgecolors='white', linewidths=.8, zorder=5)
        else:
            ax.scatter(x, y, s=(10 + 5*(rank-1))**2, facecolors='none', edgecolors=color, linewidths=1.5, zorder=5)

    x_values = [point["average_total_payload_mib"] for point in points]
    x_min, x_max = min(x_values), max(x_values)
    if xscale == 'log':
        if x_min <= 0:
            raise ValueError('Logarithmic payload axis requires positive payload values. Use --xscale linear.')
        ax.set_xscale('log')
        lo, hi = math.log(x_min), math.log(x_max)
        span = hi-lo if hi>lo else 0.2
        lower, upper = math.exp(lo-.25*span), math.exp(hi+.25*span)
        mid = math.sqrt(x_min*x_max)
    else:
        span = x_max-x_min if x_max>x_min else max(abs(x_max)*.02, .001)
        lower, upper = max(0, x_min-.25*span), x_max+.25*span
        mid = (x_min+x_max)/2
    ax.set_xlim(lower, upper)
    if x_min == x_max:
        ax.set_xticks([x_min], ['Medium'])
    else:
        ax.set_xticks([x_min, mid, x_max], ['Low', 'Medium', 'High'])
    from matplotlib.ticker import NullLocator, NullFormatter
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    x_label = 'Relative Payload' + (' (log scale)' if xscale == 'log' else '')
    ax.set_xlabel(x_label, fontsize=13, labelpad=12)

    y_values = [point['accuracy_percent'] for point in points]
    if target is not None:
        y_values.append(target * 100)
    y_min = max(0, int((min(y_values) - 10) // 10) * 10)
    ax.set_ylim(y_min, 108)
    ax.set_yticks(range(y_min, 101, 10))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_ylabel('Accuracy', fontsize=13, labelpad=10)

    if target is not None:
        target_percent = target * 100
        ax.axhline(y=target_percent, color='#319E89', linestyle=(0,(5,4)), linewidth=1.8, zorder=2)
        ax.text(0.98, 1.015, f'Accuracy target ({target_percent:g}%)', transform=ax.transAxes, ha='right', va='bottom', color='#319E89', fontsize=10)

    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#DDDDDD', linewidth=1.0, alpha=0.85)
    ax.grid(axis='x', visible=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#888888')
        ax.spines[side].set_linewidth(1.3)
    ax.tick_params(axis='both', labelsize=11, length=0, pad=8)
    ax.set_title(category_title, fontsize=14, fontweight='bold', pad=10)

    place_labels(fig, ax, points)

    if show_legend:
        from matplotlib.lines import Line2D
        cats = [c for c in CATEGORIES if any(p.get('category') == c for p in points)]
        if cats:
            return [Line2D([], [], marker='o', linestyle='none', color=QUESTION_COLORS[c], label=CATEGORY_TITLES[c], markersize=8) for c in cats]
    return []


def draw_family_subplots(plt, output_dir, family_rows, target, xscale):
    count = 0
    for family, rows in family_rows:
        if not rows:
            continue
        categories = [c for c in CATEGORIES if any(r['category'] == c for r in rows)]
        n = len(categories)
        cols = min(3, n) if family == 'YOLO' else min(2, n)
        nrows = math.ceil(n / cols)
        fig, axes = plt.subplots(nrows, cols, figsize=(5.8*cols, 4.8*nrows+1.0), squeeze=False)
        fig.patch.set_facecolor('white')
        fig.subplots_adjust(left=.08, right=.94, top=1-.85/(4.8*nrows+1), bottom=.15 if nrows == 1 else .09, wspace=.37, hspace=.48)
        fig.suptitle(f'{family} -- Payload–Accuracy Trade-off', fontsize=17, fontweight='bold', y=.98)
        for ax, category in zip(axes.flat, categories):
            points = [r for r in rows if r['category'] == category and r.get('plottable')]
            _draw_tradeoff_axis(fig, ax, category, None, points, target, xscale, show_legend=False)
            ax.set_title(CATEGORY_TITLES[category], color=QUESTION_COLORS[category], fontsize=14, fontweight='bold', pad=14)
        for ax in list(axes.flat)[n:]:
            ax.set_visible(False)
        fig.text(.5, .012, 'Low / Medium / High are relative within each question type. Accuracy and payload use the same valid paired samples.', ha='center', fontsize=9, color='#666666')
        dest = output_dir / family.lower()
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / 'payload_accuracy.png'
        fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f'Diagram: {path}')
        count += 1
    return count

# ============================================================
# Category Processing
# ============================================================

def draw_latency_axis(ax, stats):
    def display_model(name):
        return re.sub(r'qwen3-vl:(\d+)b-instruct', r'Qwen3-VL \1B', name, flags=re.I)
    multiple_routes = len({route for _, route in stats}) > 1
    labels = [display_model(name).replace(' + ', '\n+ ') + ('\n[' + route + ']' if multiple_routes else '')
              for name, route in stats]
    values = list(stats.values())
    xs = list(range(len(values)))
    # Horizontal stacked latency in milliseconds; labels show each stage's share.
    # Use a shared time axis so differences in total latency remain visible.
    from matplotlib.ticker import MaxNLocator
    left = [0.] * len(xs)
    small = [[] for _ in xs]
    short_names = {'Qwen classifier': 'Qwen', 'YOLO': 'YOLO', 'VLM': 'VLM',
                   'Cloud': 'Cloud', 'Crop / OCR': 'Crop/OCR',
                   'Routing / answer': 'Routing', 'Other / overhead': 'Other'}
    sums = [sum(v['parts'].values()) if v['parts'] else 0 for v in values]
    max_time = max(sums, default=0) or 1.0
    axis_max = max_time * 1.04
    for part, color in zip(PARTS, COLORS):
        durations = [v['parts'][part] if v['parts'] else 0 for v in values]
        shares = [100 * duration / total if total > 0 else 0
                  for duration, total in zip(durations, sums)]
        if any(durations):
            ax.barh(xs, durations, left=left, height=.58, color=color, label=part,
                    edgecolor='white', linewidth=.5)
        for i, (duration, share) in enumerate(zip(durations, shares)):
            if duration >= .07 * axis_max:
                ink = 'white' if part in ('Qwen classifier', 'VLM', 'Cloud') else '#20252b'
                ax.text(left[i] + duration/2, i, f'{share:.1f}%', ha='center',
                        va='center', color=ink, fontsize=9, weight='medium')
            elif share > 0:
                pct = '<0.1%' if share < .05 else f'{share:.1f}%'
                small[i].append(f'{short_names[part]} {pct}')
        left = [l + duration for l, duration in zip(left, durations)]
    for i, v in enumerate(values):
        if sums[i] <= 0:
            ax.text(axis_max/2, i, 'Breakdown N/A', ha='center', va='center', color='#555555')
        elif small[i]:
            ax.text(axis_max*1.02, i, '\n'.join(small[i]), va='center', ha='left', fontsize=8, clip_on=False)
    ax.set_yticks(xs, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, axis_max)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel('Mean end-to-end latency (ms)')
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=.18)


def draw_latency(plt, directory, category, stats):
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, max(3.8, 1.05 * len(stats) + 2.4)))
    fig.subplots_adjust(left=.23, right=.76, top=.86, bottom=.24)
    fig.suptitle(f"{CATEGORY_TITLES.get(category, category)} -- End-to-End Latency Breakdown", fontsize=14, fontweight="bold", y=.97)
    draw_latency_axis(ax, stats)
    if ax.get_legend_handles_labels()[0]:
        fig.legend(*ax.get_legend_handles_labels(), loc='lower center',
                   bbox_to_anchor=(.5, .035), ncol=4, fontsize=9, frameon=False)
    fig.savefig(directory / 'end_to_end_latency.png', dpi=200, bbox_inches='tight')
    plt.close(fig)



def draw_family_latency(plt, output_dir, panels):
    """YOLO uses a three-column grid at full panel size; VLM remains vertical."""
    from matplotlib.patches import Patch
    count = 0
    for family, categories in (("YOLO", ("existence", "counting", "listing", "attribute_yolo", "text_yolo")),
                               ("VLM", ("attribute_vlm", "text"))):
        rows = [(c, question, device, stats) for c in categories
                for question, device, stats in panels.get(c, []) if stats]
        if not rows:
            continue
        if family == "YOLO":
            # Match the Payload–Accuracy grid, without shrinking the original
            # 12-inch-wide standalone latency panels or their fonts.
            cols = min(3, len(rows))
            nrows = math.ceil(len(rows) / cols)
            cell_width = 12.0
            cell_height = max(max(3.8, 1.05 * len(stats) + 2.4)
                              for _, _, _, stats in rows)
            # Preserve the original axes dimensions, but remove redundant cell margins.
            axis_width = .53 * cell_width
            axis_height = .62 * cell_height
            left_margin, right_margin = 1.0, 1.65
            horizontal_gap, vertical_gap = 1.85, 1.05
            bottom_margin, top_margin = 1.15, 1.05
            total_width = left_margin + cols * axis_width + (cols - 1) * horizontal_gap + right_margin
            total_height = bottom_margin + nrows * axis_height + (nrows - 1) * vertical_gap + top_margin
            fig = plt.figure(figsize=(total_width, total_height))
            axes = []
            for i, (_, _, _, stats) in enumerate(rows):
                r, c = divmod(i, cols)
                panel_height = max(3.8, 1.05 * len(stats) + 2.4)
                height = .62 * panel_height
                bottom = bottom_margin + (nrows-r-1)*(axis_height+vertical_gap) + axis_height-height
                axes.append(fig.add_axes([(left_margin+c*(axis_width+horizontal_gap))/total_width,
                                          bottom/total_height,
                                          axis_width/total_width,
                                          height/total_height]))
        else:
            heights = [max(3.1, .85 * len(stats) + 1.3) for _, _, _, stats in rows]
            total_height = sum(heights) + 2.5
            fig, grid = plt.subplots(len(rows), 1, figsize=(12, total_height),
                                     squeeze=False, gridspec_kw={'height_ratios': heights})
            fig.subplots_adjust(left=.23, right=.76, top=1-1.0/total_height,
                                bottom=1.65/total_height, hspace=.60)
            axes = list(grid.flat)
        fig.suptitle(f"{family} -- End-to-End Latency Breakdown", fontsize=17,
                     fontweight='bold', y=1-.15/total_height)
        used = set()
        for ax, (category, question, device, stats) in zip(axes, rows):
            title = CATEGORY_TITLES[category]
            if sum(c == category for c, *_ in rows) > 1:
                title += f" | {question} ({device})"
            ax.set_title(title, fontsize=13, color=QUESTION_COLORS[category], pad=9)
            draw_latency_axis(ax, stats)
            used.update(ax.get_legend_handles_labels()[1])
        if used:
            fig.legend(handles=[Patch(facecolor=color, label=part) for part,color in zip(PARTS,COLORS) if part in used],
                       loc='lower center', bbox_to_anchor=(.5,.15/total_height), ncol=4,
                       fontsize=9, frameon=False)
        dest = output_dir / family.lower()
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / 'end_to_end_latency.png'
        fig.savefig(path, dpi=200, bbox_inches=None if family == 'YOLO' else 'tight', facecolor='white')
        plt.close(fig)
        print(f'Diagram: {path}')
        count += 1
    return count


def latency_summary(runs):
    full = [r for r in runs if r.get('status') == 'SUCCESS'
            and r.get('classification_reused') is False
            and number((r.get('summary') or {}).get('total_latency_ms'))]
    totals = [r['summary']['total_latency_ms'] for r in full]
    breakdowns = [latency_parts(r) for r in full]
    parts = ({k: mean(p[k] for p in breakdowns) for k in PARTS}
             if full and all(p is not None for p in breakdowns) else None)
    return {'runs': len(runs), 'route_counts': json.dumps(dict(sorted(Counter(r.get('route', 'UNKNOWN') for r in runs).items()))),
            'latency_n': len(totals), 'mean_ms': mean(totals) if totals else None,
            'p95_ms': p95(totals), 'parts': parts}


def write_latency_csv(directory, stats):
    with (directory / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        fields = ['model_path', 'route', 'runs', 'route_counts', 'latency_n', 'mean_ms', 'p95_ms'] + list(PARTS)
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for (model, route), row in stats.items():
            writer.writerow({'model_path': model, 'route': route,
                             **{k:v for k,v in row.items() if k != 'parts'}, **(row['parts'] or {})})


def plot_category(
    plt,
    profile_path,
    category,
    output_dir,
    target,
    xscale,
    include_incomplete=False,
    family_points=None,
    latency_panels=None,
):

    data = json.loads(
        profile_path.read_text(
            encoding="utf-8-sig"
        )
    )

    if data.get("category") not in (
        None,
        category,
    ):

        raise ValueError(
            "JSON category does not match "
            "the requested category"
        )

    status = data.get(
        "calibration_status",
        "LEGACY / UNVERIFIED",
    )

    if (
        status not in (
            "COMPLETE",
            "LEGACY / UNVERIFIED",
        )
        and not include_incomplete
    ):

        print(
            f"SKIP {category}: "
            f"calibration status = {status}"
        )

        return 0

    reference = resolve_reference(data)

    groups = group_records(data)

    if not groups:

        raise ValueError(
            "No uniquely identified "
            "single-task pipeline runs"
        )

    if reference is None:

        print(
            f"WARNING {category}: "
            "reference model is missing or ambiguous"
        )

    diagrams = 0

    for (
        device,
        question,
        task,
    ), records in sorted(groups.items()):

        model_groups = group_models(
            records
        )

        statistics = []

        for (
            model,
            route,
        ), runs in sorted(
            model_groups.items(),
            key=lambda item: (
                natural_key(item[0][0]),
                item[0][1],
            ),
        ):

            row = summarize_model(
                model=model,
                route=route,
                runs=runs,
                reference=reference,
                target=target,
            )

            statistics.append(row)

        directory = (
            output_dir / category
        )

        if len(groups) > 1:

            slug = re.sub(
                r"[^a-zA-Z0-9]+",
                "-",
                question,
            ).strip("-")[:40]

            slug = slug or "question"

            digest = hashlib.sha256(
                repr(
                    (device, question, task)
                ).encode()
            ).hexdigest()[:8]

            directory = (
                directory / f"{slug}-{digest}"
            )

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        latency_stats = {k: latency_summary(model_groups[k]) for k in sorted(model_groups, key=lambda k: (natural_key(k[0]), k[1]))}
        draw_latency(plt, directory, category, latency_stats)
        if latency_panels is not None:
            latency_panels[category].append((question, device, latency_stats))
        write_latency_csv(directory, latency_stats)
        diagrams += 1

        csv_path = write_csv(
            directory=directory,
            category=category,
            device=device,
            question=question,
            task=task,
            reference=reference,
            statistics=statistics,
        )

        print(
            f"\n========== {category} =========="
        )

        print(f"Device: {device}")
        print(f"Question: {question}")
        print(f"Reference: {reference}")
        print(f"Calibration status: {status}")

        for row in statistics:

            accuracy = row[
                "accuracy_percent"
            ]

            payload = row[
                "average_total_payload_mib"
            ]

            accuracy_text = (
                f"{accuracy:.2f}%"
                if accuracy is not None
                else "N/A"
            )

            payload_text = (
                f"{payload:,.3f} MiB"
                if payload is not None
                else "N/A"
            )

            print(
                f"{row['display_model']}: "
                f"Accuracy={accuracy_text}, "
                f"Payload={payload_text}, "
                f"Paired samples="
                f"{row['paired_samples']}/"
                f"{row['total_runs']}"
            )

            if not row["plottable"]:

                print(
                    "  Excluded from diagram: "
                    "missing compatible accuracy "
                    "or complete payload measurement."
                )

        print(
            f"CSV: {csv_path}"
        )

        if family_points is not None:
            for row in statistics:
                family_points[row["model_family"]].append({**row, "category": category,
                    "device": device, "question": question, "task": task})

    return diagrams


# ============================================================
# Command Line
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Plot all available categories",
    )

    parser.add_argument(
        "--category",
        nargs="+",
        action="extend",
        choices=(
            CATEGORIES
            + tuple(CATEGORY_ALIASES)
        ),
        default=[],
    )

    for category in CATEGORIES:

        flags = [
            "--" + category.replace("_", "-")
        ]

        if "_" in category:

            flags.append(
                "--" + category
            )

        parser.add_argument(
            *flags,
            dest="selected",
            action="append_const",
            const=category,
        )

    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=DEFAULT_PROFILE_DIR,
        help="Calibration root or categories directory",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--accuracy-target",
        type=float,
        default=None,
        help=(
            "Plot accuracy target as a percentage, "
            "for example 90 for 90%%"
        ),
    )

    parser.add_argument(
        "--xscale",
        choices=("linear", "log"),
        default="linear",
        help="Payload axis scale",
    )

    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        help="Include incomplete calibration profiles",
    )

    args = parser.parse_args()

    selection = (
        args.category
        + (args.selected or [])
    )

    if not selection and not args.all:

        parser.error(
            "Select --all or --category CATEGORY"
        )

    if args.accuracy_target is not None:

        if not (
            0 <= args.accuracy_target <= 100
        ):

            parser.error(
                "--accuracy-target must be "
                "between 0 and 100"
            )

    return args


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    selection = (
        args.category
        + (args.selected or [])
    )

    all_mode = (
        args.all or "all" in selection
    )

    if all_mode:

        categories = list(
            CATEGORIES
        )

    else:

        categories = list(
            dict.fromkeys(
                category
                for name in selection
                for category in CATEGORY_ALIASES.get(
                    name,
                    (name,),
                )
            )
        )

    root = args.profile_dir

    if (root / "categories").is_dir():

        root = root / "categories"

    if args.accuracy_target is not None:

        target = (
            args.accuracy_target / 100
        )

    else:

        from toolbar.config import ROUTING_MINIMUM_AGREEMENT
        target = ROUTING_MINIMUM_AGREEMENT

    if target is not None:

        if not number(target) or target > 1:

            print(
                "ERROR: Invalid configured "
                "minimum agreement",
                file=sys.stderr,
            )

            return 1

    try:

        plt = setup_plot()

    except ImportError:

        print(
            "Install matplotlib using:\n"
            "python -m pip install matplotlib",
            file=sys.stderr,
        )

        return 1

    diagram_count = 0
    errors = 0
    family_points = defaultdict(list)
    latency_panels = defaultdict(list)

    for category in categories:

        profile_path = (
            root
            / category
            / "model_profiles.json"
        )

        if not profile_path.is_file():

            print(
                f"SKIP {category}: "
                f"missing {profile_path}"
            )

            if not all_mode:

                errors += 1

            continue

        try:

            count = plot_category(
                plt=plt,
                profile_path=profile_path,
                category=category,
                output_dir=args.output_dir,
                target=target,
                xscale=args.xscale,
                include_incomplete=(
                    args.include_incomplete
                ),
                family_points=family_points,
                latency_panels=latency_panels,
            )

            diagram_count += count

            if count == 0 and not all_mode:

                errors += 1

        except Exception as error:

            print(
                f"ERROR {category}: {error}",
                file=sys.stderr,
            )

            errors += 1

    try:
        diagram_count += draw_family_latency(plt, args.output_dir, latency_panels)
    except Exception as error:
        print(f"ERROR family latency diagram: {error}", file=sys.stderr)
        errors += 1

    # Export aggregate CSVs for each family, and draw question-type subplots separately for YOLO and VLM.
    for family in ("YOLO", "VLM", "Cloud", "Other"):
        rows = family_points.get(family, [])
        if not rows:
            continue
        dest = args.output_dir / family.lower()
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "payload_accuracy.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    try:
        diagram_count += int(draw_family_subplots(
            plt,
            args.output_dir,
            [("YOLO", family_points.get("YOLO", [])), ("VLM", family_points.get("VLM", []))],
            target,
            args.xscale,
        ))
    except Exception as error:
        print(f"ERROR family subplot diagram: {error}", file=sys.stderr)
        errors += 1

    for family in ("Cloud", "Other"):
        rows = family_points.get(family, [])
        if not rows:
            continue
        dest = args.output_dir / family.lower()
        try:
            diagram_count += int(draw_diagram(plt, dest, family, None, rows, target, args.xscale))
        except Exception as error:
            print(f"ERROR {family} diagram: {error}", file=sys.stderr)
            errors += 1

    print(
        "\n========== Finished =========="
    )

    print(
        f"Diagrams generated: {diagram_count}"
    )

    print(
        f"Errors: {errors}"
    )

    return int(
        errors > 0
        or diagram_count == 0
    )


if __name__ == "__main__":

    sys.exit(main())