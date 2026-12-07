#!/usr/bin/env python3
"""Unified cloud latency, payload–accuracy and OCR F1 plots from published calibration profiles."""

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

def plot_category(
    plt,
    profile_path,
    category,
    output_dir,
    target,
    xscale,
    include_incomplete=False,
    family_points=None,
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

        diagrams += int(draw_diagram(plt, directory, category, task, statistics, target, xscale))

        if family_points is not None:
            for row in statistics:
                family_points[row["model_family"]].append({**row, "category": category,
                    "device": device, "question": question, "task": task})

    return diagrams


# ============================================================
# Command Line
# ============================================================


# Direct cloud comparison, retained from plot_cloud_comparison(2).py
TITLES = {'existence':'Existence','counting':'Counting','listing':'Listing',
          'attribute_vlm':'Attribute (VLM)','attribute_yolo':'Attribute (YOLO)',
          'text':'OCR (VLM)','text_yolo':'OCR (YOLO)','cloud':'Cloud'}
PARTS = ('Qwen classifier','YOLO','VLM','Cloud','Crop / OCR','Routing / answer','Other / overhead')
COLORS = ('#4777b2','#e39a38','#319e89','#9970ab','#a9a45d','#8494a2','#d4d8dd')
STAGES = {'qwen_classification':PARTS[0], 'yolo_detection':PARTS[1],
          'smolvlm_inference':PARTS[2], 'deepseek_cloud_inference':PARTS[3],
          **dict.fromkeys(('image_crop','ocr_text_detection','ocr_region_assessment','ocr_dual_validation'), PARTS[4]),
          **dict.fromkeys(('router_decision','device_router_decision','local_detection_answer'), PARTS[5])}


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def key(r):
    return (r.get('image'),r.get('question'))

def model(r):
    names=[]; cloud=False
    for s in r.get('stages',[]):
        if s.get('stage')=='deepseek_cloud_inference': cloud=True
        if s.get('stage') not in ('yolo_detection','smolvlm_inference'): continue
        n=s.get('model') or s.get('model_path') or 'Unknown'
        n={'yolo11n_ncnn_model':'YOLO11n','yolo11s_ncnn_model':'YOLO11s','yolov8n_ncnn_model':'YOLOv8n'}.get(str(n).rsplit('/',1)[-1],n)
        n=re.sub(r'qwen3-vl:(\d+)b-instruct',r'Qwen3-VL \1B',str(n))
        if n not in names: names.append(n)
    return ' + '.join(names) if names else ('Routed Cloud' if cloud else None)

def latency(r):
    t=(r.get('summary') or {}).get('total_latency_ms')
    if r.get('status')!='SUCCESS' or r.get('classification_reused') is not False or not number(t): return None
    return t

def parts(r):
    t=latency(r); stages=r.get('stages',[])
    if t is None or not stages or any(not number(s.get('latency_ms')) for s in stages): return None
    p=dict.fromkeys(PARTS,0.)
    for s in stages: p[STAGES.get(s.get('stage'),PARTS[-1])]+=s['latency_ms']
    residual=t-sum(p.values())
    if residual < -.05: return None
    q=(r.get('summary') or {}).get('qwen_model_loading_ms')
    if number(q) and 0<q<=residual+.001: p[PARTS[0]]+=q; residual-=q
    p[PARTS[-1]]+=max(0,residual)
    return p

def baseline_records(path):
    data=read(path)
    if not isinstance(data,list): raise ValueError(f'Expected list in {path}')
    out=defaultdict(list)
    for r in data:
        if r.get('status')=='SUCCESS' and all(key(r)) and number(r.get('end_to_end_latency_ms')):
            out[key(r)].append(r['end_to_end_latency_ms'])
    return {k:v[0] for k,v in out.items() if len(v)==1}

def collect_baselines(category_dir, runs, external):
    # Only associate saved paired baselines with the published run IDs.
    ids={r['run_id']:key(r) for r in runs if r.get('run_id')}
    observations=defaultdict(list); sources=[]
    if external is not None:
        p=external/category_dir.name/'baseline_results.json'
        if p.is_file():
            for k,v in baseline_records(p).items(): observations[k].append(v)
            return observations,[str(p)]
    for p in sorted(category_dir.rglob('baseline_results.json')):
        if 'calibrate' not in p.parts: continue
        sibling=p.with_name('results.json')
        if not sibling.is_file(): continue
        rows=read(sibling)
        if not isinstance(rows,list): continue
        matched=set()
        for r in rows:
            for rec in [r,*r.get('yolo_comparisons',[])]:
                if rec.get('run_id') in ids:
                    matched.add(ids[rec['run_id']])
        if not matched: continue
        b=baseline_records(p)
        for k in matched & b.keys(): observations[k].append(b[k])
        sources.append(str(p))
    return observations,sources

def plot_cloud(category, path, out, external, include_incomplete):
    import matplotlib.pyplot as plt
    d=read(path)
    if d.get('category') not in (None,category): raise ValueError('Category mismatch')
    if d.get('calibration_status') not in (None,'COMPLETE') and not include_incomplete:
        print(f'SKIP {category}: incomplete profile'); return False
    runs=d.get('pipeline_runs',[]); counts=Counter(r.get('run_id') for r in runs)
    runs=[r for r in runs if r.get('run_id') and counts[r['run_id']]==1 and all(key(r)) and r.get('task_types')==[r.get('task_type')]]
    if len({(r.get('device_id'),r.get('question'),r.get('task_type')) for r in runs})!=1:
        raise ValueError('Expected exactly one device/question/task per published category')
    groups=defaultdict(lambda:defaultdict(list))
    for r in runs:
        name=model(r)
        if name: groups[name][key(r)].append(r)
    if not groups: raise ValueError('No model runs')
    # Compare identical successful requests across all models; do not silently include failed samples.
    valid={m:{k:rs[0] for k,rs in items.items() if len(rs)==1 and latency(rs[0]) is not None} for m,items in groups.items()}
    baseline,sources=collect_baselines(path.parent,runs,external)
    common=set.intersection(*(set(v) for v in valid.values()))
    common &= set(baseline)
    if not common:
        print(f'SKIP {category}: no matched Direct Cloud baseline; supply --cloud-dir or restore paired benchmark results.'); return False
    keys=sorted(common); names=['Direct Cloud']+sorted(valid,key=lambda s:tuple(int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)',s)))
    cloud_mean=mean(mean(baseline[k]) for k in keys)
    stats=[(cloud_mean, None)]
    for m in names[1:]:
        rs=[valid[m][k] for k in keys]; ps=[parts(r) for r in rs]
        stats.append((mean(latency(r) for r in rs),{p:mean(x[p] for x in ps) for p in PARTS} if all(x is not None for x in ps) else None))
    dest=out/category; dest.mkdir(parents=True,exist_ok=True)
    with (dest/'cloud_comparison.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['model','paired_images','mean_latency_ms','speedup_vs_direct_cloud',*PARTS]);
        for m,(t,p) in zip(names,stats): w.writerow([m,len(keys),t,cloud_mean/t if t else '',*[p[k] if p else '' for k in PARTS]])
    (dest/'comparison_metadata.json').write_text(json.dumps({'question':keys[0][1],'paired_images':[k[0] for k in keys],'baseline_sources':sources,'baseline_observations':sum(len(baseline[k]) for k in keys),'model_success_counts':{m:len(v) for m,v in valid.items()},'baseline_definition':'Full-image cloud end_to_end_latency_ms; no local classification','external_baseline': bool(external and (external/category/'baseline_results.json').is_file())},indent=2))
    from matplotlib.patches import Patch
    fig,ax=plt.subplots(figsize=(12,max(4.5,1.0*len(names)+2)))
    fig.subplots_adjust(left=.22,right=.76,top=.86,bottom=.23)
    fig.suptitle(TITLES[category]+' -- Direct Cloud vs. Candidate Models',fontsize=15,fontweight='bold')
    xmax=max(t for t,_ in stats) or 1
    used=set()
    for i,(t,p) in enumerate(stats):
        if p is None:
            label='Direct Cloud (total)' if i==0 else 'Total (breakdown unavailable)'
            color='#626d80' if i==0 else '#a7a7a7'
            ax.barh(i,t,height=.55,color=color); used.add((label,color)); continue
        left=0; small=[]
        for part,color in zip(PARTS,COLORS):
            v=p[part]
            if v<=0: continue
            ax.barh(i,v,left=left,height=.55,color=color,edgecolor='white',linewidth=.5); used.add((part,color))
            pct=100*v/t if t else 0
            if v>=.07*xmax: ax.text(left+v/2,i,f'{pct:.1f}%',ha='center',va='center',fontsize=9,color='white' if part in (PARTS[0],PARTS[2],PARTS[3]) else '#202020')
            else: small.append(f'{part}: '+('<0.1%' if pct<.05 else f'{pct:.1f}%'))
            left+=v
        if small: ax.text(xmax*1.07,i,'\n'.join(small),ha='left',va='center',fontsize=8,clip_on=False)
    ax.set_yticks(range(len(names)),names); ax.invert_yaxis(); ax.set_xlim(0,xmax*1.04)
    ax.set_xlabel('Mean end-to-end latency (ms)'); ax.grid(axis='x',alpha=.18); ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    order=[*zip(PARTS,COLORS),('Direct Cloud (total)','#626d80'),('Total (breakdown unavailable)','#a7a7a7')]
    fig.legend(handles=[Patch(color=c,label=p) for p,c in order if (p,c) in used],loc='lower center',bbox_to_anchor=(.5,.02),ncol=4,frameon=False,fontsize=9)
    ax.set_title(f'{len(keys)} matched successful images',fontsize=10,pad=10)
    fig.savefig(dest/'cloud_comparison.png',dpi=200,bbox_inches='tight'); plt.close(fig)
    print(f'OK {category}: {len(keys)} paired images, {len(sources)} baseline files -> {dest}')
    return True


# OCR F1: scoring from plot_result_diagram_f1.py; standalone display added here.
def plot_f1(plt, root, categories, out, include_incomplete):
    count = 0
    for category in categories:
        if category not in ('text', 'text_yolo'):
            continue
        path = root / category / 'model_profiles.json'
        if not path.is_file():
            continue
        data = read(path)
        if data.get('category') not in (None, category):
            raise ValueError('Category mismatch: ' + category)
        if data.get('calibration_status') not in (None, 'COMPLETE', 'LEGACY / UNVERIFIED') and not include_incomplete:
            continue
        reference = resolve_reference(data)
        groups = group_records(data)
        has_validated_metric = category == 'text'
        for (device, question, task), runs in sorted(groups.items()):
            if task != 'TEXT':
                continue
            rows = []
            model_groups = sorted(group_models(runs).items(),
                                  key=lambda item: natural_key(item[0][0]))
            for (model_id, _), records in model_groups:
                primary_scores = []
                validated_scores = []
                for run in records:
                    primary = valid_accuracy(run, reference)
                    if primary is None:
                        continue
                    primary_scores.append(primary)
                    evaluation = run['evaluation']
                    if has_validated_metric and evaluation.get('included_in_validated_accuracy') is True:
                        validated = evaluation.get('validated_accuracy_score')
                        if number(validated) and validated <= 1:
                            validated_scores.append(validated)
                if not primary_scores:
                    continue
                rows.append(dict(
                    model=display_model_name(model_id), device=device,
                    question=question, reference=reference,
                    mean_word_f1=mean(primary_scores), valid_samples=len(primary_scores),
                    total_runs=len(records),
                    mean_validated_word_f1=mean(validated_scores) if validated_scores else None,
                    validated_samples=len(validated_scores) if has_validated_metric else None,
                ))
            if not rows:
                continue
            dest = out / category
            if len(groups) > 1:
                dest /= hashlib.sha256(repr((device, question, task)).encode()).hexdigest()[:8]
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / 'f1.csv').open('w', newline='', encoding='utf-8') as h:
                writer = csv.DictWriter(h, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            fig, ax = plt.subplots(figsize=(10, max(3.8, .85 * len(rows) + 2)))
            series = [('Primary F1 · valid scored samples', 'mean_word_f1', 'valid_samples',
                       -.18 if has_validated_metric else 0, '#4777b2')]
            if has_validated_metric:
                series.append(('Validated F1 · Dual Validation subset',
                               'mean_validated_word_f1', 'validated_samples', .18, '#319e89'))
            try:
                for label, value_key, count_key, offset, color in series:
                    for i, row in enumerate(rows):
                        value = row[value_key]
                        n = row[count_key]
                        y = i + offset
                        if value is not None:
                            ax.barh(y, 100 * value, height=.30, color=color)
                        text = f'{100 * value:.1f}% · n={n}' if value is not None else f'N/A · n={n}'
                        ax.text(100 * (value or 0) + 1.2, y, text, va='center', fontsize=9)
                from matplotlib.patches import Patch
                ax.legend(handles=[Patch(color=color, label=label)
                                   for label, _, _, _, color in series],
                          loc='lower left', bbox_to_anchor=(0, 1.01), frameon=False)
                ax.set_yticks(range(len(rows)), [row['model'] for row in rows])
                ax.set_ylim(len(rows) - .5, -.5)
                ax.set_xlim(0, 123)
                ax.set_xticks(range(0, 101, 20))
                ax.set_xlabel('Mean word-level F1 (%)')
                ax.grid(axis='x', alpha=.2)
                ax.set_axisbelow(True)
                fig.suptitle(CATEGORY_TITLES[category] + ' — Word-level F1', fontweight='bold')
                fig.tight_layout()
                fig.savefig(dest / 'f1.png', dpi=300, bbox_inches='tight')
            finally:
                plt.close(fig)
            count += 1
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--all', action='store_true')
    p.add_argument('--category', nargs='+', choices=CATEGORIES+tuple(CATEGORY_ALIASES), default=[])
    for c in CATEGORIES:
        p.add_argument(*dict.fromkeys(['--'+c, '--'+c.replace('_','-')]), dest='selected', action='append_const', const=c)
    p.add_argument('--profile-dir', type=Path, default=DEFAULT_PROFILE_DIR)
    p.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--cloud-dir', type=Path)
    p.add_argument('--accuracy-target', type=float)
    p.add_argument('--xscale', choices=['linear','log'], default='linear')
    p.add_argument('--include-incomplete', action='store_true')
    p.add_argument('--latency', action='store_true', help='Only direct cloud comparison (combine flags to select multiple)')
    p.add_argument('--payload', '--accuracy-memory', action='store_true', help='Only original payload–accuracy plots')
    p.add_argument('--f1', action='store_true', help='Only OCR F1 plots')
    args = p.parse_args()
    selection = args.category + (args.selected or [])
    cats = list(CATEGORIES) if args.all or 'all' in selection else list(dict.fromkeys(c for n in selection for c in CATEGORY_ALIASES.get(n,(n,))))
    if not cats: p.error('Select --all or a category')
    if args.accuracy_target is not None and not 0 <= args.accuracy_target <= 100: p.error('Accuracy target must be 0–100')
    target = None if args.accuracy_target is None else args.accuracy_target/100
    if args.accuracy_target is None:
        try:
            from toolbar.config import ROUTING_MINIMUM_AGREEMENT
            target = ROUTING_MINIMUM_AGREEMENT
        except ModuleNotFoundError:
            pass
    if target is not None and (not number(target) or target > 1): p.error('Invalid configured accuracy target')
    root = args.profile_dir / 'categories' if (args.profile_dir/'categories').is_dir() else args.profile_dir
    plt = setup_plot()
    do_all = not (args.latency or args.payload or args.f1)
    done = errors = 0
    family_points = defaultdict(list)
    for c in cats:
        path = root/c/'model_profiles.json'
        if not path.is_file():
            print(f'SKIP {c}: missing profile'); continue
        if do_all or args.latency:
            try: done += int(plot_cloud(c,path,args.output_dir/'cloud_comparison',args.cloud_dir,args.include_incomplete))
            except Exception as e: print(f'ERROR latency {c}: {e}',file=sys.stderr); errors+=1
        if do_all or args.payload:
            try: done += plot_category(plt,path,c,args.output_dir/'payload_accuracy',target,args.xscale,args.include_incomplete,family_points)
            except Exception as e: print(f'ERROR payload {c}: {e}',file=sys.stderr); errors+=1
    if do_all or args.payload:
        out = args.output_dir/'payload_accuracy'
        for family, rows in family_points.items():
            if not rows: continue
            dest=out/family.lower(); dest.mkdir(parents=True,exist_ok=True)
            with (dest/'payload_accuracy.csv').open('w',newline='',encoding='utf-8') as h:
                w=csv.DictWriter(h,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            if family not in ('YOLO','VLM'):
                done += int(draw_diagram(plt,dest,family,None,rows,target,args.xscale))
        done += draw_family_subplots(plt,out,[(n,family_points[n]) for n in ('YOLO','VLM')],target,args.xscale)
    if do_all or args.f1:
        try: done += plot_f1(plt,root,cats,args.output_dir/'f1',args.include_incomplete)
        except Exception as e: print(f'ERROR F1: {e}',file=sys.stderr); errors+=1
    print(f'Finished: {done} charts, {errors} errors')
    return int(errors>0 or done==0)

if __name__ == '__main__':
    sys.exit(main())
