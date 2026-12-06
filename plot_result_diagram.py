#!/usr/bin/env python3
"""Plot published category profiles, without inference or modifying source JSON.

Run from the repository root: python plot_result_diagram.py --all
Dependencies: Python 3.9+, matplotlib.  Output: result_diagram/<category>/.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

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


def valid_score(run, reference):
    e = run.get('evaluation') or {}
    score = e.get('accuracy_score')
    method = METHODS.get(run.get('task_type'))
    if (method is not None and run.get('status') == 'SUCCESS'
            and e.get('accuracy_schema_version') == 2
            and e.get('accuracy_scoring_method') == method
            and e.get('evaluation_valid') is True
            and e.get('quality_profile_eligible') is True
            and e.get('reference_status') == 'SUCCESS'
            and e.get('accuracy_recalculation_required') is not True
            and e.get('automatic_agreement') is not True
            and e.get('reference_models') == [reference]
            and number(score) and score <= 1):
        return score
    return None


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


def summarize(runs, reference):
    full = [r for r in runs if r.get('status') == 'SUCCESS' and r.get('classification_reused') is False
            and number((r.get('summary') or {}).get('total_latency_ms'))]
    totals = [r['summary']['total_latency_ms'] for r in full]
    breakdowns = [latency_parts(r) for r in full]
    # Use the same requests for the stacked mean as for total mean/P95.
    parts = ({k: mean(p[k] for p in breakdowns) for k in PARTS}
             if full and all(p is not None for p in breakdowns) else None)
    scores = [s for r in runs if (s := valid_score(r, reference)) is not None]
    # Plotting convention only: successful cloud-assisted requests use 100%.
    def cloud_success(r):
        return r.get('status') == 'SUCCESS' and any(
            st.get('stage') == 'deepseek_cloud_inference' for st in r.get('stages', []))
    display_scores = [score for r in runs
                      if (score := (1.0 if cloud_success(r) else valid_score(r, reference))) is not None]
    payload_fields = ('static_payload_bytes', 'runtime_payload_bytes', 'network_payload_bytes')
    payload_peaks = {}
    for field in payload_fields:
        observed = [r['payload_metrics'][field] for r in full
                    if isinstance(r.get('payload_metrics'), dict)
                    and number(r['payload_metrics'].get(field))]
        payload_peaks['peak_' + field] = max(observed) if observed else None
        payload_peaks[field + '_samples'] = len(observed)
    return {**payload_peaks, 'runs': len(runs), 'images': len({r.get('image') for r in runs if r.get('image')}),
            'route_counts': json.dumps(dict(sorted(Counter(r.get('route', 'UNKNOWN') for r in runs).items()))),
            'latency_n': len(totals), 'mean_ms': mean(totals) if totals else None,
            'p95_ms': p95(totals), 'parts': parts, 'accuracy_n': len(scores),
            'accuracy': mean(scores) if scores else None, 'coverage': len(scores)/len(runs),
            'display_accuracy': mean(display_scores) if display_scores else None,
            'display_accuracy_n': len(display_scores), 'cloud_assumed_n': sum(cloud_success(r) for r in runs)}


def memory_observation(records):
    if not records or any(r is None for r in records):
        return None
    before = records[0].get('system_available_before_bytes')
    minima = [r.get('system_available_min_bytes') for r in records]
    if not all(number(v) for v in [before, *minima]):
        return None
    if not any((r.get('system_memory_intermediate_sample_count') or 0) > 0 for r in records):
        return None
    # Peak additional system RAM across the window, not sum of stage peaks.
    return max(0, before - min(minima)) / (1024**2)


def memory_profiles(stages, device, question):
    groups = defaultdict(list)
    for s in stages:
        if s.get('device_id') != device or s.get('question') != question:
            continue
        if s.get('system_memory_scope') != 'system_available_ram':
            continue
        if all(s.get(k) for k in ('model', 'inference_backend', 'benchmark_id')):
            groups[(model_name(s['model']), s['inference_backend'], s['benchmark_id'])].append(s)
    out = defaultdict(lambda: defaultdict(list))
    for (model, backend, _), records in groups.items():
        def one(stage, phase=None):
            matches = [s for s in records if s.get('stage') == stage and s.get('phase') == phase]
            return matches[0] if len(matches) == 1 else None
        def add(state, *window):
            v = memory_observation(window)
            if v is not None:
                out[model][state].append(v)
        if backend == 'ncnn':
            add('cold', one('yolo_constructor'), one('yolo_detection_resources', 'first_prediction'))
            add('warm', one('yolo_detection_resources', 'subsequent_prediction'))
        elif backend == 'ollama':
            r = one('smolvlm_resources')
            state = {'not_loaded': 'cold', 'loaded': 'warm'}.get((r or {}).get('model_residency_before'))
            if state:
                add(state, r)
        elif backend == 'llama.cpp':
            add('cold', one('qwen_model_loading'), one('qwen_classification_resources'))
            add('warm', one('qwen_classification_resources'))
    return out


def setup_plot():
    import matplotlib
    matplotlib.use('Agg')  # Works on a headless Jetson over SSH.
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'figure.dpi': 130})
    return plt


def save_chart(plt, fig, directory, name):
    fig.tight_layout()
    fig.savefig(directory / (name + '.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)


def chart_set(plt, directory, category, question, device, stats, memory, reference, status, method, local_models):
    directory.mkdir(parents=True, exist_ok=True)
    category_title = CATEGORY_TITLES.get(category, category.replace('_', ' ').title())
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
    fig, ax = plt.subplots(figsize=(12, max(3.8, 1.05 * len(xs) + 2.4)))
    fig.subplots_adjust(left=.23, right=.76, top=.86, bottom=.24)
    fig.suptitle(category_title, fontsize=14, fontweight='bold', y=.97)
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
    if ax.get_legend_handles_labels()[0]:
        fig.legend(*ax.get_legend_handles_labels(), loc='lower center',
                   bbox_to_anchor=(.5, .035), ncol=4, fontsize=9, frameon=False)
    fig.savefig(directory / 'end_to_end_latency.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    local_names = []
    for name, _ in stats:
        for m in name.split(' + '):
            if m not in local_names and (m in local_models or m in memory):
                local_names.append(m)
    for m in memory:
        if m not in local_names:
            local_names.append(m)

    # Independent observed payload maxima, not simultaneous RAM allocations.
    fields = ('peak_static_payload_bytes', 'peak_runtime_payload_bytes', 'peak_network_payload_bytes')
    names = ('Peak Static', 'Peak Runtime', 'Peak Network')
    colors = ('#4777b2', '#e39a38', '#9970ab')
    fig, mem_ax = plt.subplots(figsize=(12, max(4.0, len(xs)*1.4+2.2)))
    fig.subplots_adjust(left=.23, right=.76, top=.80, bottom=.20)
    acc_ax = mem_ax.twiny()
    width = .32
    positions = [i-width/2 for i in xs]
    left = [0.0]*len(xs)
    totals = [sum(v[f]/1024**2 for f in fields if v[f] is not None) for v in values]
    axis_max = max(totals+[1])*1.04
    small = [[] for _ in xs]
    for field, name, color in zip(fields, names, colors):
        widths = [v[field]/1024**2 if v[field] is not None else 0.0 for v in values]
        mem_ax.barh(positions, widths, left=left, height=width, color=color, label=name)
        for i,w in enumerate(widths):
            if totals[i] <= 0 or any(values[i][f] is None for f in fields):
                continue
            pct = 100*w/totals[i]
            label = '<0.1%' if 0 < pct < .05 else f'{pct:.1f}%'
            if w >= .065*axis_max:
                acc_ax.text(left[i]+w/2, positions[i], label, transform=mem_ax.transData,
                            zorder=20, ha='center', va='center',
                            color='white' if name != 'Peak Runtime' else '#20252b', fontsize=9)
            else:
                small[i].append(f'{name.removeprefix("Peak ")} {label}')
        left = [l+w for l,w in zip(left,widths)]
    accuracy_color = '#319e55'
    acc_ax.barh([i+width/2 for i,v in enumerate(values) if v['display_accuracy'] is not None],
                [100*v['display_accuracy'] for v in values if v['display_accuracy'] is not None],
                height=width,color=accuracy_color,label='Accuracy',zorder=2)
    for i,v in enumerate(values):
        note = ('Partial / N/A' if any(v[f] is not None for f in fields) else 'N/A') if any(v[f] is None for f in fields) else '\n'.join(small[i])
        if note:
            acc_ax.text(1.025, positions[i], note, transform=acc_ax.get_yaxis_transform(),
                        ha='left', va='center', fontsize=8, zorder=25, clip_on=False)
        if v['display_accuracy'] is None:
            acc_ax.text(1,i+width/2,'N/A',ha='left',va='center',fontsize=8,zorder=25)
    mem_ax.set_yticks(xs, labels)
    mem_ax.set_ylim(len(xs)-.48,-.52)
    mem_ax.set_xlabel('Payload peaks (MiB)')
    mem_ax.set_xlim(0,axis_max)
    mem_ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    acc_ax.set_xlabel('Accuracy (%)',color=accuracy_color)
    acc_ax.tick_params(axis='x',labelcolor=accuracy_color)
    acc_ax.set_xlim(0,100)
    acc_ax.set_xticks(range(0,101,20))
    # Payload scale on top, accuracy scale on bottom; retain both axis lines.
    mem_ax.xaxis.tick_top()
    mem_ax.xaxis.set_label_position('top')
    mem_ax.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False)
    acc_ax.xaxis.tick_bottom()
    acc_ax.xaxis.set_label_position('bottom')
    acc_ax.tick_params(axis='x', top=False, labeltop=False, bottom=True, labelbottom=True)
    mem_ax.spines['top'].set_visible(True)
    mem_ax.spines['bottom'].set_visible(False)
    acc_ax.spines['top'].set_visible(False)
    acc_ax.spines['bottom'].set_visible(True)
    acc_ax.spines['bottom'].set_color(accuracy_color)
    mem_ax.set_axisbelow(True)
    mem_ax.grid(axis='x',alpha=.18)
    handles, legend_labels = mem_ax.get_legend_handles_labels()
    h,l = acc_ax.get_legend_handles_labels()
    fig.legend(handles+h,legend_labels+l,loc='lower center',bbox_to_anchor=(.5,.025),ncol=4,frameon=False)
    fig.suptitle(category_title,fontsize=14,fontweight='bold',y=.98)
    fig.savefig(directory/'memory_accuracy.png',dpi=200,bbox_inches='tight')
    plt.close(fig)
    # Export derived peaks without modifying original calibration history.
    (directory/'payload_peaks.json').write_text(json.dumps({
        'category': category, 'unit': 'bytes',
        'definition': 'Independent maxima of observed per-run payloads; not peak RAM',
        'models': [{'model': model, 'route': route, **{k:v[k] for k in v if k.startswith('peak_') or k.endswith('_payload_bytes_samples')}} for (model,route),v in stats.items()]
    },indent=2),encoding='utf-8')

    with (directory/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['model_path','route','route_counts','images','runs','latency_n','mean_ms','p95_ms','accuracy_n','accuracy','coverage','display_accuracy','display_accuracy_n','cloud_assumed_n']+list(PARTS)+list(fields)+[f.replace('peak_','')+'_samples' for f in fields]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for (model,route),v in stats.items():
            writer.writerow({'model_path':model,'route':route,**{k:x for k,x in v.items() if k!='parts'},**(v['parts'] or {})})
    with (directory/'memory.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['model','state','samples','mean_mib','max_mib'])
        for m in local_names:
            for state in ('cold','warm'):
                v=memory.get(m,{}).get(state,[])
                writer.writerow([m,state,len(v),mean(v) if v else '',max(v) if v else ''])


def plot_category(plt, path, category, output, include_incomplete=False):
    d=json.loads(path.read_text(encoding='utf-8-sig'))
    if d.get('category') not in (None,category): raise ValueError('JSON category does not match directory')
    status=d.get('calibration_status','LEGACY / UNVERIFIED')
    if status not in ('COMPLETE','LEGACY / UNVERIFIED') and not include_incomplete:
        print(f'SKIP {category}: {status} (use --include-incomplete to inspect)');return False
    runs=d.get('pipeline_runs',[])
    ids=Counter(r.get('run_id') for r in runs)
    grouped=defaultdict(list)
    for r in runs:
        if not r.get('run_id') or ids[r['run_id']]!=1:
            continue
        if r.get('task_types') != [r.get('task_type')] or not r.get('device_id') or not r.get('question'):
            continue
        grouped[(r['device_id'],r['question'],r['task_type'])].append(r)
    if not grouped: raise ValueError('No uniquely identified single-task pipeline runs')
    # Use only root arrays: nested question_calibrations duplicate published data.
    reference=(d.get('compatibility') or {}).get('reference_model')
    if not reference:
        refs={ref for r in runs for ref in (r.get('evaluation') or {}).get('reference_models',[])}
        reference=next(iter(refs)) if len(refs)==1 else 'unknown reference'
    for (device,question,task), records in sorted(grouped.items()):
        paths=defaultdict(list)
        for r in records: paths[candidate(r)].append(r)
        stats={k:summarize(paths[k],reference) for k in sorted(paths,key=lambda k:(natural_key(k[0]),k[1]))}
        memory=memory_profiles(d.get('stage_profiles',[]),device,question)
        dest=output/category
        if len(grouped)>1:
            slug=re.sub(r'[^a-zA-Z0-9]+','-',question).strip('-')[:40] or 'question'
            digest=hashlib.sha256(repr((device,question,task)).encode()).hexdigest()[:8]
            dest=dest/f'{slug}-{digest}'
        local_models={model_name(s.get('model') or s.get('model_path')) for r in records for s in r.get('stages',[]) if s.get('stage') in ('yolo_detection','smolvlm_inference')}
        chart_set(plt,dest,category,question,device,stats,memory,reference,status,METHODS.get(task,'unavailable'),local_models)
        print(f'OK {category}: {len({r.get("image") for r in records})} images, {len(records)} runs -> {dest}')
    skipped=len(runs)-sum(len(v) for v in grouped.values())
    if skipped: print(f'WARNING {category}: skipped {skipped} ambiguous or duplicate runs',file=sys.stderr)
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all',action='store_true',help='Plot all available categories')
    parser.add_argument('--category',nargs='+',action='extend',choices=CATEGORIES+('ocr','yolo','vlm','all'),default=[])
    for category in CATEGORIES:
        flags=['--'+category.replace('_','-')]
        if '_' in category: flags.append('--'+category)
        parser.add_argument(*flags,dest='selected',action='append_const',const=category,help=f'Plot {category}')
    parser.add_argument('--profile-dir',type=Path,default=ROOT/'outputs'/'jetson_calibration',help='Calibration root, or categories directory')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'result_diagram')
    parser.add_argument('--include-incomplete',action='store_true')
    args=parser.parse_args()
    selection=args.category+(args.selected or [])
    if not selection and not args.all: parser.error('Select --all or --category CATEGORY')
    aliases={'ocr':('text',),'yolo':('existence','counting','listing'),'vlm':('attribute_vlm','text'),'all':CATEGORIES}
    all_mode=args.all or 'all' in selection
    wanted=list(CATEGORIES) if all_mode else list(dict.fromkeys(c for name in selection for c in aliases.get(name,(name,))))
    root=args.profile_dir/'categories' if (args.profile_dir/'categories').is_dir() else args.profile_dir
    try: plt=setup_plot()
    except ImportError:
        print('Install matplotlib: python -m pip install matplotlib',file=sys.stderr);return 1
    count=0; errors=0
    for category in wanted:
        path=root/category/'model_profiles.json'
        if not path.is_file():
            print(f'SKIP {category}: missing {path}')
            if not all_mode: errors+=1
            continue
        try:
            ok=plot_category(plt,path,category,args.output_dir,args.include_incomplete)
            count+=int(ok)
            if not ok and not all_mode: errors+=1
        except Exception as e:
            print(f'ERROR {category}: {e}',file=sys.stderr);errors+=1
    print(f'Finished: {count} categories plotted, {errors} errors.')
    return int(errors>0 or count==0)


if __name__=='__main__':
    sys.exit(main())
