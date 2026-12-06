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
    # Actual model identities, not the configured default or legacy SmolVLM alias.
    names = []
    for s in run.get('stages', []):
        if s.get('stage') in ('yolo_detection', 'smolvlm_inference', 'deepseek_cloud_inference'):
            name = model_name(s.get('model') or s.get('model_path'))
            if name not in names:
                names.append(name)
    return (' + '.join(names) if names else 'Unknown model', run.get('route', 'UNKNOWN'))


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
    return {'runs': len(runs), 'images': len({r.get('image') for r in runs if r.get('image')}),
            'latency_n': len(totals), 'mean_ms': mean(totals) if totals else None,
            'p95_ms': p95(totals), 'parts': parts, 'accuracy_n': len(scores),
            'accuracy': mean(scores) if scores else None, 'coverage': len(scores)/len(runs)}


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
    fig.tight_layout(rect=(0, .06, 1, .95))
    fig.savefig(directory / (name + '.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)


def chart_set(plt, directory, category, question, device, stats, memory, reference, status, method, local_models):
    directory.mkdir(parents=True, exist_ok=True)
    labels = [name.replace(' + ', '\n+ ') + '\n[' + route + ']' for name, route in stats]
    values = list(stats.values())
    xs = list(range(len(values)))
    width = max(8, len(xs) * 1.7)
    title = f'{category} | {device} | {status}\n{question}'
    fig, ax = plt.subplots(figsize=(width, 5.4))
    bottom = [0.] * len(xs)
    for part, color in zip(PARTS, COLORS):
        heights = [(v['parts'] or {}).get(part, 0)/1000 for v in values]
        if any(heights):
            ax.bar(xs, heights, bottom=bottom, label=part, color=color, width=.65)
        bottom = [b+h for b,h in zip(bottom, heights)]
    for i, v in enumerate(values):
        if v['mean_ms'] is None:
            ax.text(i, 0, 'N/A', ha='center', va='bottom')
        elif v['parts'] is None:
            ax.bar(i, v['mean_ms']/1000, color='#c0c0c0', hatch='//', width=.65,
                   label='Total only' if not any(u['parts'] is None and u['mean_ms'] is not None for u in values[:i]) else '_nolegend_')
        if v['p95_ms'] is not None:
            ax.scatter(i, v['p95_ms']/1000, marker='D', color='#232323', s=35, zorder=5,
                       label='P95 E2E' if not any(u['p95_ms'] is not None for u in values[:i]) else '_nolegend_')
            ax.annotate(f"mean {v['mean_ms']/1000:.2f}s\nP95 {v['p95_ms']/1000:.2f}s",
                        (i,max(v['mean_ms'],v['p95_ms'])/1000), xytext=(0,7), textcoords='offset points', ha='center', fontsize=9)
    ax.set_xticks(xs, labels); ax.set_ylabel('End-to-end latency (s)'); ax.set_ylim(bottom=0)
    ax.margins(y=.28); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    if ax.get_legend_handles_labels()[0]: ax.legend(loc='upper center', bbox_to_anchor=(.5,-.22), ncol=3, fontsize=9)
    fig.suptitle(title + '\nMean E2E latency by execution stage')
    fig.text(.01,.01,'Successful non-reused classification runs only. Other includes uninstrumented overhead; reference evaluation is not an execution stage.',fontsize=8, wrap=True)
    save_chart(plt, fig, directory, 'end_to_end_latency')

    fig, ax = plt.subplots(figsize=(width, 4.8))
    for i,v in enumerate(values):
        if v['accuracy'] is not None:
            score=v['accuracy']*100
            ax.bar(i, score, color='#319e89', width=.65)
            ax.text(i, score+2, f"{score:.2f}%\n{v['accuracy_n']}/{v['runs']} valid", ha='center', fontsize=9)
        else:
            ax.text(i, 3, 'N/A\n(no valid score)', ha='center', fontsize=9)
    ax.set_xticks(xs, labels); ax.set_ylabel('Mean task accuracy (%)'); ax.set_ylim(0,115)
    ax.set_yticks(range(0,101,20)); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    fig.suptitle(title + f'\nAccuracy ({method}) vs {reference}')
    fig.text(.01,.01,'Valid schema-v2 scores only. Zero is a valid score; failed evaluations are excluded. Agreement with cloud reference, not labeled ground truth.',fontsize=8, wrap=True)
    save_chart(plt, fig, directory, 'accuracy')

    # Resource measurements are model-specific, not end-to-end pipeline peaks.
    local_names = []
    for name, _ in stats:
        for m in name.split(' + '):
            if m not in local_names and (m in local_models or m in memory): local_names.append(m)
    for m in memory:
        if m not in local_names: local_names.append(m)
    fig, ax = plt.subplots(figsize=(max(8,len(local_names)*1.6),4.8))
    if local_names:
        for i,m in enumerate(local_names):
            for j,state in enumerate(('cold','warm')):
                observations=memory.get(m,{}).get(state,[]); x=i+(-.19 if j==0 else .19)
                if observations:
                    peak=max(observations); avg=mean(observations)
                    ax.bar(x,peak,width=.34,color=('#4777b2','#e39a38')[j],label=state.capitalize()+' max' if not any(memory.get(k,{}).get(state) for k in local_names[:i]) else '_nolegend_')
                    ax.scatter(x,avg,marker='D',color='#242424',s=24,zorder=5,label='Mean' if not any(memory.get(k,{}).get(t) for k in local_names[:i] for t in ('cold','warm')) and (j==0 or not memory.get(m,{}).get('cold')) else '_nolegend_')
                    ax.annotate(f'{peak:,.0f}\nn={len(observations)}',(x,peak),xytext=(0,5),textcoords='offset points',ha='center',fontsize=8)
                else: ax.text(x,0,'N/A',ha='center',va='bottom',fontsize=8)
        ax.set_xticks(range(len(local_names)),local_names,rotation=12 if len(local_names)>3 else 0)
        ax.margins(y=.25); ax.set_ylim(bottom=0)
        if ax.get_legend_handles_labels()[0]: ax.legend(loc='upper left')
    else:
        ax.text(.5,.5,'No local resource measurements available',ha='center',transform=ax.transAxes);ax.set_xticks([])
    ax.set_ylabel('Additional system RAM (MiB)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle(title+'\nMeasured peak additional system RAM by model')
    fig.text(.01,.01,'Separate resource benchmarks (not total pipeline memory or weight size). N/A = not measured. Qwen classifier memory shown only when recorded.',fontsize=8,wrap=True)
    save_chart(plt,fig,directory,'memory')

    with (directory/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['model_path','route','images','runs','latency_n','mean_ms','p95_ms','accuracy_n','accuracy','coverage']+list(PARTS)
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
