"""Improvement evaluation added for Songtao Wang, November 2026.

Measure the existing six-label router without retrieval or answer generation.
Use one question per model call, the saved prompt, and the same FlashRAG Llama
backend as the full run. Model loading and warm-up are reported separately.
"""
import argparse
import datetime
import importlib.metadata
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from prepare_source import build_runtime
from question_routing import DEFAULT_CONFIG, LABELS, QuestionRouter, load_config
from run_evaluation import MANIFEST, resolve_paths, write_json


def load_questions(path, limit=None):
    """Classification needs source labels for scoring, but no reference answers."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen = set()
    for row in rows:
        identity = row['dataset'], row['split'], row['id']
        if row['dataset'] not in LABELS or identity in seen or not row['question'].strip():
            raise ValueError('Invalid classification input or duplicate question')
        seen.add(identity)
    if limit is not None:
        if limit < 1:
            raise ValueError('Limit must be positive')
        rows = rows[:limit]
    if not rows:
        raise ValueError('Empty classification input')
    return rows


def percentile(values, fraction):
    """Linearly interpolate percentiles; keep small pilot runs well-defined."""
    ordered = sorted(values)
    rank = (len(ordered) - 1) * fraction
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def summarise(records, policy):
    seconds = [x['routing']['routing_seconds'] for x in records]
    matrix = {actual: {predicted: 0 for predicted in (*LABELS, 'invalid')}
              for actual in LABELS}
    for record in records:
        label = record['routing']['label'] or 'invalid'
        matrix[record['expected_label']][label] += 1
    count = len(records)
    return dict(
        count=count,
        six_label_accuracy=sum(x['routing']['label'] == x['expected_label']
                               for x in records) / count,
        route_accuracy=sum(x['routing']['selected_method'] == policy[x['expected_label']]
                           for x in records) / count,
        fallback_count=sum(x['routing']['fallback'] for x in records),
        routing_seconds=dict(mean=statistics.mean(seconds), median=statistics.median(seconds),
                             p95=percentile(seconds, .95), minimum=min(seconds),
                             maximum=max(seconds), total=sum(seconds)),
        confusion_matrix=matrix,
        timing_definition='One sequential question, prompt formatting + blocking model '
                          'generation + label parsing; excludes model load and warm-up',
        accuracy_definition='Dataset-source agreement; route agreement uses the fixed '
                            'dataset-to-method policy, not per-question answer superiority')


def run(args):
    rows = load_questions(args.manifest, limit=args.limit)
    routing = load_config(args.routing_config)
    overrides = resolve_paths(json.loads(args.config.read_text()), args.config.parent)
    source = build_runtime()
    sys.path.insert(0, str(source))
    from flashrag.config import Config
    from flashrag.prompt import PromptTemplate
    from flashrag.utils import get_generator

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = args.output / stamp
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'routing-config.json', routing)
    write_json(output / 'selected-questions.json', rows)
    settings = dict(overrides, dataset_name=rows[0]['dataset'], split=[rows[0]['split']],
                    save_dir=str(output), save_intermediate_data=False)
    write_json(output / 'config-resolved.json', settings)
    started = time.monotonic()
    config = Config(str(source / 'config/base_config.yaml'), settings)
    # Deliberately do not construct a retriever, index, or RAG pipeline here.
    generator = get_generator(config)
    template = PromptTemplate(config=config)
    initialization = time.monotonic() - started

    def call(messages):
        prompt = template.get_string(messages=messages)
        return generator.generate(prompt, max_tokens=32, do_sample=False)[0]

    router = QuestionRouter(routing, 'llm', llm_call=call)
    warmup = [router.classify('Who wrote Hamlet?') for _ in range(args.warmup)]
    write_json(output / 'warmup.json', warmup)
    records = []
    with (output / 'classifications.jsonl').open('w') as stream:
        for index, row in enumerate(rows, 1):
            # Ground truth is used only after classification for offline scoring.
            decision = router.classify(row['question'])
            record = dict(dataset=row['dataset'], split=row['split'], id=row['id'],
                          question=row['question'], expected_label=row['dataset'], routing=decision)
            records.append(record)
            stream.write(json.dumps(record) + '\n')
            stream.flush()
            if index % 20 == 0 or index == len(rows):
                print(f'Classified {index}/{len(rows)}', flush=True)
    result = summarise(records, routing['route_policy'])
    result['initialization_seconds'] = initialization
    result['warmup_count'] = len(warmup)
    result['model_path'] = overrides['model2path'][overrides['generator_model']]
    result['prompt_version'] = routing['classifiers']['llm']['version']
    result['versions'] = {name: importlib.metadata.version(name)
                          for name in ['vllm', 'torch', 'transformers']}
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version',
                          '--format=csv,noheader'], capture_output=True, text=True)
    result['gpu'] = gpu.stdout.strip()
    write_json(output / 'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)
    print('Saved:', output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--routing-config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--warmup', type=int, default=3)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error('--warmup must be nonnegative')
    run(args)
