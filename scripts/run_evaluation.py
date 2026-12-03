"""Run either method on saved question IDs without the old Pod's directory layout.

This submission runner is separate from the historical cloud scripts. It has
offline validation coverage; it has not been rerun on a GPU after packaging.

2026-11-27, Songtao Wang: optional internal-variant adapter connects the existing
classifier to Kevin's reviewed changes; omitted means the baseline is unchanged.
"""
import argparse
import datetime
import getpass
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from prepare_source import build_runtime
from question_routing import (DEFAULT_CONFIG, QuestionRouter, execute_selected,
                              internal_drag, load_config, load_internal_variant, timed_drag)

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / 'results/questions-200.jsonl'
METRICS = ['em', 'f1', 'acc', 'precision', 'recall']


def select_questions(path, dataset=None, limit=None, question_id=None):
    """Keep stored order and reject duplicates before importing GPU libraries."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('The question manifest is empty')
    identities = set()
    for row in rows:
        identity = (row['dataset'], row['split'], row['id'])
        if identity in identities:
            raise ValueError(f'Duplicate question: {identity}')
        identities.add(identity)
        if not row.get('question') or not row.get('golden_answers'):
            raise ValueError(f'Missing question/reference answer: {identity}')
    if dataset:
        rows = [row for row in rows if row['dataset'] == dataset]
    if question_id is not None:
        rows = [row for row in rows if str(row['id']) == str(question_id)]
        if len(rows) > 1:
            raise ValueError('Question ID is ambiguous; also specify --dataset')
    if limit is not None:
        if limit < 1:
            raise ValueError('--limit must be positive')
        rows = rows[:limit]
    if not rows:
        raise ValueError('No questions match the requested dataset')
    return rows


def resolve_paths(values, base):
    values = dict(values)
    def absolute(value):
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else (base / path).resolve())
    values['model2path'] = {key: absolute(value) for key, value in values['model2path'].items()}
    for key in ['index_path', 'corpus_path']:
        values[key] = absolute(values[key])
    return values


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def load_routing_records(source, rows, routing_config, internal_variant, overrides):
    """Task 6: reuse complete answers only; an interrupted question is rerun."""
    for filename, expected in [('routing-config.json', routing_config),
                               ('internal-variant.json', internal_variant),
                               ('config-resolved.json', overrides)]:
        if json.loads((source / filename).read_text()) != expected:
            raise ValueError(f'Cannot reuse routing results: {filename} changed')
    expected = {(r['dataset'], r['split'], r['id']): r for r in rows}
    saved = {}
    for line in (source / 'checkpoints.jsonl').read_text().splitlines():
        record = json.loads(line)
        item = record['item']
        key = record['dataset'], record['split'], item['id']
        row = expected[key]
        if key in saved or record['method'] != 'routed':
            raise ValueError('Duplicate or non-routing checkpoint')
        if any(item[k] != row[k] for k in ('question', 'golden_answers')):
            raise ValueError('Question or reference answers changed')
        if record['selected_method'] not in ('drag', 'naive') or 'pred' not in item['output']:
            raise ValueError('Incomplete routing checkpoint')
        saved[key] = record
    return saved


def run(args, rows):
    internal_path = getattr(args, 'internal_variant', None)
    internal_variant = load_internal_variant(internal_path) if internal_path else None
    routing_config = load_config(args.routing_config) if args.method == 'routed' else None
    api_key = None
    if args.method == 'routed' and args.classifier == 'jev':
        api_key = os.environ.get('TYPESAFE_API_KEY') or getpass.getpass('Jev API key (hidden): ')
        if not api_key:
            raise ValueError('Missing Jev API key')
    overrides = resolve_paths(json.loads(args.config.read_text()), args.config.parent)
    reuse_from = getattr(args, 'reuse_from', None)
    if reuse_from and args.method != 'routed':
        raise ValueError('Checkpoint reuse is limited to task 6 routed mode')
    reused = load_routing_records(reuse_from, rows, routing_config, internal_variant,
                                  overrides) if reuse_from else {}
    for value in [*overrides['model2path'].values(), overrides['index_path'], overrides['corpus_path']]:
        if not Path(value).exists():
            raise FileNotFoundError(f'Resource not found: {value}; see DATA_DOWNLOADS.md')
    # Preserve the saved source defaults; use explicit overrides for this machine.
    os.environ.setdefault('OMP_NUM_THREADS', '12')
    os.environ.setdefault('MKL_NUM_THREADS', '12')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    source = build_runtime()
    sys.path.insert(0, str(source))
    started = time.monotonic()
    from flashrag.config import Config
    from flashrag.dataset import Dataset
    from flashrag.pipeline import SequentialPipeline
    from flashrag.utils import get_generator, get_retriever
    from flashrag.prompt import PromptTemplate
    from model.drag import DebateAugmentedRAG
    from model.prompt import standard_rag_prompt_template
    from model.utils import single_agent_pred_parse

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = args.output / stamp
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'selected-questions.json', rows)
    write_json(out / 'config-resolved.json', overrides)
    if internal_variant is not None:
        write_json(out / 'internal-variant.json', internal_variant)
    if routing_config is not None:
        write_json(out / 'routing-config.json', routing_config)
    if reuse_from:
        path = reuse_from / 'checkpoints.jsonl'
        write_json(out / 'reused-records.json', dict(source=str(path), count=len(reused),
                   source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   note='Only completed records reused; interrupted question excluded'))
    groups = {}
    for row in rows:
        groups.setdefault((row['dataset'], row['split']), []).append(row)

    def config_for(name, split, method, count):
        settings = dict(overrides, dataset_name=name, split=[split], test_sample_num=count,
                        random_sample=False, save_dir=str(out / method / f'{name}-{split}'),
                        save_note=f'{method}_{name}', metrics=METRICS,
                        save_intermediate_data=True, save_metric_score=True)
        return Config(str(source / 'config/base_config.yaml'), settings)

    name, split = next(iter(groups))
    config = config_for(name, split, args.method, len(groups[(name, split)]))
    print('Loading model and index...', flush=True)
    generator, retriever = get_generator(config), get_retriever(config)
    router = None
    if routing_config is not None:
        template = PromptTemplate(config=config)

        def classify_with_shared_model(messages):
            prompt = template.get_string(messages=messages)
            # One short generation; overrides apply only to this call, not RAG.
            return generator.generate(prompt, max_tokens=32, do_sample=False)[0]

        router = QuestionRouter(routing_config, args.classifier,
                                llm_call=classify_with_shared_model, api_key=api_key)
    initialization = time.monotonic() - started
    print(f'Initialization: {initialization:.1f}s', flush=True)
    results = []
    methods = ['drag', 'naive'] if args.method == 'both' else [args.method]
    for method in methods:
        for (name, split), selected in groups.items():
            config = config_for(name, split, method, len(selected))
            # Golden answers go to the evaluator. The upstream pipeline builds
            # model prompts from the question and retrieved evidence, not gold.
            data = Dataset(config=config, data=[dict(id=r['id'], question=r['question'],
                           golden_answers=r['golden_answers']) for r in selected])
            pipelines = {}
            if method in ('drag', 'routed'):
                if internal_variant is not None:
                    pipelines['drag'] = internal_drag(config, generator, retriever, internal_variant)
                else:
                    pipelines['drag'] = timed_drag(DebateAugmentedRAG)(
                        config, generator=generator, retriever=retriever,
                        max_query_debate_rounds=3, max_answer_debate_rounds=3)
            if method in ('naive', 'routed'):
                pipelines['naive'] = SequentialPipeline(config, standard_rag_prompt_template[name](config),
                                                        generator=generator, retriever=retriever)
            pipeline = next(iter(pipelines.values()))
            elapsed_times, rag_times, route_times = [], [], []
            branch_counts = {'drag': 0, 'naive': 0}
            fallback_count = 0
            group_output = out / method / f'{name}-{split}'
            group_output.mkdir(parents=True, exist_ok=True)
            for position, item in enumerate(data):
                previous = reused.get((name, split, item.id))
                if previous is not None:
                    # These measured times predate the pause. Never reuse the
                    # unfinished question whose clock would include pause time.
                    for key, value in previous['item']['output'].items():
                        item.update_output(key, value)
                    elapsed_times.append(previous['elapsed_seconds'])
                    rag_times.append(previous['rag_seconds'])
                    route_times.append(previous['routing_seconds'])
                    branch_counts[previous['selected_method']] += 1
                    decision = item.output['routing']
                    fallback_count += int(decision['fallback'])
                    record = dict(previous, position=position, reuse_source=str(reuse_from))
                    for path in (out / 'checkpoints.jsonl', group_output / 'questions.jsonl'):
                        with path.open('a') as stream:
                            stream.write(json.dumps(record) + '\n')
                            stream.flush()
                            os.fsync(stream.fileno())
                    with (out / 'routing-records.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(dataset=name, split=split,
                                                      id=item.id, **decision)) + '\n')
                    print(f'Reused {name} {item.id}', flush=True)
                    continue
                single = Dataset(config=config, data=[item])
                print(f'Question {position + 1}/{len(data)} | {name} | {item.id}: {item.question}', flush=True)
                before = time.monotonic()
                routing = None
                selected_method = method
                if method == 'routed':
                    print(f'[START] Classification: {args.classifier}', flush=True)
                    routing = router.classify(item.question)
                    if args.classifier == 'llm':
                        routing['generator_model'] = overrides.get('generator_model')
                        routing['framework'] = overrides.get('framework')
                    selected_method = routing['selected_method']
                    item.update_output('routing', routing)
                    fallback_count += int(routing['fallback'])
                    print(f"[DONE] Classification: {routing['label']} -> {selected_method}; "
                          f"{routing['routing_seconds']:.3f}s; status={routing['status']}", flush=True)
                    # Preserve the decision even if the subsequent RAG fails.
                    with (out / 'routing-records.jsonl').open('a') as log:
                        log.write(json.dumps(dict(dataset=name, split=split, id=item.id, **routing)) + '\n')
                        log.flush()
                        os.fsync(log.fileno())
                print(f'[START] RAG: {selected_method}', flush=True)
                rag_started = time.monotonic()
                execute_selected(single, selected_method, pipelines, single_agent_pred_parse)
                rag_seconds = time.monotonic() - rag_started
                seconds = time.monotonic() - before
                routing_seconds = routing['routing_seconds'] if routing else 0.0
                item.update_output('inference_elapsed_seconds', seconds)
                item.update_output('rag_elapsed_seconds', rag_seconds)
                item.update_output('selected_method', selected_method)
                elapsed_times.append(seconds)
                rag_times.append(rag_seconds)
                route_times.append(routing_seconds)
                branch_counts[selected_method] += 1
                record = dict(method=method, dataset=name, split=split, position=position,
                              selected_method=selected_method,
                              routing_seconds=routing_seconds, rag_seconds=rag_seconds,
                              elapsed_seconds=seconds, item=item.to_dict())
                # Flush each finished answer so an interrupted run retains it.
                with (out / 'checkpoints.jsonl').open('a') as log:
                    log.write(json.dumps(record) + '\n')
                    log.flush()
                    os.fsync(log.fileno())
                with (group_output / 'questions.jsonl').open('a') as log:
                    log.write(json.dumps(record) + '\n')
                    log.flush()
                    os.fsync(log.fileno())
                print(f'[DONE] RAG: {rag_seconds:.3f}s | Total: {seconds:.3f}s', flush=True)
                print(method, name, position + 1, '/', len(data), item.id, f'{seconds:.2f}s', flush=True)
            metrics = pipeline.evaluator.evaluate(data)
            write_json(group_output / 'metrics.json', metrics)
            results.append(dict(method=method, dataset=name, split=split, count=len(data),
                                metrics=metrics, inference_seconds=sum(elapsed_times),
                                mean_seconds=sum(elapsed_times) / len(data),
                                rag_seconds=sum(rag_times), routing_seconds=sum(route_times),
                                branch_counts=branch_counts, fallback_count=fallback_count,
                                classifier=args.classifier if method == 'routed' else None,
                                output_dir=str(group_output)))
            write_json(out / 'dataset-results.json', results)
    write_json(out / 'summary.json', dict(initialization_seconds=initialization,
               reused_count=len(reused), new_count=len(rows) * len(methods) - len(reused),
               total_seconds=time.monotonic() - started, results=results,
               runner='submission convenience runner; not the historical experiment launcher'))
    print('Saved:', out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['drag', 'naive', 'both', 'routed'])
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--config', type=Path, default=PROJECT / 'config.example.json')
    parser.add_argument('--dataset', choices=['NQ', 'TriviaQA', 'PopQA', '2wiki', 'HotpotQA', 'StrategyQA'])
    parser.add_argument('--limit', type=int, help='First N matching questions, without resampling')
    parser.add_argument('--question-id', help='Select one stored question ID; combine with --dataset')
    parser.add_argument('--classifier', choices=['llm', 'jev'], default='llm',
                        help='Classifier for routed mode; llm reuses the loaded RAG model')
    parser.add_argument('--routing-config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--internal-variant', type=Path,
                        help='Reviewed internal-variant JSON, including selected requirements 06/07')
    parser.add_argument('--reuse-from', type=Path,
                        help='Task 6: reuse completed answers from an identical routed run')
    parser.add_argument('--output', type=Path, default=PROJECT / 'new-runs')
    parser.add_argument('--validate-only', action='store_true', help='Check inputs without GPU imports or downloads')
    args = parser.parse_args()
    rows = select_questions(args.manifest, args.dataset, args.limit, args.question_id)
    print('Selected questions:', len(rows))
    if args.question_id:
        print('Selected ID:', rows[0]['dataset'], rows[0]['id'])
    if args.method == 'routed':
        load_config(args.routing_config)
        print('Routing classifier:', args.classifier)
    if args.internal_variant:
        load_internal_variant(args.internal_variant)
        print('Internal variant:', args.internal_variant.name)
    if args.validate_only:
        print('Input validation passed; no model loaded.')
        return
    if args.method is None:
        parser.error('--method is required unless --validate-only is set')
    run(args, rows)


if __name__ == '__main__':
    main()
