"""November 2026 improvement evaluation entry point, added for Songtao Wang.

Run Kevin's selected variants against identical saved questions. The model and
index are loaded once for the suite; this wrapper does not change DRAG logic.
Keep deployment/analysis utilities outside this evaluation entry point.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import threading
import time

from run_variant import build_backend, validate


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variants', type=Path, nargs='+', required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=['fake', 'flashrag'], default='flashrag')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--reuse-from', type=Path,
                        help='Reuse matching completed records from an identical prior variant')
    return parser.parse_args()


def reuse_checkpoints(source, destination, variant, rows, backend):
    """Task 5: carry verified results forward without rerunning their questions."""
    manifest = json.loads((source / 'run-manifest.json').read_text())
    flags = variant.flags.with_changes(profile_calls=True).to_manifest()
    if manifest['flags'] != flags or manifest['variant']['flags'] != variant.raw['flags']:
        raise ValueError('Cannot reuse results from different internal flags')
    if manifest['backend']['name'] != backend.name:
        raise ValueError('Cannot reuse results from a different backend')
    for name, value in backend.describe().items():
        if manifest['backend'].get(name) != value:
            raise ValueError(f'Cannot reuse results: backend {name} changed')
    if tuple(variant.arms) != ('drag',):
        raise ValueError('Reuse is limited to the selected DRAG-only task')
    identities = {(row['dataset'], row['split'], row['id']): (index, row)
                  for index, row in enumerate(rows)}
    path = source / 'checkpoints.jsonl'
    saved, seen = [], set()
    for line in path.read_text().splitlines():
        record = json.loads(line)
        identity = record['dataset'], record['split'], record['id']
        if record['status'] != 'done' or record['arm'] != 'drag' or identity in seen:
            raise ValueError('Reuse requires unique, completed DRAG records')
        index, row = identities[identity]
        if any(record[key] != row[key] for key in ('question', 'golden_answers')):
            raise ValueError('Question or reference answers changed')
        seen.add(identity)
        saved.append(dict(record, order=index, reuse_source=str(path)))
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / 'checkpoints.jsonl'
    if target.exists() or (destination / 'run-manifest.json').exists():
        raise FileExistsError('Refusing to overwrite an existing run')
    target.write_text(''.join(json.dumps(record) + '\n' for record in saved))
    provenance = dict(source=str(path), count=len(saved),
                      source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      note='Copied existing results; only remaining questions require inference')
    (destination / 'reused-records.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return len(saved)


def resource_monitor(stop, path):
    """Sample process-tree RSS and GPU usage; shared GPU memory is not RAM RSS."""
    import psutil
    process = psutil.Process()
    with path.open('a') as stream:
        while not stop.is_set():
            children = process.children(recursive=True)
            row = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
            rss, cpu_seconds = 0, 0.0
            for child in [process, *children]:
                try:
                    rss += child.memory_info().rss
                    cpu = child.cpu_times()
                    cpu_seconds += cpu.user + cpu.system
                except psutil.Error:
                    pass
            row['process_tree_rss_bytes'] = rss
            row['process_tree_cpu_seconds'] = cpu_seconds
            # RSS sums may count shared pages twice. Keep cgroup accounting too,
            # separating filesystem cache from anonymous application memory.
            cgroup = Path('/sys/fs/cgroup')
            try:
                row['cgroup_memory_bytes'] = int((cgroup / 'memory.current').read_text())
                fields = dict(line.split() for line in (cgroup / 'memory.stat').read_text().splitlines())
                row['cgroup_anon_bytes'] = int(fields['anon'])
                row['cgroup_file_bytes'] = int(fields['file'])
            except (OSError, ValueError, KeyError):
                pass
            try:
                gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                      '--format=csv,noheader,nounits'],
                                     capture_output=True, text=True, timeout=5)
                row['gpu_used_mib_util_percent'] = gpu.stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                row['gpu_sampling'] = 'unavailable'
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            stop.wait(2)


def prepare(args):
    """Validate every variant before allocating a model or loading the index."""
    selected, rows = [], None
    for variant_path in args.variants:
        options = argparse.Namespace(variant=variant_path, manifest=args.manifest,
                                     config=args.config, backend=args.backend,
                                     dataset=None, limit=args.limit)
        variant, current_rows = validate(options)
        if rows is not None and rows != current_rows:
            raise ValueError('Suite variants must use identical questions')
        rows = current_rows
        selected.append((options, variant))
    # Only backend-construction options need separate model/index initializations.
    fields = ('faiss_gpu', 'gpu_memory_utilization', 'enable_prefix_caching')
    signature = tuple(getattr(selected[0][1].flags, name) for name in fields)
    for _, variant in selected:
        if tuple(getattr(variant.flags, name) for name in fields) != signature:
            raise ValueError('Backend-construction flags differ; run separate suites')
        if variant.flags.retriever != 'e5':
            raise ValueError('Hybrid retrieval is outside the approved experiment scope')
    return selected, rows


def main():
    args = parse_args()
    selected, rows = prepare(args)
    if args.reuse_from and len(selected) != 1:
        raise ValueError('Reuse requires exactly one selected variant')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'selected-questions.json').write_text(json.dumps(rows, indent=2))
    stop = threading.Event()
    sampler = threading.Thread(target=resource_monitor,
                               args=(stop, args.output / 'resources.jsonl'), daemon=True)
    sampler.start()
    started = time.monotonic()
    try:
        print(f'Loading shared model/index; {len(rows)} questions per variant', flush=True)
        options, first = selected[0]
        backend = build_backend(options, first.flags, rows, args.output / 'backend')
        initialized = time.monotonic() - started
        loaded = backend.describe()
        index = getattr(backend.retriever, 'index', None)
        if index is not None:
            loaded['index_type'] = type(index).__name__
            loaded['index_vectors'] = int(index.ntotal)
            loaded['embedding_dimensions'] = int(index.d)
        (args.output / 'loaded-resources.json').write_text(json.dumps(loaded, indent=2))
        print(f'Initialization complete: {initialized:.1f}s', flush=True)
        from drag_plus.runner.run import RunRequest, run_variant
        results = []
        for _, variant in selected:
            if args.backend == 'flashrag':
                import faiss
                faiss.omp_set_num_threads(variant.flags.omp_threads)
            before = time.monotonic()
            print(f'BEGIN {variant.name}', flush=True)
            reused = reuse_checkpoints(args.reuse_from, args.output / variant.name,
                                       variant, rows, backend) if args.reuse_from else 0
            request = RunRequest(rows=rows, variant=variant, backend=backend,
                                 out_dir=args.output / variant.name, profile=True,
                                 resume=bool(args.reuse_from),
                                 progress=lambda message: print(message, flush=True))
            result = run_variant(request)
            results.append({'variant': variant.name, 'seconds': time.monotonic() - before,
                            'reused_records': reused, 'new_questions': len(rows) - reused,
                            'result': result})
            summary = {'initialization_seconds': initialized, 'runs': results,
                       'total_seconds': time.monotonic() - started}
            (args.output / 'suite-summary.json').write_text(json.dumps(summary, indent=2))
            if result['exit_status'] != 'complete':
                raise RuntimeError(f'{variant.name} failed; inspect saved records before retry')
            print(f'COMPLETE {variant.name}', flush=True)
    finally:
        stop.set()
        sampler.join(timeout=7)


if __name__ == '__main__':
    main()
