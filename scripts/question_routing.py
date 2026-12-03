"""Question-only classifier and dispatch for the reproduction runner.

The local callback reuses the pipeline's generator. Only one selected RAG
pipeline runs; dataset origins and reference answers never enter classification.

2026-11-27: added Songtao Wang's evaluation adapter for Kevin's selected
internal improvements. The default router still calls the Judge-fixed baseline.
"""
import hashlib
import json
import math
from pathlib import Path
import time
import urllib.error
import urllib.request

LABELS = ('NQ', 'TriviaQA', 'PopQA', '2wiki', 'HotpotQA', 'StrategyQA')
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'improvements/routing_config.json'


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        return None


def open_request(request, timeout):
    return urllib.request.build_opener(NoRedirect).open(request, timeout=timeout)


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text())
    if set(config['route_policy']) != set(LABELS):
        raise ValueError('Routing policy must define all six source labels')
    if set(config['route_policy'].values()) - {'drag', 'naive'}:
        raise ValueError('Unknown RAG method in policy')
    if config['fallback_method'] not in ('drag', 'naive'):
        raise ValueError('Unknown fallback method')
    for provider in ('jev', 'llm'):
        if set(config['classifiers'][provider]['criteria']) != set(LABELS):
            raise ValueError('Classifier criteria must define all six source labels')
    return config


class QuestionRouter:
    def __init__(self, config, provider, llm_call=None, api_key=None, opener=open_request):
        if provider not in ('jev', 'llm'):
            raise ValueError('Unknown classifier')
        if provider == 'llm' and llm_call is None:
            raise ValueError('A shared local generator callback is required')
        if provider == 'jev' and not api_key:
            raise ValueError('Jev requires an API key')
        self.config, self.provider = config, provider
        self.llm_call, self.api_key, self.opener = llm_call, api_key, opener

    def classify(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Pass only a nonempty question string')
        started = time.monotonic()
        settings = self.config['classifiers'][self.provider]
        result = dict(classifier=self.provider, prompt_version=settings['version'],
                      status='error', label=None, fallback=True,
                      selected_method=self.config['fallback_method'])
        try:
            if self.provider == 'llm':
                messages = [
                    {'role': 'system', 'content': settings['instructions'] + '\nDefinitions: '
                     + json.dumps(settings['criteria'])},
                    {'role': 'user', 'content': json.dumps({'question': question})}]
                # No hidden retry: malformed output is a recorded fallback.
                raw = self.llm_call(messages)
                result['raw_output'] = raw
                label = json.loads(raw)['label']
                result['backend'] = 'shared_flashrag_generator'
            else:
                payload = dict(model=settings['model'], state=question, questions={
                    'dataset_source': dict(type='choice', instructions=settings['instructions'],
                                           criteria=settings['criteria'])})
                request = urllib.request.Request('https://api.typesafe.ai/v1/systemone',
                    data=json.dumps(payload).encode(), headers={
                        'Authorization': 'Bearer ' + self.api_key, 'Content-Type': 'application/json'})
                with self.opener(request, timeout=self.config['timeout_seconds']) as response:
                    body = json.load(response)
                answer = body['answers']['dataset_source']
                label, probabilities = answer['choice'], answer['probabilities']
                if (answer.get('type') != 'choice' or set(probabilities) != set(LABELS)
                        or any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1
                               for v in probabilities.values())
                        or not math.isclose(sum(probabilities.values()), 1, abs_tol=.01)
                        or probabilities.get(label, -1) + 1e-6 < max(probabilities.values())):
                    raise ValueError('Invalid Jev response')
                if body['model'] != settings['model']:
                    raise ValueError('Jev model version changed')
                result.update(probabilities=probabilities, response_model=body['model'],
                              backend='jev_https', usage=body.get('usage', {}))
            if label not in LABELS:
                raise ValueError('Unknown class label')
            result.update(status='ok', label=label, fallback=False,
                          selected_method=self.config['route_policy'][label])
        except urllib.error.HTTPError as error:
            code = error.code
            error.close()
            if code in (401, 402, 403):
                raise RuntimeError(f'Jev account error HTTP {code}; stopped without retry') from None
            result['error'] = f'HTTP {code}'
        except (OSError, ValueError, KeyError, TypeError) as error:
            # Do not save provider exception text; it may contain request bodies.
            result['error'] = type(error).__name__
        result['routing_seconds'] = time.monotonic() - started
        result['prompt_hash'] = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        return result


def execute_selected(single, method, pipelines, pred_process_fun):
    """Call exactly one branch and leave answer parsing specific to that branch."""
    if method == 'drag':
        return pipelines['drag'].run(single, do_eval=False)
    if method == 'naive':
        return pipelines['naive'].run(single, do_eval=False, pred_process_fun=pred_process_fun)
    raise ValueError('Unknown selected method')


def timed_drag(base):
    """Add stage timings without editing the original or Judge-fixed algorithm."""
    class TimedDRAG(base):
        def query_stage_debate(self, item):
            print('[START] Retrieval debate', flush=True)
            started = time.monotonic()
            result = super().query_stage_debate(item)
            self.stage_seconds = {'retrieval_debate': time.monotonic() - started}
            item.update_output('stage_seconds', dict(self.stage_seconds))
            print(f"[DONE] Retrieval debate: {self.stage_seconds['retrieval_debate']:.3f}s", flush=True)
            return result

        def answer_stage_debate(self, item, pool):
            print('[START] Answer debate', flush=True)
            started = time.monotonic()
            result = super().answer_stage_debate(item, pool)
            self.stage_seconds['answer_debate'] = time.monotonic() - started
            item.update_output('stage_seconds', dict(self.stage_seconds))
            print(f"[DONE] Answer debate: {self.stage_seconds['answer_debate']:.3f}s", flush=True)
            return result
    return TimedDRAG


def load_internal_variant(path):
    """Validate reviewed flags; Nov 27 adds the selected internal 06/07 exits."""
    values = json.loads(Path(path).read_text())
    allowed = {'evidence_store', 'preserve_query_evidence', 'moderator_final_only',
               'skip_duplicate_query', 'zero_novelty_exit'}
    flags = values.get('flags', {})
    if set(flags) - allowed:
        raise ValueError('Internal routing adapter accepts only evidence/moderator or reviewed exit flags')
    if flags.get('evidence_store', 'dict') not in ('dict', 'anchored'):
        raise ValueError('Unknown evidence store')
    if type(flags.get('moderator_final_only', False)) is not bool:
        raise ValueError('moderator_final_only must be boolean')
    if type(flags.get('preserve_query_evidence', False)) is not bool:
        raise ValueError('preserve_query_evidence must be boolean')
    for name in ('skip_duplicate_query', 'zero_novelty_exit'):
        if type(flags.get(name, False)) is not bool:
            raise ValueError(f'{name} must be boolean')
    if flags.get('preserve_query_evidence') and flags.get('evidence_store', 'dict') != 'dict':
        raise ValueError('Minimal retention requires the original dict/prompt format')
    return values


def internal_drag(config, generator, retriever, variant):
    """Adapt Kevin's pipeline to the existing evaluation/dispatch interface.

    The loaded Llama and original E5 retriever are shared with Naive and the
    classifier. No model, index, agent-role or answer-extraction replacement.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'improvements'))
    from drag_plus.flags import Flags
    from drag_plus.instrument.timing import CallRecorder
    from drag_plus.pipeline import DragPlusPipeline
    from flashrag.evaluator import Evaluator
    from flashrag.prompt import PromptTemplate

    flags = Flags(dict(variant['flags'], profile_calls=True))
    count = lambda text: len(generator.tokenizer.encode(text, add_special_tokens=False))
    pipeline = DragPlusPipeline(flags, generator, retriever, PromptTemplate(config=config),
                                config['dataset_name'], CallRecorder(time.monotonic, count), count)

    class Adapter:
        evaluator = Evaluator(config)

        def run(self, data, do_eval=False):
            for item in data:
                state = pipeline.run_item(item)
                item.update_output('internal_variant', variant)
                item.update_output('internal_call_timings', state.calls)
            if do_eval:
                self.evaluator.evaluate(data)
            return data

    return Adapter()
