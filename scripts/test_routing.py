"""Offline routing and runner checks; fake models never use GPU or API credit."""
import argparse
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from question_routing import (QuestionRouter, execute_selected, internal_drag,
                              load_config, load_internal_variant)
from run_evaluation import run


class RoutingTests(unittest.TestCase):
    def test_internal_adapter_runs_real_pipeline_with_fake_backends(self):
        # Exercise the adapter and Kevin's actual pipeline, not a mocked DRAG.
        # Only FlashRAG formatting/evaluation and the expensive backends are fake.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'improvements'))
        from drag_plus.runner.fake import FakeGenerator, FakeRetriever, FakeTemplate
        from drag_plus.runner.records import WorkItem
        evaluator = types.ModuleType('flashrag.evaluator')
        evaluator.Evaluator = Mock()
        prompt = types.ModuleType('flashrag.prompt')
        prompt.PromptTemplate = lambda **kwargs: FakeTemplate()
        generator, retriever = FakeGenerator(), FakeRetriever()
        generator.tokenizer = types.SimpleNamespace(encode=lambda text, **kwargs: text.split())
        variant = {'name': 'test-internal06-07',
                   'flags': {'skip_duplicate_query': True, 'zero_novelty_exit': True}}
        modules = {'flashrag': types.ModuleType('flashrag'),
                   'flashrag.evaluator': evaluator, 'flashrag.prompt': prompt}
        with patch.dict(sys.modules, modules):
            adapter = internal_drag({'dataset_name': 'NQ'}, generator, retriever, variant)
            item = WorkItem({'id': 'sample', 'question': 'Who wrote the book?',
                             'golden_answers': ['reference']})
            naive = Mock()
            execute_selected([item], 'drag', {'drag': adapter, 'naive': naive}, None)
        self.assertTrue(item.output['pred'])
        self.assertEqual(item.output['internal_variant'], variant)
        self.assertTrue(item.output['internal_call_timings'])
        self.assertIn('QueryStage_QueryPool', item.output)
        naive.run.assert_not_called()

    def test_internal_adapter_rejects_unreviewed_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'variant.json'
            path.write_text(json.dumps({'flags': {'retriever': 'hybrid'}}))
            with self.assertRaisesRegex(ValueError, 'only evidence/moderator'):
                load_internal_variant(path)

    def test_one_call_and_question_only(self):
        call = Mock(return_value='{"label":"2wiki"}')
        router = QuestionRouter(load_config(), 'llm', llm_call=call)
        decision = router.classify('Where was her husband born?')
        self.assertEqual(decision['selected_method'], 'drag')
        self.assertFalse(decision['fallback'])
        self.assertEqual(call.call_count, 1)
        messages = call.call_args.args[0]
        self.assertEqual(json.loads(messages[-1]['content']), {'question':'Where was her husband born?'})
        with self.assertRaises(ValueError):
            router.classify({'question':'q','dataset':'2wiki','golden_answers':['gold']})

    def test_invalid_output_uses_recorded_fallback_not_retry(self):
        call = Mock(return_value='I cannot decide between NQ and PopQA')
        decision = QuestionRouter(load_config(), 'llm', llm_call=call).classify('Who wrote it?')
        self.assertEqual(call.call_count, 1)
        self.assertEqual(decision['status'], 'error')
        self.assertTrue(decision['fallback'])
        self.assertEqual(decision['selected_method'], 'naive')

    def test_dispatch_runs_only_selected_pipeline(self):
        pipelines = {'drag': Mock(), 'naive': Mock()}
        single, parse = object(), object()
        execute_selected(single, 'naive', pipelines, parse)
        pipelines['drag'].run.assert_not_called()
        pipelines['naive'].run.assert_called_once_with(single, do_eval=False, pred_process_fun=parse)

    def test_jev_payload_uses_six_labels_without_saving_key(self):
        config = load_config()
        labels = config['route_policy']
        body = dict(model=config['classifiers']['jev']['model'], answers={'dataset_source':dict(
            type='choice', choice='NQ', probabilities={k: int(k=='NQ') for k in labels})})
        captured = []
        def opener(request, timeout):
            captured.append(json.loads(request.data))
            return io.BytesIO(json.dumps(body).encode())
        result = QuestionRouter(config, 'jev', api_key='fake-test-key', opener=opener).classify('who sings this')
        self.assertEqual(captured[0]['state'], 'who sings this')
        self.assertEqual(set(captured[0]['questions']['dataset_source']['criteria']), set(labels))
        self.assertEqual(result['selected_method'], 'naive')
        self.assertNotIn('fake-test-key', json.dumps(result))

    def test_runner_routes_two_questions_and_both_has_separate_outputs(self):
        # Exercise the real runner, output writing, timings and branch selection.
        # Replace only the heavyweight FlashRAG/model boundary with small fakes.
        class Item:
            def __init__(self, row):
                self.row, self.output = row, {}
                self.id, self.question = row['id'], row['question']
            def update_output(self, name, value): self.output[name] = value
            def to_dict(self): return dict(self.row, output=self.output)
        class Dataset:
            def __init__(self, config, data):
                self.rows = [r if isinstance(r, Item) else Item(r) for r in data]
            def __iter__(self): return iter(self.rows)
            def __len__(self): return len(self.rows)
        class Config(dict):
            def __init__(self, path, settings): super().__init__(settings)
        class Template:
            def __init__(self, **kwargs): pass
            def get_string(self, messages): return json.dumps(messages)
        calls, generated = [], []
        generator, retriever = Mock(), object()
        def generate(prompt, **params):
            messages = json.loads(prompt)
            generated.append((messages,params))
            q = json.loads(messages[-1]['content'])['question']
            return [json.dumps({'label':'2wiki' if q=='question A' else 'NQ'})]
        generator.generate.side_effect = generate
        class Pipeline:
            branch = 'naive'
            def __init__(self, config, *args, **kwargs):
                self.generator, self.retriever = kwargs['generator'], kwargs['retriever']
                self.evaluator = types.SimpleNamespace(evaluate=lambda data: {'em':0.5,'f1':0.6})
                self.assert_shared = self.generator is generator and self.retriever is retriever
            def run(self, data, **kwargs):
                if not self.assert_shared:
                    raise AssertionError('Models were not reused')
                for item in data:
                    calls.append((self.branch,item.id))
                    if self.branch=='drag':
                        pool=self.query_stage_debate(item)
                        self.answer_stage_debate(item,pool)
                    item.update_output('pred','answer '+self.branch)
        class Drag(Pipeline):
            branch='drag'
            def query_stage_debate(self,item): return {}
            def answer_stage_debate(self,item,pool): return None
        modules = {}
        definitions = {
            'flashrag':{}, 'flashrag.config':{'Config':Config},
            'flashrag.dataset':{'Dataset':Dataset},
            'flashrag.pipeline':{'SequentialPipeline':Pipeline},
            'flashrag.prompt':{'PromptTemplate':Template},
            'flashrag.utils':{'get_generator':lambda c:generator,'get_retriever':lambda c:retriever},
            'model':{}, 'model.drag':{'DebateAugmentedRAG':Drag},
            'model.prompt':{'standard_rag_prompt_template':{'NQ':lambda c:object()}},
            'model.utils':{'single_agent_pred_parse':object()}}
        for name, attrs in definitions.items():
            modules[name]=types.ModuleType(name)
            modules[name].__dict__.update(attrs)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            config=root/'config.json'
            config.write_text(json.dumps(dict(model2path={'e5':str(root),'llama':str(root)},
                                             index_path=str(root),corpus_path=str(root))))
            rows=[dict(dataset='NQ',split='dev',id=str(i),question=q,golden_answers=['reference'])
                  for i,q in enumerate(['question A','question B'])]
            for method in ('routed','both'):
                calls.clear()
                generated.clear()
                args=argparse.Namespace(method=method,classifier='llm',routing_config=Path(__file__).resolve().parents[1]/'improvements/routing_config.json',
                    config=config,output=root/method)
                with patch.dict(sys.modules,modules), patch('run_evaluation.build_runtime',return_value=root), patch('sys.stdout',new_callable=io.StringIO):
                    run(args,rows)
                run_dir=next(args.output.iterdir())
                results=json.loads((run_dir/'dataset-results.json').read_text())
                if method=='routed':
                    self.assertEqual(calls,[('drag','0'),('naive','1')])
                    self.assertEqual(len(generated),2)
                    self.assertTrue(all('reference' not in json.dumps(m[-1]) for m,_ in generated))
                    self.assertEqual(results[0]['branch_counts'],{'drag':1,'naive':1})
                    records=[json.loads(s) for s in (run_dir/'routed/NQ-dev/questions.jsonl').read_text().splitlines()]
                    self.assertEqual([r['selected_method'] for r in records],['drag','naive'])
                    self.assertIn('stage_seconds',records[0]['item']['output'])
                    self.assertTrue((run_dir/'routing-records.jsonl').is_file())
                else:
                    self.assertEqual(calls,[('drag','0'),('drag','1'),('naive','0'),('naive','1')])
                    self.assertEqual(len(generated),0)
                    for branch in ('drag','naive'):
                        self.assertTrue((run_dir/branch/'NQ-dev/questions.jsonl').is_file())
                    self.assertEqual([r['method'] for r in results],['drag','naive'])


if __name__ == '__main__':
    unittest.main()
