"""Offline checks for sampling, answer evaluation and the saved judge inputs."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.preprocess import download_datasets
from scripts.preprocess.generate_eval_data import prepare
from src.craft import run_eval
from src.eval import Evaluator
from src.eval import metrics
from src.rewards import craft_rewards as rewards
from src.train.sft_trainer import validate_record


class AnswerEvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.evaluator = Evaluator(project_root=str(self.root))
        self.raw = self.root / 'raw'
        self.data = self.root / 'data' / 'test'
        source = self.raw / 'musique' / 'dev.jsonl'
        source.parent.mkdir(parents=True)
        with source.open('w', encoding='utf-8') as stream:
            for i in range(4):
                row = {
                    'id': f'q{i}', 'question': 'Capital of France?', 'answers': ['Paris'],
                    'contexts': [{'title': 'France', 'content': 'Paris.', 'is_supporting': True}],
                }
                stream.write(json.dumps(row) + '\n')

    def test_missing_download_splits_fail(self):
        def incomplete_archive(url, path, *args, **kwargs):
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('data_ids_april7/train.json', '[]')
                archive.writestr('data_ids_april7/musique_ans_v1.0_train.jsonl', '')
                archive.writestr('data_ids_april7/musique_full_v1.0_dev.jsonl', '')
            return True

        with patch.object(download_datasets, 'download_file', incomplete_archive):
            self.assertFalse(download_datasets.download_2wiki(self.root / '2wiki'))
        with patch.dict(sys.modules, gdown=SimpleNamespace(download=incomplete_archive)):
            self.assertFalse(download_datasets.download_musique(self.root / 'musique'))

    def test_citation_sets(self):
        for ids, expected in [('[1, 2]', 1), ('[2, 3]', 0.5), ('[3]', 0), ('[true]', 0)]:
            self.assertEqual(metrics.relevance_score(f'<gold_docs>{ids}</gold_docs>', [2, 1]), expected)

    def test_legacy_format_and_demonstration_checks(self):
        plan, docs = '<plan>P</plan>', '<gold_docs>[1, 2]</gold_docs>'
        reason, answer = '<reason>R</reason>', '<answer>Paris</answer>'
        for i, sections in enumerate(((plan, docs, reason, answer), (docs, reason, answer),
                                      (plan, reason, answer), (reason, answer), (answer,)), 1):
            version = f'v{i}'
            trace = '\n'.join(sections) + '\n'
            self.assertEqual(metrics.format_score(trace, version), 1)
            self.assertTrue(metrics.valid_demonstration_format(trace, version))
            for section in sections:
                tag = section[1:].split('>', 1)[0]
                for empty in ('', ' \t\n '):
                    blank = trace.replace(section, f'<{tag}>{empty}</{tag}>')
                    self.assertEqual(metrics.format_score(blank, version), 1)
                    self.assertFalse(metrics.valid_demonstration_format(blank, version))
            if i <= 2:
                for ids in ('not JSON', 'null', '{}', '1', '[1,]', '[true]', '[1.0]', '["1"]', '[0]', '[-1]'):
                    invalid = trace.replace('[1, 2]', ids)
                    self.assertEqual(metrics.format_score(invalid, version), 1, ids)
                    self.assertFalse(metrics.valid_demonstration_format(invalid, version), ids)
                    self.assertEqual(metrics.relevance_score(invalid, [1], version), 0, ids)
                self.assertTrue(metrics.valid_demonstration_format(trace.replace('[1, 2]', ' [] '), version))

    def test_format_gates_training_but_not_offline_extraction(self):
        trace = '<gold_docs>[1]</gold_docs><plan>P</plan><reason>R</reason><answer>Paris</answer>'
        scores = metrics.get_all_scores(trace, ['Paris'], [1], 'v1')
        self.assertEqual(scores['format_score'], 0)
        for field in ('em_score', 'f1_score', 'accuracy_score', 'relevance_score'):
            self.assertEqual(scores[field], 1)
        self.assertEqual(rewards.accuracy_score(trace, ['Paris'], 'v1'), 0)
        self.assertEqual(rewards.relevance_score(trace, [1], 'v1'), 0)
        for invalid in (trace, '<plan> </plan><gold_docs>[1]</gold_docs><reason>R</reason><answer>Paris</answer>',
                        '<plan>P</plan><gold_docs>oops</gold_docs><reason>R</reason><answer>Paris</answer>'):
            row = dict(id='one', template_version='v1', messages=[
                dict(role='user', content='Q'), dict(role='assistant', content=invalid)])
            with self.assertRaisesRegex(ValueError, 'invalid v1'):
                validate_record(row, 'v1', 'one')

    def test_malformed_support_labels_are_rejected_before_inference(self):
        prepare('musique', self.raw, self.data, ['v1'], 1, 42)
        path = self.data / 'musique_1_v1.jsonl'
        sample = json.loads(path.read_text())
        for support in ('[]', {}, [True], ['1'], [0], [-1], [1.5]):
            path.write_text(json.dumps(dict(sample, supporting_ids=support)))
            with self.assertRaisesRegex(ValueError, 'supporting_ids'):
                self.evaluator.load_dataset(path, 'v1')

    @patch.dict(os.environ, BATCH_SIZE='1')
    @patch.object(sys, 'path', sys.path.copy())
    @patch.object(Evaluator, 'check_server', return_value=True)
    @patch('src.eval.evaluator.OpenAI')
    def test_missing_labels_excluded_from_citation_denominator(self, client, _check):
        client.return_value.models.list.return_value.data = [SimpleNamespace(id='policy')]
        create = client.return_value.chat.completions.create
        for version, count in [('v1', 2), ('v2', 4)]:
            prepare('musique', self.raw, self.data, [version], count, 42)
            path = self.data / f'musique_{count}_{version}.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            del rows[0]['supporting_ids']
            rows[1]['supporting_ids'] = None
            if count == 4:
                rows[2]['supporting_ids'] = []
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            trace = ('<plan>P</plan>' if version == 'v1' else '') + (
                '<gold_docs>[]</gold_docs><reason>R</reason><answer>Paris</answer>')
            create.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content=trace))]
            summary = self.evaluator.run(dataset=str(path), template_version=version, runs=2, output_dir=version)
            for run in ('run_01', 'run_02'):
                folder = self.root / version / run
                results = [json.loads(line) for line in (folder / 'results.jsonl').read_text().splitlines()]
                self.assertEqual([r['supporting_ids'] for r in results], [None, None, [], [1]][:count])
                self.assertEqual([r['relevance_score'] for r in results], [None, None, 1, 0][:count])
                per_run = json.loads((folder / 'summary.json').read_text())
                self.assertEqual(per_run['num_relevance_samples'], count - 2)
                self.assertEqual(per_run.get('relevance_score'), summary.get('relevance_score'))
            self.assertEqual(summary['num_relevance_samples'], count - 2)
            self.assertEqual(summary['em_score'], 1)
            self.assertEqual(summary['f1_score'], 1)
            if count == 2:
                self.assertNotIn('relevance_score', summary)
            else:
                self.assertEqual(summary['relevance_score'], 0.5)

    def test_downloader_records_across_benchmarks_and_templates(self):
        common = {
            '_id': '42', 'question': 'Capital of France?', 'answer': 'Paris',
            'context': [['France', ['Paris.']]], 'supporting_facts': [['France', 0]],
        }
        musique = {
            'id': '42', 'question': common['question'], 'answer': 'Paris',
            'paragraphs': [{'title': 'France', 'paragraph_text': 'Paris.', 'is_supporting': True}],
        }
        rows = {
            'hotpotqa': download_datasets.convert_hotpotqa_sample(common),
            '2wiki': download_datasets.convert_2wiki_sample(common),
            'musique': download_datasets.convert_musique_sample(musique),
        }
        versions = ['v1', 'v2', 'v3', 'v4', 'v5']
        for name, row in rows.items():
            folder = self.raw / name
            folder.mkdir(exist_ok=True)
            (folder / 'dev.jsonl').write_text(json.dumps(row) + '\n')
            prepare(name, self.raw, self.data, versions, 1, 42)
            for version in versions:
                path = self.data / f'{name}_1_{version}.jsonl'
                record, = self.evaluator.load_dataset(path, version)
                self.assertEqual(record['id'], f'{name}_42')
                self.assertEqual(record['supporting_ids'], [1])
                self.assertEqual(record['answers'], ['Paris'])
                message, = record['prompt']
                self.assertEqual(message['role'], 'user')
                self.assertIsInstance(message['content'], str)
                self.assertIn(common['question'], message['content'])
                self.assertIn('1. France: Paris.', message['content'])
                self.assertNotIn('<|im_start|>', message['content'])

    def test_fixed_sample_across_templates_and_repeated_preparation(self):
        prepare('musique', self.raw, self.data, ['v1', 'v2'], 3, 42)
        path = self.data / 'musique_3_v1.jsonl'
        first = self.evaluator.load_dataset(path, 'v1')
        second = self.evaluator.load_dataset(self.data / 'musique_3_v2.jsonl', 'v2')
        ids = [row['id'] for row in first]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(ids, [row['id'] for row in second])
        self.assertNotEqual(first[0]['prompt'], second[0]['prompt'])
        self.assertEqual(first[0]['source_split'], 'dev')
        self.assertEqual(first[0]['sampling_seed'], 42)
        prepare('musique', self.raw, self.data, ['v1'], 3, 42)
        self.assertEqual(first, self.evaluator.load_dataset(path))
        with self.assertRaisesRegex(ValueError, 'expected template'):
            self.evaluator.load_dataset(path, 'v2')
        with self.assertRaisesRegex(ValueError, 'requested 5'):
            prepare('musique', self.raw, self.data, ['v1'], 5, 42)

    def test_duplicate_ids_are_rejected(self):
        prepare('musique', self.raw, self.data, ['v1'], 1, 42)
        dataset = self.data / 'musique_1_v1.jsonl'
        dataset.write_bytes(dataset.read_bytes() * 2)
        with self.assertRaisesRegex(ValueError, 'duplicate ID'):
            self.evaluator.load_dataset(dataset)

    def test_conflicting_judge_inputs_rejected_during_loading(self):
        prepare('musique', self.raw, self.data, ['v1'], 1, 42)
        path = self.data / 'musique_1_v1.jsonl'
        sample = json.loads(path.read_text())
        for key, other in [('question', 'Capital of Italy?'), ('documents', '1. Italy: Rome.')]:
            with self.subTest(key=key):
                path.write_text(json.dumps({**sample, key: other}))
                with self.assertRaisesRegex(ValueError, f'conflicting {key}'):
                    self.evaluator.load_dataset(path, 'v1')

    def test_custom_prompts_and_example_blocks(self):
        path = self.root / 'custom.jsonl'
        example = '<query>Example?</query><docs>1. Example.</docs>'
        actual = '<question> Capital of France? </question><documents>1. Paris.</documents>'
        for content in ('Capital of France? See 1. Paris.',
                        '<query>{query}</query><docs>{docs}</docs>',
                        example + '**User**: ' + actual, actual):
            with self.subTest(content=content):
                prompt = [{'role': 'system', 'content': example},
                          {'role': 'user', 'content': content}]
                sample = dict(question='Capital of France?', documents='1. Paris.',
                              prompt=prompt, answers=['Paris'])
                path.write_text(json.dumps(sample))
                self.assertEqual(self.evaluator.load_dataset(path), [sample])

    def test_older_prompt_only_file(self):
        prepare('musique', self.raw, self.data, ['v1'], 1, 42)
        path = self.data / 'musique_1_v1.jsonl'
        sample = json.loads(path.read_text())
        del sample['question'], sample['documents']
        path.write_text(json.dumps(sample))
        loaded = self.evaluator.load_dataset(path)[0]
        self.assertEqual(loaded['question'], 'Capital of France?')
        self.assertEqual(loaded['documents'], '1. France: Paris.')

    @patch('src.craft.run_eval.Evaluator')
    def test_cli_passes_overrides(self, evaluator):
        args = ['run_eval.py', '--dataset', 'musique', '--template_version', 'v4',
                '--model', 'served-id', '--runs', '10', '--output-dir', 'my output']
        with patch.object(sys, 'argv', args):
            run_eval.main()
        evaluator.return_value.run.assert_called_once_with(
            dataset='musique', template_version='v4', model='served-id',
            runs=10, output_dir='my output',
        )

    @patch('src.eval.evaluator.OpenAI')
    def test_served_model_resolution(self, client):
        served = client.return_value.models.list.return_value
        served.data = [SimpleNamespace(id='first'), SimpleNamespace(id='second')]
        for name in (None, 'missing'):
            with self.assertRaises(ValueError):
                self.evaluator.setup_client('http://localhost', 8002, name)
        served.data = served.data[:1]
        self.evaluator.setup_client('http://localhost', 8002, None)
        self.assertEqual(self.evaluator.model_name, 'first')

    @patch.dict(os.environ)
    @patch.object(sys, 'path', sys.path.copy())
    @patch.object(Evaluator, 'check_server', return_value=True)
    @patch('src.eval.evaluator.OpenAI')
    def test_ten_pass_mean_and_full_traces(self, client, _check):
        prepare('musique', self.raw, self.data, ['v4'], 1, 42)
        dataset = self.data / 'musique_1_v4.jsonl'
        sample = json.loads(dataset.read_text())
        client.return_value.models.list.return_value.data = [
            SimpleNamespace(id='first'), SimpleNamespace(id='selected'),
        ]
        create = client.return_value.chat.completions.create
        responses = [f'<reason>Test</reason><answer>{city}</answer>' for city in ['Paris', 'Rome'] * 5]
        metadata = [{'finish_reason': 'length'}, {'finish_reason': 'stop'}] + [{}] * 8
        create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), **info)])
            for text, info in zip(responses, metadata)
        ]
        result = self.evaluator.run(
            dataset=str(dataset), template_version='v4', model='selected',
            runs=10, output_dir='out',
        )
        self.assertEqual(create.call_count, 10)
        for call in create.call_args_list:
            self.assertEqual(call.kwargs['model'], 'selected')
            self.assertEqual(call.kwargs['messages'], sample['prompt'])
        out = self.root / 'out'
        self.assertEqual(result, json.loads((out / 'summary.json').read_text()))
        self.assertNotIn('relevance_score', result)
        self.assertEqual(result['dataset_sha256'], hashlib.sha256(dataset.read_bytes()).hexdigest())
        self.assertEqual(result['num_runs'], 10)
        self.assertEqual(result['num_samples'], 1)
        self.assertEqual(result['em_score'], 0.5)
        self.assertEqual(result['f1_score'], 0.5)
        for index, text in enumerate(responses, 1):
            folder = out / f'run_{index:02d}'
            summary = json.loads((folder / 'summary.json').read_text())
            self.assertEqual(summary['run_index'], index)
            self.assertEqual(summary['predictions_sha256'],
                             hashlib.sha256((folder / 'results.jsonl').read_bytes()).hexdigest())
            record = json.loads((folder / 'results.jsonl').read_text())
            self.assertEqual(record['id'], sample['id'])
            self.assertEqual(record['question'], 'Capital of France?')
            self.assertEqual(record['documents'], '1. France: Paris.')
            self.assertEqual(record['full_response'], text)
            self.assertEqual(record['prediction'], 'Paris' if index % 2 else 'Rome')
            self.assertIsNone(record['relevance_score'])
            self.assertEqual(record.get('finish_reason'), metadata[index - 1].get('finish_reason'))

    @patch.dict(os.environ)
    @patch.object(sys, 'path', sys.path.copy())
    @patch.object(Evaluator, 'load_dataset', side_effect=FileNotFoundError)
    def test_named_benchmark_resolves_with_template(self, load):
        with self.assertRaises(FileNotFoundError):
            self.evaluator.run(dataset='2wiki', template_version='v2')
        load.assert_called_once_with(str(self.data / '2wiki_1000_v2.jsonl'), 'v2')
