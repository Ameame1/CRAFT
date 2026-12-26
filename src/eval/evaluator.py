"""
CRAFT Evaluator - Main evaluation class.

Runs evaluation on test datasets using the CRAFT model via vLLM server.
Supports template versions v1-v5 with concurrent inference.
"""

import hashlib
import os
import sys
import json
import time
from datetime import datetime
from statistics import fmean
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Optional, List, Tuple

import requests
from openai import OpenAI

from src.utils import load_config
from src.eval.metrics import get_all_scores, extract_answer, valid_document_ids


class Evaluator:
    """
    General evaluator for CRAFT models.

    Supports evaluation with different configurations and template versions (v1-v5).
    Connects to a running vLLM server for inference.
    """

    def __init__(
        self,
        config_name: str = "eval",
        project_root: Optional[str] = None,
        component_type: str = "craft"
    ):
        """
        Initialize evaluator.

        Args:
            config_name: Name of the config file (without .yaml extension)
            project_root: Path to project root (auto-detected if not provided)
            component_type: Type of component being evaluated ("craft")
        """
        self.config_name = config_name
        self.component_type = component_type

        # Auto-detect project root if not provided
        if project_root is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.project_root = os.path.dirname(os.path.dirname(script_dir))
        else:
            self.project_root = project_root

        self.client: Optional[OpenAI] = None
        self.model_name: Optional[str] = None

    def setup_environment(self):
        """Set up evaluation environment variables and paths."""
        os.environ['VLLM_ATTENTION_BACKEND'] = 'FLASH_ATTN'
        os.environ['VLLM_USE_TRITON_FLASH_ATTN'] = '0'

        if self.project_root not in sys.path:
            sys.path.insert(0, self.project_root)

    def load_config(self) -> Dict[str, Any]:
        """Load evaluation configuration from YAML file."""
        config = load_config(self.config_name)
        if not config:
            raise ValueError(f"Failed to load config: {self.config_name}")
        return config

    def load_dataset(self, dataset_path: str, template_version: Optional[str] = None) -> List[Dict]:
        """
        Load test dataset from JSONL file.

        Args:
            dataset_path: Path to dataset file
            template_version: Expected version for records that declare one

        Returns:
            List of data items. Each item is expected to have:
                - prompt: list of message dicts (chat format)
                - answers: list of correct answers
                - id: sample identifier
                - supporting_ids: one-based positions, [] for no evidence or null if unannotated
        """
        from src.rewards.craft_rewards import extract_question_documents_from_messages

        data = []
        digest = hashlib.sha256()
        ids = set()
        with open(dataset_path, 'rb') as f:
            for line_no, line in enumerate(f, 1):
                digest.update(line)
                if not line.strip():
                    continue
                sample = json.loads(line)
                location = f'{dataset_path}:{line_no}'
                if template_version and sample.get('template_version', template_version) != template_version:
                    raise ValueError(f'{location}: expected template {template_version}')
                uid = sample.get('id', len(data))
                if type(uid) not in (str, int) or not str(uid).strip() or uid in ids:
                    raise ValueError(f'{location}: invalid or duplicate ID {uid!r}')
                ids.add(uid)
                prompt, answers = sample.get('prompt'), sample.get('answers')
                if (not isinstance(prompt, list) or not prompt or
                        not all(isinstance(m, dict) and m.get('role') and isinstance(m.get('content'), str)
                                for m in prompt) or
                        not isinstance(answers, list) or not answers or
                        not all(isinstance(a, str) and a.strip() for a in answers)):
                    raise ValueError(f'{location}: expected a chat prompt and reference answers')
                support = sample.get('supporting_ids')
                if support is not None and not valid_document_ids(support):
                    raise ValueError(f'{location}: supporting_ids must be a list of positive integers')
                # The policy receives the prompt, while the judge receives these fields.
                # Compare only the final user block, ignoring empty schema placeholders.
                questions, documents = extract_question_documents_from_messages([prompt])
                for key, embedded in (('question', questions[0]), ('documents', documents[0])):
                    if embedded in ('...', '…', '{query}', '{question}', '{docs}', '{documents}'):
                        embedded = ''
                    value = sample.setdefault(key, embedded)
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f'{location}: missing {key}')
                    if embedded and value.strip() != embedded:
                        raise ValueError(f'{location}: conflicting {key} in prompt and record')
                data.append(sample)
        if not data:
            raise ValueError(f'Empty dataset: {dataset_path}')
        self.dataset_sha256 = digest.hexdigest()
        return data

    def check_server(self, host: str, port: int) -> bool:
        """Check if vLLM server is running and responsive."""
        try:
            resp = requests.get(f"{host}:{port}/v1/models", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def setup_client(self, host: str, port: int, model: Optional[str]) -> None:
        """
        Initialize the OpenAI-compatible client and resolve model name.

        Args:
            host: vLLM server host (e.g., "http://localhost")
            port: vLLM server port
            model: Requested served model ID, optional for a single-model server
        """
        base_url = f"{host}:{port}/v1"
        self.client = OpenAI(base_url=base_url, api_key="not-needed")

        available = [item.id for item in self.client.models.list().data]
        if model:
            if model not in available:
                raise ValueError(f'Requested model {model!r} is unavailable. Served IDs: {available}')
            self.model_name = model
        elif len(available) == 1:
            self.model_name = available[0]
        else:
            raise ValueError(f'Specify --model with one of the served IDs: {available}')

        print(f"Connected to vLLM server at {base_url}")
        print(f"Using model: {self.model_name}")

    def make_request(
        self,
        prompt_messages: List[Dict],
        temperature: float,
        max_new_tokens: int,
        top_p: float,
        stop_words: List[str],
        max_retries: int = 3,
        *,
        response_metadata: Optional[Dict] = None,
    ) -> str:
        """
        Send a single chat completion request to the vLLM server.

        Args:
            prompt_messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_new_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            stop_words: Stop sequences
            max_retries: Number of retries on failure
            response_metadata: Optional output dictionary for server metadata

        Returns:
            Generated response text. Request failures stop evaluation.
        """
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=prompt_messages,
                    temperature=temperature,
                    max_tokens=max_new_tokens,
                    top_p=top_p,
                    stop=stop_words if stop_words else None,
                )
                choice = response.choices[0]
                content = choice.message.content or ""
                reason = getattr(choice, 'finish_reason', None)
                if response_metadata is not None and reason is not None:
                    response_metadata['finish_reason'] = reason
                return content
            except Exception as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(f"Inference failed after {max_retries} attempts") from e
                time.sleep(1)
        raise ValueError("max_retries must be positive")

    def process_sample(
        self,
        sample_idx: int,
        sample: Dict,
        temperature: float,
        max_new_tokens: int,
        top_p: float,
        stop_words: List[str],
        template_version: str,
    ) -> Dict:
        """
        Process a single dataset sample: run inference and compute scores.

        Args:
            sample_idx: Index of the sample (for ordering results)
            sample: Dataset sample dict
            temperature: Sampling temperature
            max_new_tokens: Maximum tokens to generate
            top_p: Top-p parameter
            stop_words: Stop sequences
            template_version: Template version (v1-v5)

        Returns:
            Result dict with scores and raw outputs
        """
        prompt_messages = sample['prompt']
        metadata = {}
        response = self.make_request(
            prompt_messages, temperature, max_new_tokens, top_p, stop_words,
            response_metadata=metadata,
        )

        answers = sample.get('answers', [])
        supporting_ids = sample.get('supporting_ids')

        # Compute all metrics
        scores = get_all_scores(response, answers, supporting_ids, template_version)
        pred_answer = extract_answer(response)

        return {
            'idx': sample_idx,
            'id': sample.get('id', sample_idx),
            'template_version': template_version,
            'question': sample['question'],
            'documents': sample['documents'],
            'ground_truth': answers,
            'supporting_ids': supporting_ids,
            'prediction': pred_answer,
            'full_response': response,
            **metadata,
            'em_score': scores['em_score'],
            'f1_score': scores['f1_score'],
            'format_score': scores['format_score'],
            'accuracy_score': scores['accuracy_score'],
            'relevance_score': scores['relevance_score'],
        }

    def run_inference(
        self,
        data: List[Dict],
        temperature: float,
        max_new_tokens: int,
        top_p: float,
        stop_words: List[str],
        template_version: str,
        max_workers: int = 32,
        batch_size: int = 100,
    ) -> Tuple[List[Dict], Dict[str, float]]:
        """
        Run concurrent inference on the full dataset.

        Args:
            data: List of dataset samples
            temperature: Sampling temperature
            max_new_tokens: Max tokens to generate
            top_p: Top-p parameter
            stop_words: Stop sequences
            template_version: Template version (v1-v5)
            max_workers: Number of concurrent requests
            batch_size: Samples per progress-reporting batch

        Returns:
            Tuple of (results list, aggregate metrics dict)
        """
        results = []
        totals = {
            'em_score': 0.0,
            'f1_score': 0.0,
            'format_score': 0.0,
            'accuracy_score': 0.0,
        }
        relevance_total = 0.0
        relevance_count = 0
        start_time = time.time()
        num_batches = (len(data) + batch_size - 1) // batch_size

        for batch_idx in range(num_batches):
            batch_start = batch_idx * batch_size
            batch_end = min((batch_idx + 1) * batch_size, len(data))
            batch = data[batch_start:batch_end]

            batch_results = []
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        self.process_sample,
                        batch_start + i,
                        sample,
                        temperature,
                        max_new_tokens,
                        top_p,
                        stop_words,
                        template_version,
                    ): i
                    for i, sample in enumerate(batch)
                }
                for future in as_completed(futures):
                    batch_results.append(future.result())

            batch_results.sort(key=lambda x: x['idx'])
            results.extend(batch_results)

            for r in batch_results:
                for k in totals:
                    totals[k] += r[k]
                if r['relevance_score'] is not None:
                    relevance_total += r['relevance_score']
                    relevance_count += 1

            processed = batch_end
            elapsed = time.time() - start_time
            throughput = processed / elapsed if elapsed > 0 else 0
            relevance = f"{relevance_total/relevance_count:.4f}" if relevance_count else 'N/A'
            print(
                f"  [{processed}/{len(data)}] "
                f"EM: {totals['em_score']/processed:.4f} | "
                f"F1: {totals['f1_score']/processed:.4f} | "
                f"Format: {totals['format_score']/processed:.4f} | "
                f"Acc: {totals['accuracy_score']/processed:.4f} | "
                f"Rel: {relevance} | "
                f"Speed: {throughput:.1f} samp/s"
            )

        n = len(data)
        avg = {k: totals[k] / n for k in totals}
        if relevance_count:
            avg['relevance_score'] = relevance_total / relevance_count
        return results, avg

    def save_results(
        self,
        results: List[Dict],
        output_path: str,
        summary: Dict,
    ) -> None:
        """
        Save per-sample results and summary to disk.

        Args:
            results: List of per-sample result dicts
            output_path: Directory to save results
            summary: Aggregate metrics dict
        """
        os.makedirs(output_path, exist_ok=True)

        results_file = os.path.join(output_path, 'results.jsonl')
        digest = hashlib.sha256()
        with open(results_file, 'wb') as f:
            for r in results:
                line = (json.dumps(r, ensure_ascii=False) + '\n').encode('utf-8')
                f.write(line)
                digest.update(line)
        summary['predictions_sha256'] = digest.hexdigest()
        print(f"Per-sample results saved to: {results_file}")

        summary_file = os.path.join(output_path, 'summary.json')
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Summary saved to: {summary_file}")

    def run(
        self, *, dataset: Optional[str] = None, template_version: Optional[str] = None,
        model: Optional[str] = None, runs: int = 1, output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run evaluation: load data, run vLLM inference, compute metrics, save results.

        Returns:
            Dictionary with evaluation results and aggregate metrics
        """
        self.setup_environment()

        config = self.load_config()

        if runs < 1:
            raise ValueError("runs must be positive")
        if template_version is None:
            template_version = config.get('template_version', 'v1')
        if template_version not in ('v1', 'v2', 'v3', 'v4', 'v5'):
            raise ValueError(
                f"Unsupported template_version '{template_version}'. Must be v1-v5."
            )

        # Dataset
        dataset_path = dataset or config.get('val_dataset', config.get('dataset'))
        if dataset_path in ('hotpotqa', 'musique', '2wiki'):
            dataset_path = f'data/test/{dataset_path}_1000_{template_version}.jsonl'
        if not dataset_path:
            raise ValueError("No dataset specified in config")
        if not os.path.isabs(dataset_path):
            dataset_path = os.path.join(self.project_root, dataset_path)

        # vLLM server settings
        vllm_host = os.environ.get('VLLM_HOST', config.get('vllm_host', 'http://localhost'))
        vllm_port = int(os.environ.get('VLLM_PORT', config.get('vllm_port', 8002)))
        if model is None:
            model = config.get('model')

        # Generation settings
        max_new_tokens = config.get('max_new_tokens', 512)
        temperature = config.get('temperature', 0.0)
        top_p = config.get('top_p', 1.0)
        stop_words = config.get('stop_words', [])

        # Concurrency
        max_workers = int(os.environ.get('MAX_WORKERS', config.get('max_workers', 32)))
        batch_size = int(os.environ.get('BATCH_SIZE', config.get('batch_size', 100)))
        if min(batch_size, max_workers) < 1:
            raise ValueError("batch_size and max_workers must be positive")

        # Output directory
        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]
            output_dir = os.path.join('data', 'results', f"{dataset_name}_{template_version}_{timestamp}")
        output_dir = os.path.join(self.project_root, output_dir)
        if os.path.exists(output_dir):
            raise FileExistsError(f'Choose a new output directory: {output_dir}')
        data = self.load_dataset(dataset_path, template_version)

        print("=" * 60)
        print("CRAFT Evaluation")
        print("=" * 60)
        print(f"Dataset:          {dataset_path}")
        print(f"Evaluation:       {runs} run(s) on {len(data)} samples each")
        print(f"Template version: {template_version}")
        print(f"vLLM server:      {vllm_host}:{vllm_port}")
        print(f"Model:            {model or '(auto-detect)'}")
        print(f"max_new_tokens:   {max_new_tokens}")
        print(f"temperature:      {temperature}")
        print(f"max_workers:      {max_workers}")
        print(f"Output dir:       {output_dir}")
        print("=" * 60)

        # Check server
        if not self.check_server(vllm_host, vllm_port):
            raise RuntimeError(
                f"vLLM server not reachable at {vllm_host}:{vllm_port}\n"
                f"Start the server with MODEL=/path/to/checkpoint PORT={vllm_port} "
                f"./scripts/server/start_craft.sh"
            )

        # Connect
        self.setup_client(vllm_host, vllm_port, model)

        os.makedirs(output_dir, exist_ok=False)
        settings = {
            'model': self.model_name,
            'dataset': dataset_path,
            'dataset_sha256': self.dataset_sha256,
            'stop_words': stop_words,
            'template_version': template_version,
            'num_samples': len(data),
            'num_runs': runs,
            'temperature': temperature,
            'max_new_tokens': max_new_tokens,
            'top_p': top_p,
        }
        if template_version in ('v1', 'v2'):
            settings['num_relevance_samples'] = sum(row.get('supporting_ids') is not None for row in data)
        per_run_scores = []
        for index in range(1, runs + 1):
            print(f'Running inference, pass {index}/{runs}...')
            start_time = time.monotonic()
            results, scores = self.run_inference(
                data=data, temperature=temperature, max_new_tokens=max_new_tokens,
                top_p=top_p, stop_words=stop_words, template_version=template_version,
                max_workers=max_workers, batch_size=batch_size,
            )
            elapsed = time.monotonic() - start_time
            run_summary = {
                **settings, 'run_index': index, 'inference_time_s': elapsed,
                'throughput_samp_per_s': len(data) / elapsed if elapsed > 0 else 0,
                **scores,
            }
            destination = output_dir if runs == 1 else os.path.join(output_dir, f'run_{index:02d}')
            self.save_results(results, destination, run_summary)
            per_run_scores.append(scores)

        if runs == 1:
            return run_summary

        # The benchmark sample stays fixed. Each pass above makes new inference calls.
        means = {metric: fmean(row[metric] for row in per_run_scores) for metric in per_run_scores[0]}
        summary = {**settings, **means}
        with open(os.path.join(output_dir, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Mean over {runs} runs: EM={means['em_score']:.4f} F1={means['f1_score']:.4f}")
        return summary
