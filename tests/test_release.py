"""Regression coverage for the public multi-sample entry point and data builder."""

import ast
import contextlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def load_function(self, path, name, namespace):
        tree = ast.parse((ROOT / path).read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
        return namespace[name]

    def training_entry(self, stage="sft", **overrides):
        model = SimpleNamespace(use_v1_kernels=None)
        training = SimpleNamespace(use_ray=False)
        fine = SimpleNamespace(stage=stage, use_hyper_parallel=False, use_mca=False,
                               pissa_convert=False, use_swanlab=False, early_stopping_steps=None)
        for name, value in overrides.items():
            setattr(fine, name, value)
        args = (model, object(), training, fine, object())
        namespace = {"Any": object, "get_train_args": lambda _: args,
                     "dist": SimpleNamespace(is_initialized=lambda: False), "run_sft": Mock(),
                     "LogCallback": Mock(), "ReporterCallback": Mock()}
        function = self.load_function("src/llamafactory/train/tuner.py", "_training_function", namespace)
        return function, namespace, args

    def test_sft_entry_preserves_training_and_prediction_arguments(self):
        function, namespace, args = self.training_entry()
        function({"args": {"do_predict": True}, "callbacks": []})
        passed = namespace["run_sft"].call_args.args
        self.assertEqual(passed[:5], args)
        self.assertEqual(len(passed[5]), 2)  # Training logging and reporting remain attached.

    def test_removed_training_stages_and_backends_fail_explicitly(self):
        for stage in ["pt", "rm", "ppo", "dpo", "kto"]:
            with self.subTest(stage=stage):
                function, namespace, _ = self.training_entry(stage)
                with self.assertRaisesRegex(ValueError, "Only stage=sft"):
                    function({"args": {}, "callbacks": []})
                namespace["run_sft"].assert_not_called()
        for flag in ["use_hyper_parallel", "use_mca"]:
            with self.subTest(flag=flag):
                function, namespace, _ = self.training_entry(**{flag: True})
                with self.assertRaisesRegex(ValueError, "backends are not included"):
                    function({"args": {}, "callbacks": []})
                namespace["run_sft"].assert_not_called()

    def test_generation_keeps_unsupervised_processor_for_task2_prediction(self):
        from typing import Literal, Optional

        namespace = {"Literal": Literal, "Optional": Optional,
                     "PackedSupervisedDatasetProcessor": lambda **kw: "packed",
                     "SupervisedDatasetProcessor": lambda **kw: "supervised",
                     "UnsupervisedDatasetProcessor": lambda **kw: "generation"}
        function = self.load_function("src/llamafactory/data/loader.py", "_get_dataset_processor", namespace)
        data = SimpleNamespace(packing=False, neat_packing=False)
        self.assertEqual(function(data, "sft", None, None, None), "supervised")
        self.assertEqual(function(data, "sft", None, None, None, do_generate=True), "generation")
        data.packing = True
        self.assertEqual(function(data, "sft", None, None, None), "packed")
        with self.assertRaisesRegex(ValueError, "Only stage=sft"):
            function(data, "pt", None, None, None)

    def test_removed_mca_backend_does_not_enter_argument_parsing(self):
        namespace = {"Any": object, "_TRAIN_CLS": tuple,
                     "is_env_enabled": lambda name: name == "USE_MCA",
                     "_parse_train_args": Mock()}
        function = self.load_function("src/llamafactory/hparams/parser.py", "get_train_args", namespace)
        with self.assertRaisesRegex(ValueError, "MCA backend is not included"):
            function({})
        namespace["_parse_train_args"].assert_not_called()

    def test_root_entry_writes_one_aligned_file_per_sample(self):
        captured = []
        tokenizer = SimpleNamespace(eos_token_id=0, convert_tokens_to_ids=lambda _: 1)

        class Engine:
            def __init__(self, **kwargs):
                pass

            def generate(self, prompts, params, **kwargs):
                return [SimpleNamespace(outputs=[SimpleNamespace(text=f"prediction-{j}")
                        for j in range(params.n)]) for _ in prompts]

        modules = {
            "fire": SimpleNamespace(Fire=captured.append),
            "tqdm": SimpleNamespace(tqdm=lambda seq, **kw: seq),
            "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *a, **kw: tokenizer)),
            "vllm": SimpleNamespace(LLM=Engine, SamplingParams=SimpleNamespace),
            "vllm.lora.request": SimpleNamespace(LoRARequest=SimpleNamespace),
        }
        with patch.dict(sys.modules, modules):
            runpy.run_path(str(ROOT / "scripts/vllm_infer.py"), run_name="__main__")
            infer, = captured
            with tempfile.TemporaryDirectory() as temp:
                base = Path(temp)
                rows = [{"instruction": "Extract", "input": f"synthetic-{i}", "output": f"gold-{i}"}
                        for i in range(2)]
                (base / "toy.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                paths = [str(base / f"sample-{i}.jsonl") for i in range(3)]
                with patch.dict(infer.__globals__, {"_tensor_parallel_size": lambda _: 1}):
                    with contextlib.redirect_stdout(io.StringIO()):
                        infer(model_name_or_path="stub", dataset="toy", dataset_dir=temp,
                              template="qwen3_5_nothink", num_samples=3, save_names=paths)
                for j, path in enumerate(paths):
                    output = [json.loads(line) for line in Path(path).read_text().splitlines()]
                    self.assertEqual([r["predict"] for r in output], [f"prediction-{j}"] * 2)
                    self.assertEqual([r["label"] for r in output], ["gold-0", "gold-1"])
                    self.assertTrue(all(r["prompt"].endswith("<|im_start|>assistant\n") for r in output))

    def test_synthetic_training_data_can_be_built_without_private_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            train = base / "train.jsonl"
            train.write_text(json.dumps({"id": "synthetic_1", "passage": "示例古城内有示例古桥。",
                "entities": ["示例古城", "示例古桥"], "relations": [
                    {"subject": "示例古桥", "description": "位于", "object": "示例古城"}]},
                ensure_ascii=False) + "\n")
            result = subprocess.run([sys.executable,
                str(ROOT / "tianchi/travel/test_b/src/build_task1_v6_entity_sft.py"),
                "--train_file", str(train), "--output_dir", str(base / "data"), "--train_on_all"],
                cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            registry = json.loads((base / "data/dataset_info.json").read_text())
            data = base / "data" / registry["travel_task1_v6_entity_sft_train"]["file_name"]
            samples = [json.loads(line) for line in data.read_text().splitlines()]
            self.assertGreater(len(samples), 0)
            self.assertTrue(all("instruction" in r and "output" in r for r in samples))


if __name__ == "__main__":
    unittest.main()
