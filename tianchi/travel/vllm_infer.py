from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import fire
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def vllm_infer(
    model_name_or_path: str,
    adapter_name_or_path: str | None = None,
    dataset: str = "alpaca_en_demo",
    dataset_dir: str = "data",
    template: str = "default",
    cutoff_len: int = 2048,
    max_samples: int | None = None,
    vllm_config: str = "{}",
    save_name: str = "generated_predictions.jsonl",
    save_names: str | None = None,
    num_samples: int = 1,
    matrix_save_name: str | None = None,
    guided_json_file: str | None = None,
    temperature: float = 0.95,
    top_p: float = 0.7,
    top_k: int = 50,
    max_new_tokens: int = 1024,
    repetition_penalty: float = 1.0,
    skip_special_tokens: bool = True,
    default_system: str | None = None,
    enable_thinking: bool | None = None,
    seed: int | None = None,
    pipeline_parallel_size: int = 1,
    batch_size: int = 1024,
    infer_dtype: str = "auto",
    gpu_memory_utilization: float = 0.5,
):
    """Run vLLM inference on LLaMAFactory-style JSONL datasets without importing LLaMAFactory.

    This intentionally avoids `llamafactory.*` imports so it can run in newer vLLM
    environments whose Transformers version is outside LLaMAFactory's pinned range.
    It reads `dataset_info.json`, formats `system + instruction + input` with the
    Hugging Face chat template, and writes rows compatible with existing merge tools:
    {"prompt": ..., "predict": ..., "label": ...}.
    """
    if matrix_save_name is not None:
        raise ValueError("matrix_save_name is not supported by this standalone vLLM infer script.")

    if enable_thinking is None:
        enable_thinking = "nothink" not in template.lower()

    # When thinking is disabled we must NOT rely on the HF chat template, because
    # several Qwen chat templates still inject a `<think>` block (or an empty
    # `<think></think>`) on the assistant turn. The v2 LoRA was trained with the
    # LLaMAFactory `qwen3_5_nothink` template, whose assistant turn is the raw JSON
    # with no think block at all. To keep train/infer prompts identical we build the
    # ChatML prompt manually and end it with `<|im_start|>assistant\n`.
    force_nothink = (not enable_thinking) or ("nothink" in template.lower())

    if adapter_name_or_path:
        adapter_name_or_path = _prepare_lora_adapter(adapter_name_or_path)

    records = _load_dataset_records(dataset_dir, dataset)
    if max_samples is not None:
        records = records[:max_samples]
    if not records:
        raise ValueError(f"dataset is empty: dataset={dataset!r}, dataset_dir={dataset_dir!r}")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, use_fast=True)
    prompts = [_format_prompt(tokenizer, row, default_system, enable_thinking, force_nothink) for row in records]
    labels = [str(row.get("output", "")) for row in records]

    engine_args = {
        "model": model_name_or_path,
        "trust_remote_code": True,
        "dtype": infer_dtype,
        "max_model_len": cutoff_len + max_new_tokens,
        "tensor_parallel_size": _tensor_parallel_size(pipeline_parallel_size),
        "pipeline_parallel_size": pipeline_parallel_size,
        "disable_log_stats": True,
        "enable_lora": bool(adapter_name_or_path),
        "gpu_memory_utilization": gpu_memory_utilization,
    }
    if adapter_name_or_path:
        engine_args["max_lora_rank"] = _adapter_lora_rank(adapter_name_or_path)
    engine_args.update(_parse_vllm_config(vllm_config))

    start = time.time()
    try:
        llm = LLM(**engine_args)
    except Exception as exc:
        if "Engine core initialization failed" in str(exc) or "Permission denied" in str(exc):
            print(
                "vLLM failed during engine initialization. If the root cause mentions "
                "torch/_inductor PermissionError, rerun with "
                "--vllm_config '{\"enforce_eager\":true,\"compilation_config\":{\"mode\":0}}' "
                "or fix read permission under the vLLM Python environment."
            )
        raise
    n = max(1, int(num_samples))
    output_paths = _resolve_output_paths(save_name, save_names, n)
    sampling_kwargs = dict(
        n=n,
        repetition_penalty=repetition_penalty,
        temperature=temperature,
        top_p=top_p if top_p and top_p > 0 else 1.0,
        top_k=top_k if top_k and top_k > 0 else -1,
        stop_token_ids=_stop_token_ids(tokenizer),
        max_tokens=max_new_tokens,
        skip_special_tokens=skip_special_tokens,
        seed=seed,
    )
    guided = _build_guided_decoding(guided_json_file)
    if guided is not None:
        sampling_kwargs["guided_decoding"] = guided
    sampling_params = SamplingParams(**sampling_kwargs)
    lora_request = LoRARequest("default", 1, adapter_name_or_path) if adapter_name_or_path else None

    # sample_predictions[j] is the j-th sample's prediction for every prompt, so
    # each sample becomes one output file compatible with the existing merge/vote
    # tools (which read multiple prediction files as independent votes).
    sample_predictions: list[list[str]] = [[] for _ in range(n)]
    for start_idx in tqdm(range(0, len(prompts), batch_size), desc="vLLM inference"):
        batch_prompts = prompts[start_idx : start_idx + batch_size]
        results = llm.generate(batch_prompts, sampling_params, lora_request=lora_request)
        for result in results:
            outs = result.outputs
            for j in range(n):
                sample_predictions[j].append(outs[j].text if j < len(outs) else "")

    for path_str, predictions in zip(output_paths, sample_predictions, strict=True):
        output_path = Path(path_str)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for prompt, prediction, label in zip(prompts, predictions, labels, strict=True):
                f.write(
                    json.dumps(
                        {"prompt": prompt, "predict": prediction, "label": label},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    total = sum(len(p) for p in sample_predictions)
    elapsed = time.time() - start
    print("*" * 70)
    print(f"{total} results ({n} sample(s) x {len(prompts)} prompts) saved to {len(output_paths)} file(s):")
    for path_str in output_paths:
        print(f"  {path_str}")
    print(f"elapsed={elapsed:.2f}s samples_per_second={total / elapsed if elapsed > 0 else 0:.3f}")
    print("*" * 70)


def _load_dataset_records(dataset_dir: str | Path, dataset_name: str) -> list[dict[str, Any]]:
    root = Path(dataset_dir)
    dataset_info_path = root / "dataset_info.json"
    if dataset_info_path.exists():
        with dataset_info_path.open("r", encoding="utf-8") as f:
            dataset_info = json.load(f)
        if dataset_name not in dataset_info:
            raise KeyError(f"dataset {dataset_name!r} not found in {dataset_info_path}")
        file_name = dataset_info[dataset_name]["file_name"]
        data_path = root / file_name
    else:
        data_path = root / f"{dataset_name}.jsonl"

    rows: list[dict[str, Any]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _format_prompt(
    tokenizer: Any,
    row: dict[str, Any],
    default_system: str | None,
    enable_thinking: bool,
    force_nothink: bool = False,
) -> str:
    system = str(row.get("system") or default_system or "").strip()
    instruction = str(row.get("instruction") or "").strip()
    input_text = str(row.get("input") or "").strip()
    user = instruction if not input_text else f"{instruction}\n\n{input_text}"

    # No-think path: build a plain ChatML prompt that ends with the assistant header
    # and NOTHING else, exactly matching the LLaMAFactory `qwen3_5_nothink` training
    # template. This avoids any `<think>` injection from the HF chat template.
    if force_nothink:
        parts = []
        if system:
            parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{user}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    if system:
        return f"{system}\n\nUser: {user}\nAssistant:"
    return f"User: {user}\nAssistant:"


def _resolve_output_paths(save_name: str, save_names: Any, n: int) -> list[str]:
    """Resolve one output path per sample.

    Priority: explicit ``save_names`` (comma string or list, must match ``n``) >
    single ``save_name`` when ``n == 1`` > derived ``<stem>.sampleK<suffix>``.
    """
    if save_names:
        if isinstance(save_names, (list, tuple)):
            paths = [str(p).strip() for p in save_names if str(p).strip()]
        else:
            paths = [p.strip() for p in str(save_names).split(",") if p.strip()]
        if len(paths) != n:
            raise ValueError(f"save_names has {len(paths)} paths but num_samples={n}")
        return paths
    if n == 1:
        return [save_name]
    base = Path(save_name)
    return [str(base.with_name(f"{base.stem}.sample{k + 1}{base.suffix}")) for k in range(n)]


def _build_guided_decoding(guided_json_file: str | None) -> Any:
    """Build a structural JSON guided-decoding param from a schema file.

    Returns None when no schema is requested or when the installed vLLM does not
    expose GuidedDecodingParams (graceful degradation to unconstrained decoding).
    """
    if not guided_json_file:
        return None
    schema_path = Path(guided_json_file)
    if not schema_path.exists():
        print(f"WARNING: guided_json_file not found, decoding unconstrained: {schema_path}")
        return None
    try:
        from vllm.sampling_params import GuidedDecodingParams
    except Exception:
        print(
            "WARNING: this vLLM build has no GuidedDecodingParams; "
            "decoding unconstrained (structural schema ignored)."
        )
        return None
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    print(f"==> Structural guided decoding enabled from schema: {schema_path}")
    return GuidedDecodingParams(json=schema)


def _parse_vllm_config(value: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    text = str(value or "{}").strip()
    if not text:
        return {}
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("vllm_config must be a JSON object")
    return parsed


def _adapter_lora_rank(adapter_path: str | Path) -> int:
    config_path = Path(adapter_path) / "adapter_config.json"
    if not config_path.exists():
        return 64
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    return max(1, int(config.get("r", 64)))


def _prepare_lora_adapter(adapter_name_or_path: str) -> str:
    root = Path(adapter_name_or_path)
    if not root.exists():
        raise FileNotFoundError(f"LoRA adapter path does not exist: {root}")

    checked: list[str] = []
    for adapter_dir in _adapter_candidates(root):
        checked.append(str(adapter_dir))
        if not (adapter_dir / "adapter_config.json").exists():
            continue
        if (adapter_dir / "adapter_model.safetensors").exists():
            return str(adapter_dir)
        if (adapter_dir / "adapter_model.bin").exists():
            _convert_adapter_bin_to_safetensors(adapter_dir)
            return str(adapter_dir)

    raise FileNotFoundError(
        "No usable LoRA adapter found for vLLM. Expected adapter_config.json plus "
        "adapter_model.safetensors or adapter_model.bin under one of: "
        + ", ".join(checked)
    )


def _adapter_candidates(root: Path) -> list[Path]:
    candidates = [root]
    checkpoints = [p for p in root.glob("checkpoint-*") if p.is_dir()]
    checkpoints.sort(key=_checkpoint_step, reverse=True)
    candidates.extend(checkpoints)
    return candidates


def _checkpoint_step(path: Path) -> int:
    matches = re.findall(r"\d+", path.name)
    return int(matches[-1]) if matches else -1


def _convert_adapter_bin_to_safetensors(adapter_dir: Path) -> None:
    bin_path = adapter_dir / "adapter_model.bin"
    safetensors_path = adapter_dir / "adapter_model.safetensors"
    if safetensors_path.exists():
        return

    print(f"Converting LoRA adapter for vLLM: {bin_path} -> {safetensors_path}")
    import torch
    from safetensors.torch import save_file

    state = torch.load(bin_path, map_location="cpu")
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected adapter checkpoint format: {bin_path}")

    tensors = {}
    for name, value in state.items():
        if not hasattr(value, "detach"):
            raise TypeError(f"Adapter checkpoint contains non-tensor value at key {name!r}: {bin_path}")
        tensors[name] = value.detach().cpu().contiguous()

    save_file(tensors, str(safetensors_path), metadata={"format": "pt"})


def _tensor_parallel_size(pipeline_parallel_size: int) -> int:
    try:
        import torch

        count = torch.cuda.device_count()
    except Exception:
        count = 1
    return max(1, count // max(1, pipeline_parallel_size))


def _stop_token_ids(tokenizer: Any) -> list[int]:
    ids: list[int] = []
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids.append(int(tokenizer.eos_token_id))
    for token in ("<|im_end|>", "<|endoftext|>"):
        try:
            token_id = tokenizer.convert_tokens_to_ids(token)
        except Exception:
            continue
        if isinstance(token_id, int) and token_id >= 0 and token_id not in ids:
            ids.append(token_id)
    return ids


if __name__ == "__main__":
    fire.Fire(vllm_infer)
