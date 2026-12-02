from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Task1 v3 GRPO after SFT format learning.")
    parser.add_argument("--config", default="configs/qwen3.5-9b_task1_v3_grpo.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    from datasets import load_dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from task1_v3_reward import batch_reward

    model_name_or_path = cfg["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=cfg.get("trust_remote_code", True))
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=cfg.get("trust_remote_code", True),
        torch_dtype=cfg.get("torch_dtype", "auto"),
        device_map=cfg.get("device_map", "auto"),
    )

    adapter_name_or_path = cfg.get("adapter_name_or_path")
    peft_config = None
    if adapter_name_or_path:
        model = PeftModel.from_pretrained(model, adapter_name_or_path, is_trainable=True)
    elif cfg.get("use_lora", True):
        peft_config = LoraConfig(
            r=int(cfg.get("lora_rank", 16)),
            lora_alpha=int(cfg.get("lora_alpha", 32)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            target_modules=cfg.get("lora_target", "all-linear"),
            task_type="CAUSAL_LM",
        )

    dataset = load_dataset("json", data_files=str(cfg["train_file"]), split="train")
    eval_dataset = None
    if cfg.get("eval_file"):
        eval_dataset = load_dataset("json", data_files=str(cfg["eval_file"]), split="train")
    if cfg.get("apply_chat_template", True):
        dataset = format_no_think_prompts(dataset, tokenizer)
        if eval_dataset is not None:
            eval_dataset = format_no_think_prompts(eval_dataset, tokenizer)

    training_args = GRPOConfig(
        output_dir=cfg.get("output_dir", "outputs/qwen3.5-9b_lora_task1_v3_grpo"),
        learning_rate=float(cfg.get("learning_rate", 1.0e-6)),
        beta=float(cfg.get("beta", 0.02)),
        num_generations=int(cfg.get("num_generations", 4)),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 4)),
        max_prompt_length=int(cfg.get("max_prompt_length", 4096)),
        max_completion_length=int(cfg.get("max_completion_length", 1024)),
        max_steps=int(cfg.get("max_steps", 300)),
        save_steps=int(cfg.get("save_steps", 50)),
        logging_steps=int(cfg.get("logging_steps", 5)),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.05)),
        bf16=bool(cfg.get("bf16", True)),
        report_to=cfg.get("report_to", "none"),
        remove_unused_columns=False,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=batch_reward,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(cfg.get("output_dir", "outputs/qwen3.5-9b_lora_task1_v3_grpo"))


def load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required for train_task1_v3_grpo.py") from exc
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_no_think_prompts(dataset: Any, tokenizer: Any) -> Any:
    def convert(row: dict[str, Any]) -> dict[str, str]:
        user_content = f"{row.get('instruction', '')}\n\n{row.get('input', '')}".strip()
        messages = [
            {"role": "system", "content": row.get("system", "")},
            {"role": "user", "content": user_content},
        ]
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return {"prompt": prompt}

    return dataset.map(convert)


if __name__ == "__main__":
    main()
