# Copyright 2025 the KVCache.AI team, Approaching AI, and the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SFT training and HF generation entry point for the travel project."""

from typing import TYPE_CHECKING, Any, Optional

import torch.distributed as dist
from transformers import EarlyStoppingCallback

from ..extras import logging
from ..extras.misc import is_env_enabled
from ..hparams import get_train_args, read_args
from .callbacks import (
    LogCallback,
    ModuleProfilerCallback,
    PissaConvertCallback,
    ReporterCallback,
    TorchProfilerCallback,
)
from .sft import run_sft
from .trainer_utils import get_swanlab_callback


if TYPE_CHECKING:
    from transformers import TrainerCallback


logger = logging.get_logger(__name__)


def _training_function(config: dict[str, Any]) -> None:
    args = config.get("args")
    callbacks: list[Any] = config.get("callbacks") or []
    model_args, data_args, training_args, finetuning_args, generating_args = get_train_args(args)

    if finetuning_args.stage != "sft":
        raise ValueError(f"Only stage=sft is included in this project runtime, got {finetuning_args.stage!r}.")
    if finetuning_args.use_hyper_parallel or finetuning_args.use_mca or training_args.use_ray:
        raise ValueError("Hyper-parallel, MCA and Ray backends are not included in this project runtime.")
    if model_args.use_v1_kernels:
        raise ValueError("v1 kernel plugins are not included in this project runtime.")

    callbacks.append(LogCallback())
    if finetuning_args.pissa_convert:
        callbacks.append(PissaConvertCallback())
    if finetuning_args.use_swanlab:
        callbacks.append(get_swanlab_callback(finetuning_args))
    if finetuning_args.early_stopping_steps is not None:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=finetuning_args.early_stopping_steps))
    if getattr(training_args, "enable_torch_profiler", False):
        callbacks.append(TorchProfilerCallback(training_args))
    if getattr(training_args, "profile_modules", None):
        callbacks.append(ModuleProfilerCallback(training_args.profile_modules))
    callbacks.append(ReporterCallback(model_args, data_args, finetuning_args, generating_args))

    run_sft(model_args, data_args, training_args, finetuning_args, generating_args, callbacks)

    try:
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception as exc:
        logger.warning(f"Failed to destroy process group: {exc}.")


def run_exp(args: Optional[dict[str, Any]] = None, callbacks: Optional[list["TrainerCallback"]] = None) -> None:
    if any(is_env_enabled(flag) for flag in ("USE_MCA", "USE_RAY", "USE_V1")):
        raise ValueError("This project supports the standard SFT runtime, not MCA, Ray or v1.")
    args = read_args(args)
    if "-h" in args or "--help" in args:
        get_train_args(args)
    _training_function(config={"args": args, "callbacks": callbacks or []})
