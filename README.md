# NER-CCKS-26

[中文说明](README_zh.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Paper scaffold](paper/README.md)

For the extracted method and recorded metrics, see [Core algorithm](docs/CORE_ALGORITHM.md) and [Metric records](docs/METRICS.md).

Generative entity, relation, and multimodal attribute extraction for tourism knowledge graph construction. This repository contains the system reported by the author as receiving a **third prize at CCKS 2026**. The official award reference will be added when available.

The system combines four serialization views of joint entity/relation extraction, a separate relation-description expert, and type-specific multimodal LoRA adapters. It uses a bundled LLaMA-Factory runtime, with standalone vLLM inference for Task1.

The bundled runtime is scoped to SFT training and HF generation/prediction. Supported CLI commands are `train`, `env`, `version` and `help`. Unused upstream serving/UI, v1 and non-SFT training backends have been removed. Project data, documents and media remain intact; see the [cleanup record](docs/UPSTREAM_CLEANUP.md).

## System

| Component | Implementation |
| --- | --- |
| Task1 joint extractor | LoRA SFT; local configs identify the base as Qwen3.6-27B |
| Serialization views | Standard JSON, triple arrays, subject groups, object groups |
| Relation expert | Qwen3-32B LoRA; candidate entity-pair verification and description generation |
| Task1 fusion | Four views × 7 samples; 5 expert samples; voting and endpoint constraints |
| Task2 | Multimodal base LoRA followed by architectural_spot, artifacts and landscape experts |
| Task2 fusion | 10 samples per type, vocabulary normalization and type-specific voting |

Model names reflect the supplied experiment configuration. Exact model repositories, revisions and final adapter artifacts still need to be recorded. No model weights are included.

## Results and release status

| Record | Value | Evidence |
| --- | --- | --- |
| B leaderboard composite score | 0.4946 | Recorded in the original project README; official record pending |
| A leaderboard historical composite score | 0.4861 | Historical README record; a different test split |
| Training data | 200 records: 100 Task1 + 100 Task2 | Counted from local data |
| B test submission | 402 records: 200 Task1 + 202 Task2 | Local package/schema check passed |

The composite score is **not NER F1**. The documented weighting is `Task1 = 0.6 * entity_F1 + 0.4 * relation_F1`, then `overall = 0.6 * Task1 + 0.4 * Task2`; the final manuscript must cite the official task definition.

This is a **source-code release**. Competition data, generated SFT datasets, images, historical predictions and adapters remain outside Git. Full GPU retraining has not been verified for this release. Training-set backtests are diagnostic results, not held-out evaluation. Historical Task2 postprocessing cannot currently reproduce the saved competition output exactly; see [the reproduction boundaries](docs/REPRODUCIBILITY.md).

## Setup

Run training and inference on Linux with CUDA. The historical setup used NVIDIA A800 80 GB GPUs; scripts select one GPU by default. Use separate training and vLLM environments because the supplied dependency files pin different Torch/Transformers versions.

```bash
uv venv --python 3.11 .venv-train
source .venv-train/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install packaging ninja
uv pip install -r tianchi/travel/requirements_train.txt --no-build-isolation
uv pip install -e . --no-deps
deactivate

uv venv --python 3.12 .venv-infer
source .venv-infer/bin/activate
uv pip install -r tianchi/travel/requirements_infer.txt
deactivate
```

These are the supplied experiment pins, not a freshly validated GPU installation. The supplied vLLM wheel targets Linux x86_64. FlashAttention requires a compatible CUDA compiler/toolchain. Record the resolved environment and actual model revisions.

Copy `.env.example` to `.env`, edit model paths and optional environment activation paths, then run `source .env`. Training scripts require explicit model paths and no longer default to the author's filesystem.

## Prepare inputs

Obtain inputs through the competition organizers and place them locally:

```text
tianchi/travel/train.jsonl
tianchi/travel/test_b.jsonl
tianchi/travel/data/task2_label_vocab.json
tianchi/travel/data/media_cache/
```

Supply the original label vocabulary locally. Generate training-only feature groups with:

```bash
python tianchi/travel/src/build_task2_feature_groups.py
```

See [data instructions](tianchi/travel/data/README.md). No raw dataset download URL is supplied by this repository.

## Train and predict

From the repository root, after configuring `.env` and preparing inputs:

```bash
source .env
source .venv-train/bin/activate
DOWNLOAD_MEDIA=0 bash tianchi/travel/test_b/run_train_all_full_lora.sh
deactivate

source .venv-infer/bin/activate
STAGE1_SAMPLES=7 REL_SAMPLES=5 REL_TEMPERATURE=0.3 \
  RELATION_VOTE_THRESHOLD=2 RESTRICT_DECODE=1 \
  bash tianchi/travel/test_b/run_one_click_task1_mve_beam.sh
deactivate

source .venv-train/bin/activate
DOWNLOAD_MEDIA=0 bash tianchi/travel/test_b/run_infer_task2_full_lora.sh
```

`RESTRICT_DECODE=1` requests structural guidance. The supplied inference code warns and falls back to unconstrained generation if the installed vLLM lacks its guided-decoding API; record that behavior in experiments.

Fresh outputs and historical competition submissions are different artifacts. Use [the pipeline instructions](tianchi/travel/test_b/README.md) to merge fresh predictions. The historical cached-rebuild command additionally requires the private prediction cache and saved Task2 final output.

## Source checks and paper

```bash
python3 scripts/check_release.py
python3 -m unittest discover -s tests -p test_release.py
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The English manuscript scaffold uses the official ACL style in `preprint` mode. Author details, official result citations and missing experiments are marked; it is not an arXiv submission-ready paper.

## Layout and attribution

```text
src/llamafactory/        Bundled upstream training runtime
scripts/vllm_infer.py    Entry for the task's multi-sample inference
tianchi/travel/src/      Shared schemas, evaluation and postprocessing
tianchi/travel/test_b/   Active scripts and configuration templates
docs/                   Reproduction boundaries and experiment plan
paper/                  ACL preprint sources and checked scaffold PDF
```

Source code is distributed under [Apache-2.0](LICENSE), with attribution in [NOTICE](NOTICE). ACL files retain their original terms. This repository is derived from [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory); framework code is not claimed as a new contribution. Dataset and model licenses are separate. See [CITATION.cff](CITATION.cff) for software citation metadata; no paper identifier is assigned yet.
