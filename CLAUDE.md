# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**verl** (Volcano Engine Reinforcement Learning for LLMs) is a distributed RL post-training framework for large language models, implementing the HybridFlow paper (EuroSys 2025). It supports PPO, GRPO, DAPO, REINFORCE++, RLOO, PRIME, and many more algorithms. Training backends include FSDP/FSDP2 and Megatron-LM; rollout generation uses vLLM, SGLang, or HF Transformers.

## Common Commands

### Installation
```bash
pip install -e .[test,vllm]    # with vLLM backend
pip install -e .[test,sglang]  # with SGLang backend
pip install --no-deps -e .     # minimal install (CI style)
```

### Linting and Formatting
```bash
pip install pre-commit && pre-commit install
pre-commit run --all-files
pre-commit run --all-files --show-diff-on-failure --color=always ruff
```
Ruff config is in `pyproject.toml`: line-length=120, rules E/F/UP/B/I/G. isort knows `verl` as first-party.

### Running Tests

**CPU tests** (files named `*_on_cpu.py`):
```bash
echo '[pytest]' > pytest.ini && echo 'python_files = *_on_cpu.py' >> pytest.ini
pytest -s -x --asyncio-mode=auto tests/
```

**GPU unit tests** (excludes special/e2e/engine-specific tests):
```bash
pytest -s -x \
  --ignore-glob="*test_special_*.py" --ignore-glob='*on_cpu.py' \
  --ignore-glob="*test_vllm*" --ignore-glob="*_sglang*" --ignore-glob="*_hf_rollout*" \
  --ignore-glob="tests/models/" --ignore-glob='tests/special*' --ignore-glob="tests/experimental" \
  --ignore-glob="tests/workers/reward_model" tests/
```

**Single test file or function**:
```bash
pytest -s tests/test_protocol_on_cpu.py
pytest -s tests/trainer/ppo/test_core_algos_on_cpu.py::test_multi_turn_compute_gae_advantage_return
```

**Distributed tests** (multi-GPU):
```bash
torchrun --nproc-per-node=4 --standalone tests/special_distributed/test_tensor_dict.py
bash tests/special_distributed/run_all.sh
```

**E2E training tests** (multi-GPU):
```bash
bash tests/special_e2e/ppo_trainer/run_function_reward.sh
```

### Building Docs
```bash
cd docs && pip install -r requirements-docs.txt && make clean && make html
```

## Architecture

### Core Data Protocol: `DataProto` (`verl/protocol.py`)
The universal data exchange object between all components. Contains `batch` (TensorDict for tensors like input_ids, logprobs), `non_tensor_batch` (dict of numpy arrays for strings/metadata), and `meta_info` (dict). Supports slicing, concatenation, chunking, padding, and scatter/gather across distributed workers. `DataProtoFuture` enables async execution without materializing data on the driver.

### Single-Controller Framework (`verl/single_controller/`)
Ray-based distributed execution backbone. One driver process orchestrates multiple worker groups:
- `Worker` base class tracks TP/DP/PP/CP rank info
- `@register` decorator with `Dispatch` enum controls data distribution across ranks (e.g., `DP_COMPUTE_PROTO` splits DataProto across data-parallel ranks)
- `RayWorkerGroup` manages Ray actors; `RayResourcePool` manages GPU allocations
- `create_colocated_worker_cls` fuses multiple worker roles into a single Ray actor for GPU sharing (the "hybrid engine")

### Training Pipeline (`verl/trainer/`)
- **Entry point**: `verl/trainer/main_ppo.py` — Hydra-decorated `main()` → `run_ppo(config)` → Ray init → `TaskRunner` → `RayPPOTrainer.fit()`
- **Config**: Hydra YAML configs in `verl/trainer/config/` compose sub-configs for actor, critic, rollout, reward_model, algorithm, data, trainer. Typed dataclasses in `verl/trainer/config/algorithm.py` and `verl/workers/config/`.
- **Training loop** (`verl/trainer/ppo/ray_trainer.py`): generate_sequences → compute_reward → compute_log_prob → compute_ref_log → compute_values → compute_advantage → update_critic → update_actor
- **Core algorithms** (`verl/trainer/ppo/core_algos.py`): Advantage estimators (GAE, GRPO, REINFORCE++, REMAX, DAPO, RLOO) and policy losses, extensible via `register_adv_est` / `register_policy_loss`

### Workers (`verl/workers/`)
- **FSDP workers** (`fsdp_workers.py`): `AsyncActorRolloutRefWorker`, `CriticWorker`, `RewardModelWorker`
- **Megatron workers** (`megatron_workers.py`): Same roles with Megatron-LM backend
- **Engine workers** (`engine_workers.py`): Newer modular workers using pluggable `BaseEngine` implementations
- **Rollout backends** (`rollout/`): vLLM, SGLang, HF, naive — each implements `BaseRollout`
- **Reward** (`reward_manager/`, `reward_model/`): Rule-based reward functions and neural reward models
- **Sharding Manager** (`sharding_manager/`): Reshards model weights between FSDP training format and inference engine format

### Models (`verl/models/`)
- `transformers/` — HuggingFace model patches (llama, qwen2, qwen2_vl, qwen3_vl, glm4v, etc.)
- `llama/megatron/`, `qwen2/megatron/` — Full Megatron-LM model implementations
- `mcore/` — Megatron-Core integration with HF-to-Megatron weight conversion
- `registry.py` — Model and weight-loader registries for extensibility

### Utilities (`verl/utils/`)
Key modules: `dataset/` (RL/SFT/RM datasets), `checkpoint/` (save/load), `reward_score/` (rule-based rewards for gsm8k, math, QA), `fsdp_utils.py`, `megatron_utils.py`, `seqlen_balancing.py` (balance seq lengths across DP ranks), `tracking.py` (wandb/tensorboard).

### Extension Points
- `examples/` — Training scripts for various RL algorithms (grpo, ppo, rloo, remax, reinforce++, sft, etc.)
- `recipe/` — Community algorithm recipes (dapo, r1, prime, entropy, fully_async_policy, etc.)
- `verl/experimental/` — Experimental features (agent_loop, dynamic_dataset, reward_loop)

## Test Organization
- `*_on_cpu.py` — CPU-only tests, no GPU required
- `test_special_*.py` / `tests/special_distributed/` — Multi-GPU distributed tests (use `torchrun`)
- `tests/special_e2e/` — End-to-end training tests (shell scripts, multi-GPU)
- `tests/special_sanity/` — Lightweight sanity checks (imports, licenses, structure)
- No shared `conftest.py`; fixtures are defined inline per test file

## PR Conventions
Title format: `[{modules}] {type}: {description}` where modules are from: `fsdp`, `megatron`, `sglang`, `vllm`, `rollout`, `trainer`, `ci`, `training_utils`, `recipe`, `hardware`, `deployment`, `ray`, `worker`, `single_controller`, `misc`, `perf`, `model`, `algo`, `env`, `tool`, `ckpt`, `doc`, `data`, `cfg`, `reward`. Type is `feat`, `fix`, `refactor`, `chore`, or `test`. Prefix with `[BREAKING]` for API-breaking changes.

## Pre-commit Hooks
Ruff (lint + format), mypy, auto-generate trainer config YAML (`scripts/generate_trainer_config.sh`), docstring coverage check, license header check, compileall syntax check.
