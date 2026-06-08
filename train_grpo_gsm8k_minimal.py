#!/usr/bin/env python3
from __future__ import annotations

'''
GRPO example for training on GSM8K with TRL.

This script is intentionally direct:
- it avoids the higher-level `trl/scripts/grpo.py` CLI wrapper
- it uses the built-in `accuracy_reward`, which keeps the reward path simple

Example run:

source ~/.venv-trl/bin/activate
python3 train_grpo_gsm8k_minimal.py

Useful debugger entry points inside TRL:

- trl/trainer/grpo_trainer.py:1818  _generate_and_score_completions
- trl/trainer/grpo_trainer.py:2436  _compute_loss
- trl/trainer/grpo_trainer.py:2354  compute_loss
- trl/trainer/grpo_trainer.py:1046  _get_per_token_logps_and_entropies

Useful reward function entry point:

- trl/rewards/accuracy_rewards.py:27  accuracy_reward

Notes:
- `accuracy_reward` depends on `math_verify`. Install it if missing:
  `uv pip install --python ~/.venv-trl/bin/python math-verify`
'''

import re
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from datasets import Dataset, load_dataset
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from trl.rewards import reasoning_accuracy_reward


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_NUM_EXAMPLES = 2_000


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Example:
    prompt: list[dict[str, str]]
    solution: str


class JsonlMetricsCallback(TrainerCallback):
    def __init__(self, output_dir: str) -> None:
        self.path = Path(output_dir) / "metrics.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        record = {"step": state.global_step, "epoch": state.epoch, **logs}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")


class TimedGRPOTrainer(GRPOTrainer):
    def _record_time(self, name: str, duration: float) -> None:
        if self.model.training:
            self._metrics["train"][f"timing/{name}_seconds"].append(duration)
        else:
            self._metrics["eval"][f"timing/{name}_seconds"].append(duration)

    def _generate(self, prompts: list):
        start = time.perf_counter()
        output = super()._generate(prompts)
        self._record_time("rollout_generate", time.perf_counter() - start)
        return output

    def _generate_and_score_completions(self, inputs):
        start = time.perf_counter()
        output = super()._generate_and_score_completions(inputs)
        self._record_time("rollout_prepare_total", time.perf_counter() - start)
        return output

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        start = time.perf_counter()
        output = super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        self._record_time("compute_loss", time.perf_counter() - start)
        return output

    def training_step(self, model, inputs, num_items_in_batch):
        start = time.perf_counter()
        output = super().training_step(model, inputs, num_items_in_batch)
        self._record_time("training_step_total", time.perf_counter() - start)
        return output


def extract_final_answer(answer: str) -> str:
    """Extract the final numeric/text answer after GSM8K's `####` marker."""
    match = re.search(r"####\s*(.*)", answer)
    if match is None:
        return answer.strip()
    return match.group(1).strip()


def make_prompt(question: str) -> list[dict[str, str]]:
    """Format each math problem as a chat-style prompt for instruct models."""
    system = (
        "Solve the math problem. Show your reasoning inside <think>...</think>. "
        "After </think>, give only the final answer in \\boxed{...}."
    )
    user = (
        f"{question}\n\n"
        "Please respond in the format:\n"
        "<think>your reasoning</think>\n"
        "The final answer is \\boxed{answer}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_dataset(num_examples: int | None = None) -> Dataset:
    """
    Build a GSM8K training dataset. Each row contains:
    - `prompt`: chat messages passed into the model
    - `solution`: ground-truth answer consumed by `accuracy_reward`
    """
    split = "train" if num_examples is None else f"train[:{num_examples}]"
    raw = load_dataset("openai/gsm8k", "main", split=split)

    rows: list[Example] = []
    for item in raw:
        rows.append(
            Example(
                prompt=make_prompt(item["question"]),
                solution=extract_final_answer(item["answer"]),
            )
        )

    return Dataset.from_list([{"prompt": row.prompt, "solution": row.solution} for row in rows])


def main() -> None:
    num_examples = int(os.environ.get("GSM8K_NUM_EXAMPLES", DEFAULT_NUM_EXAMPLES))
    output_dir = os.environ.get("GRPO_OUTPUT_DIR", "grpo-gsm8k-1h")
    use_vllm = env_bool("USE_VLLM", False)
    vllm_mode = os.environ.get("VLLM_MODE", "colocate")
    train_dataset = build_dataset(num_examples=num_examples)

    # These settings train on 2 prompts per generation batch, with 4 rollouts per
    # prompt. Training is micro-batched into 2 rollout rows at a time, then the
    # optimizer steps once after consuming the full 8-row generated batch.

    # In GRPO, `num_generations` is the number of completions sampled per prompt,
    # while `generation_batch_size` is the total number of generated samples in one
    # rollout batch. This batch must be divisible by `num_generations`.
    # Examples:
    # - num_generations=4, generation_batch_size=4 -> 1 prompt, 4 completions
    # - num_generations=4, generation_batch_size=8 -> 2 prompts, 4 completions each
    # - num_generations=2, generation_batch_size=8 -> 4 prompts, 2 completions each
    training_args = GRPOConfig(
        output_dir=output_dir,
        run_name=output_dir,
        learning_rate=env_float("LEARNING_RATE", 1e-6),
        per_device_train_batch_size=env_int("PER_DEVICE_TRAIN_BATCH_SIZE", 2),
        gradient_accumulation_steps=env_int("GRADIENT_ACCUMULATION_STEPS", 4),
        num_train_epochs=1,
        max_completion_length=env_int("MAX_COMPLETION_LENGTH", 256),
        num_generations=env_int("NUM_GENERATIONS", 4),
        generation_batch_size=env_int("GENERATION_BATCH_SIZE", 8),
        logging_steps=env_int("LOGGING_STEPS", 10),
        save_strategy=os.environ.get("SAVE_STRATEGY", "epoch"),
        eval_strategy="no",
        report_to=[],
        bf16=True,
        gradient_checkpointing=True,
        use_vllm=use_vllm,
        vllm_mode=vllm_mode,
        vllm_gpu_memory_utilization=env_float("VLLM_GPU_MEMORY_UTILIZATION", 0.3),
        vllm_enable_sleep_mode=env_bool("VLLM_ENABLE_SLEEP_MODE", False),
        vllm_tensor_parallel_size=env_int("VLLM_TENSOR_PARALLEL_SIZE", 1),
        vllm_max_model_length=env_int("VLLM_MAX_MODEL_LENGTH", 2048),
        vllm_server_host=os.environ.get("VLLM_SERVER_HOST", "0.0.0.0"),
        vllm_server_port=env_int("VLLM_SERVER_PORT", 8000),
        vllm_group_port=env_int("VLLM_GROUP_PORT", 51216),
        vllm_server_timeout=env_float("VLLM_SERVER_TIMEOUT", 240.0),
        vllm_importance_sampling_correction=env_bool("VLLM_IMPORTANCE_SAMPLING_CORRECTION", True),
        vllm_importance_sampling_mode=os.environ.get("VLLM_IMPORTANCE_SAMPLING_MODE", "sequence_mask"),
        vllm_importance_sampling_cap=env_float("VLLM_IMPORTANCE_SAMPLING_CAP", 3.0),
    )

    trainer = TimedGRPOTrainer(
        model=MODEL_NAME,
        reward_funcs=[reasoning_accuracy_reward],
        args=training_args,
        train_dataset=train_dataset,
        callbacks=[JsonlMetricsCallback(output_dir)],
    )

    # A breakpoint here lets you inspect trainer state before the first rollout.
    trainer.train()
    if env_bool("SAVE_MODEL", True):
        trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    main()
