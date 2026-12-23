#!/usr/bin/env python3
"""Run the original trainer with synchronized optimizer-step timing."""

import json
import os
from pathlib import Path
import time

# This import must precede Transformers: the original experiment activates the
# Ascend compatibility layer before constructing the trainer and DeepSpeed.
from groot.vla.experiment.experiment import VLAExperiment
from groot.vla.utils.action_args_override_utils import apply_action_overrides

import hydra
import torch
import torch.distributed as dist
from transformers import TrainerCallback


class OptimizerStepTimer(TrainerCallback):
    """Time consecutive optimizer iterations, taking MAX over ranks.

    Start at on_train_begin, then measure consecutive on_step_end boundaries.
    After the first step, each interval includes the preceding step's logging,
    the next batch's preparation, all accumulated microbatches and the optimizer
    update. The first step is normally excluded as warmup. Synchronization makes
    asynchronous device work visible. A barrier followed by device synchronization
    aligns all ranks after timing reduction and rank-0 JSON output, before the
    next timer starts. These timing collectives, output and boundary alignment
    are excluded from the interval. The extra synchronization affects execution
    cadence; throughput describes this synchronized validation run.
    """

    def __init__(self, output_dir):
        self.path = Path(output_dir) / "step_times.jsonl"
        self.started = None

    @staticmethod
    def synchronize():
        if os.environ.get("DREAMZERO_DEVICE_BACKEND", "").lower() == "npu":
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

    def align_boundary(self):
        if dist.is_initialized():
            dist.barrier()
        self.synchronize()

    def on_train_begin(self, args, state, control, **kwargs):
        self.align_boundary()
        self.started = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if self.started is None:
            raise RuntimeError("optimizer step ended without on_train_begin")
        self.synchronize()
        elapsed = time.perf_counter() - self.started
        self.started = None
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if dist.is_initialized():
            if os.environ.get("DREAMZERO_DEVICE_BACKEND", "").lower() == "npu":
                device = f"npu:{torch.npu.current_device()}"
            else:
                device = args.device
            maximum = torch.tensor(elapsed, dtype=torch.float32, device=device)
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
            elapsed = maximum.item()
        if state.is_world_process_zero:
            entry = {
                "step": state.global_step,
                "iteration_time": elapsed,
                "global_batch_size": (args.per_device_train_batch_size * args.gradient_accumulation_steps * world_size),
                "world_size": world_size,
                "time_unit": "seconds",
                "timing_scope": "consecutive_optimizer_iterations_including_data_and_logging",
                "rank_reduction": "max",
            }
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, allow_nan=False) + "\n")
        # Other ranks must not start measuring while rank 0 is still writing.
        # Exclude this alignment and any asynchronous collective completion too.
        self.align_boundary()
        self.started = time.perf_counter()


@hydra.main(config_path=None, config_name="conf", version_base=None)
def main(cfg):
    # Test scripts intentionally cannot be used to save a final 14B checkpoint.
    if str(cfg.save_strategy) != "no" or cfg.save_final_model or cfg.upload_checkpoints:
        raise ValueError("test launcher requires save_strategy=no, save_final_model=false, upload_checkpoints=false")
    if cfg.trainer.enable_profiling or cfg.trainer.enable_prof_callback:
        raise ValueError("test launcher requires both profiling modes disabled")
    if cfg.get("load_from_yaml") is not None:
        raise ValueError("test launcher requires load_from_yaml=null; use --config_path instead")
    if str(cfg.training_args.save_strategy) != "no":
        raise ValueError("test launcher requires training_args.save_strategy=no")
    cfg = apply_action_overrides(cfg)
    experiment = VLAExperiment(cfg)
    args = experiment.trainer.args
    if getattr(args.save_strategy, "value", args.save_strategy) != "no":
        raise ValueError("effective Trainer save_strategy must be no")
    if Path(args.output_dir).resolve() != Path(cfg.output_dir).resolve():
        raise ValueError("effective Trainer output_dir does not match the test output directory")
    experiment.trainer.add_callback(OptimizerStepTimer(cfg.output_dir))
    # The delivered source exports a final model unconditionally in
    # experiment.train(). Run its trainer directly to keep tests checkpoint-free.
    experiment.trainer.train(resume_from_checkpoint=experiment.resume_from_checkpoint)
    experiment.trainer.save_state()
    if os.environ.get("DREAMZERO_DEVICE_BACKEND", "").lower() == "npu":
        gib = 1024**3
        rank = dist.get_rank() if dist.is_initialized() else 0
        print(
            f"Rank {rank} NPU peak memory: "
            f"allocated={torch.npu.max_memory_allocated() / gib:.2f} GiB, "
            f"reserved={torch.npu.max_memory_reserved() / gib:.2f} GiB",
            flush=True,
        )


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter  # Hydra supplies cfg.
