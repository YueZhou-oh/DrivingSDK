#!/usr/bin/env python3
# Exact integer checks reject JSON booleans.
# pylint: disable=unidiomatic-typecheck
"""Validate training artifacts and summarize complete-iteration throughput."""

import argparse
import ast
import json
import math
from pathlib import Path
import re
import statistics
import sys


def read_jsonl(path):
    rows = []
    if path is not None and path.is_file():
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        row = json.loads(line)
                    except ValueError as error:
                        raise ValueError(f"invalid JSON at {path}:{line_number}: {error}") from error
                    if not isinstance(row, dict):
                        raise ValueError(f"expected object at {path}:{line_number}")
                    rows.append(row)
    return rows


def read_log(path):
    """Read the Trainer's printed metric dictionaries from historical logs."""
    rows = []
    if path is not None and path.is_file():
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                # tqdm may prepend a progress bar to the printed dictionary.
                match = re.search(r"(\{.*['\"](?:loss|grad_norm|train_loss)['\"].*\})", line)
                if match is None:
                    continue
                try:
                    row = ast.literal_eval(match.group(1))
                except (ValueError, SyntaxError):
                    # Recognize non-finite bare Python values without eval().
                    normalized = re.sub(r"(?<=[: ,])(?:nan|inf|-inf)(?=[, }])", '"NaN"', match.group(1))
                    try:
                        row = ast.literal_eval(normalized)
                    except (ValueError, SyntaxError):
                        continue
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def finite_number(value, location, *, positive=False):
    if isinstance(value, bool):
        raise ValueError(f"invalid number for {location}: {value!r}")
    try:
        number = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"invalid number for {location}: {value!r}") from error
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"non-finite or invalid number for {location}: {value!r}")
    return number


def summarize(args):
    output_dir = args.output_dir
    state_path = args.trainer_state or (output_dir / "trainer_state.json" if output_dir else None)
    loss_path = args.loss_log or (output_dir / "loss_log.jsonl" if output_dir else None)
    times_path = args.step_times or (output_dir / "step_times.jsonl" if output_dir else None)
    log_path = args.log_path or (output_dir / "train.log" if output_dir else None)
    state = None
    if state_path is not None and state_path.is_file():
        with state_path.open(encoding="utf-8") as handle:
            state = json.load(handle)
        if not isinstance(state, dict):
            raise ValueError(f"trainer state is not an object: {state_path}")
    if args.max_steps is not None:
        if state is None:
            raise ValueError(f"trainer_state.json is required to verify completion: {state_path}")
        if state.get("global_step") != args.max_steps:
            raise ValueError(f"incomplete training: global_step={state.get('global_step')}, expected={args.max_steps}")

    state_history = state.get("log_history", []) if state is not None else []
    loss_rows = read_jsonl(loss_path)
    log_rows = read_log(log_path)
    metric_rows = state_history + loss_rows + log_rows
    losses = []
    grad_norms = []
    for row in metric_rows:
        for key, value in row.items():
            if key in ("loss", "train_loss", "grad_norm", "dynamics_loss_avg", "action_loss_avg"):
                number = finite_number(value, key)
                if key == "loss":
                    losses.append(number)
                elif key == "grad_norm":
                    grad_norms.append(number)
    if not losses:
        raise ValueError("no finite loss records in trainer_state.json, loss_log.jsonl or train.log")
    if args.require_grad_norm and not grad_norms:
        raise ValueError("no grad_norm records; cannot verify gradient finiteness")
    if args.require_timing and not loss_rows:
        raise ValueError(f"missing or empty loss log: {loss_path}")

    timing_rows = read_jsonl(times_path)
    expected_step = 1
    for row in timing_rows:
        step = row.get("step")
        if type(step) is not int or step != expected_step:
            raise ValueError(
                f"step_times must contain consecutive unique steps from 1; expected {expected_step}, got {step!r}"
            )
        expected_step += 1
        finite_number(row.get("iteration_time"), f"iteration_time at step {step}", positive=True)
        batch = row.get("global_batch_size")
        if type(batch) is not int or batch <= 0:
            raise ValueError(f"invalid global_batch_size at step {step}: {batch!r}")
    if args.require_timing:
        if not timing_rows:
            raise ValueError(f"missing or empty complete-iteration timing log: {times_path}")
        if args.max_steps is not None and timing_rows[-1]["step"] != args.max_steps:
            raise ValueError("step_times final step does not match max_steps")
        if state is not None and timing_rows[-1]["step"] != state.get("global_step"):
            raise ValueError("step_times final step does not match trainer_state global_step")

    selected = [row for row in timing_rows if row["step"] > args.warmup_steps][-args.perf_steps :]
    if args.require_timing and len(selected) != args.perf_steps:
        raise ValueError(f"insufficient timing records after warmup: found {len(selected)}, expected {args.perf_steps}")
    global_batch_size = None
    mean_time = None
    throughput = None
    if selected:
        batches = {row["global_batch_size"] for row in selected}
        if len(batches) != 1:
            raise ValueError("global_batch_size changed in the measured timing window")
        global_batch_size = batches.pop()
        mean_time = statistics.fmean(row["iteration_time"] for row in selected)
        throughput = global_batch_size / mean_time
    expected_steps = args.max_steps if args.max_steps is not None else (state.get("max_steps") if state else None)
    status = "historical_log_only"
    if state is not None:
        status = "artifacts_read"
        if type(expected_steps) is int and expected_steps > 0:
            status = "complete" if state.get("global_step") == expected_steps else "incomplete"
    summary = {
        "status": status,
        "global_step": state.get("global_step") if state is not None else None,
        "expected_max_steps": expected_steps,
        "final_loss": losses[-1],
        "final_grad_norm": grad_norms[-1] if grad_norms else None,
        "finite_loss": True,
        "finite_grad_norm": True if grad_norms else None,
        "loss_log_records": len(loss_rows),
        "warmup_steps": args.warmup_steps,
        "requested_perf_steps": args.perf_steps,
        "measured_steps": len(selected),
        "measured_first_step": selected[0]["step"] if selected else None,
        "measured_last_step": selected[-1]["step"] if selected else None,
        "global_batch_size": global_batch_size,
        "mean_iteration_time_seconds": mean_time,
        "samples_per_second": throughput,
        "throughput_unit": "training samples/second (not video frames/second)",
        "timing_source": str(times_path) if timing_rows else None,
        "timing_scope": selected[0].get("timing_scope", "unspecified") if selected else None,
        "timing_note": None
        if timing_rows
        else "No complete-iteration timing: legacy training_step_time is not used for throughput.",
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("output_dir", "trainer_state", "loss_log", "step_times", "log_path", "summary_path"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--max_steps", type=int)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--perf_steps", type=int, default=90)
    parser.add_argument("--require_timing", action="store_true")
    parser.add_argument("--require_grad_norm", action="store_true")
    parser.add_argument(
        "--display_metrics",
        action="store_true",
        help="print Final Loss, Step time (seconds) and FPS (training samples/s) after JSON",
    )
    args = parser.parse_args()
    if not any((args.output_dir, args.trainer_state, args.loss_log, args.log_path)):
        parser.error("provide output_dir, trainer_state, loss_log or log_path")
    if args.warmup_steps < 0 or args.perf_steps <= 0 or (args.max_steps is not None and args.max_steps <= 0):
        parser.error("warmup_steps must be >= 0; perf_steps and max_steps must be > 0")
    try:
        result = summarize(args)
        rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        destination = args.summary_path or (args.output_dir / "summary.json" if args.output_dir else None)
        if destination is not None:
            destination.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        if args.display_metrics:
            print(f"Final Loss: {result['final_loss']}")
            if result["mean_iteration_time_seconds"] is not None:
                print(f"Step time: {result['mean_iteration_time_seconds']:.4f}")
                print(f"FPS: {result['samples_per_second']:.2f} samples/s")
        return 0
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
