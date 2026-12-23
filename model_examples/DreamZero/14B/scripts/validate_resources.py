#!/usr/bin/env python3
# Exact integer checks reject JSON booleans.
# pylint: disable=unidiomatic-typecheck
"""Validate local resources without loading the model."""

import argparse
import json
from pathlib import Path
import sys


def nonempty_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"missing or empty file: {path}")


def validate_dataset(root):
    for name in (
        "info.json",
        "stats.json",
        "modality.json",
        "episodes.jsonl",
        "tasks.jsonl",
        "relative_stats_dreamzero.json",
    ):
        nonempty_file(root / "meta" / name)
    if next(root.glob("data/**/*.parquet"), None) is None:
        raise ValueError(f"no LeRobot data/**/*.parquet in {root}")
    if next(root.glob("videos/**/*.mp4"), None) is None:
        raise ValueError(f"no LeRobot videos/**/*.mp4 in {root}")


def validate_model(root):
    for name in (
        "models_t5_umt5-xxl-enc-bf16.pth",
        "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        "Wan2.1_VAE.pth",
    ):
        nonempty_file(root / name)
    index_path = root / "diffusion_pytorch_model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open(encoding="utf-8") as handle:
            index = json.load(handle)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"empty or invalid weight_map in {index_path}")
        shards = set(weight_map.values())
        for shard in shards:
            if not isinstance(shard, str) or not shard:
                raise ValueError(f"invalid shard name in {index_path}: {shard!r}")
            nonempty_file(root / shard)
        return len(shards)
    nonempty_file(root / "diffusion_pytorch_model.safetensors")
    return 1


def validate_tokenizer(root):
    nonempty_file(root / "tokenizer_config.json")
    if not any(
        (root / name).is_file() and (root / name).stat().st_size > 0 for name in ("tokenizer.json", "spiece.model")
    ):
        raise ValueError(f"missing tokenizer.json or spiece.model in {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deepspeed_config", type=Path, required=True)
    parser.add_argument("--stage_only", action="store_true")
    for name in ("dataset_path", "model_path", "tokenizer_path"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    try:
        with args.deepspeed_config.open(encoding="utf-8") as handle:
            config = json.load(handle)
        stage = config.get("zero_optimization", {}).get("stage")
        if type(stage) is not int or stage not in (0, 1, 2, 3):
            raise ValueError(f"invalid zero_optimization.stage in {args.deepspeed_config}: {stage!r}")
        if args.stage_only:
            print(stage)
            return 0
        if not all((args.dataset_path, args.model_path, args.tokenizer_path)):
            raise ValueError("dataset_path, model_path and tokenizer_path are required")
        validate_dataset(args.dataset_path)
        shard_count = validate_model(args.model_path)
        validate_tokenizer(args.tokenizer_path)
        print(f"Local resources validated: ZeRO-{stage}, DiT shards={shard_count}; no downloads")
        return 0
    except (OSError, ValueError, TypeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
