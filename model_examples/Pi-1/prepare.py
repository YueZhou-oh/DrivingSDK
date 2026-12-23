"""Convert a local LeRobot dataset plus aligned task annotations into training transitions."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from data import window
from policy import Config


def wan_encoder(path, grid):
    """Wan 2.1-style causal VAE. Use the posterior mode and per-channel statistics."""
    from diffusers import AutoencoderKLWan

    model = (
        AutoencoderKLWan.from_pretrained(path, local_files_only=True)
        .eval()
        .requires_grad_(False)
    )
    mean = torch.tensor(model.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(model.config.latents_std).view_as(mean)
    if grid < 1 or (std <= 0).any():
        raise ValueError("invalid pooling grid or VAE standard deviation")

    @torch.no_grad()
    def encode(x):
        if (x.size(2) - 1) % 4:
            raise ValueError("Wan 2.1 requires a 4k+1 frame horizon")
        z = model.encode(x * 2 - 1).latent_dist.mode()
        z = (z - mean) / std
        z = torch.nn.functional.adaptive_avg_pool3d(z, (z.size(2), grid, grid))
        return z.permute(0, 2, 3, 4, 1).flatten(0, 3).contiguous()

    return encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "annotations", "config", "stats", "vae", "qwen", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--vae-type", choices=("wan", "torchscript"), default="wan")
    parser.add_argument("--grid", type=int, default=4)
    parser.add_argument("--cameras", nargs="+", required=True)
    parser.add_argument("--text-length", type=int, default=64)
    args = parser.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cfg = Config(**json.loads(args.config.read_text()))
    tokenizer = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True)
    if tokenizer.eos_token_id != cfg.eos:
        raise ValueError("match config.eos to tokenizer.eos_token_id")

    def tokens(text, name):
        ids = tokenizer.encode(text, add_special_tokens=False) + [cfg.eos]
        if len(ids) > args.text_length:
            raise ValueError(f"increase --text-length for {name}")
        return torch.tensor(ids + [-1] * (args.text_length - len(ids)))

    source = LeRobotDataset(repo_id=args.dataset.name, root=args.dataset)
    # Use a trusted, locally exported encoder with its own VAE normalization.
    if args.vae_type == "wan":
        vae = wan_encoder(args.vae, args.grid)
    else:
        vae = (
            torch.jit.load(str(args.vae), map_location="cpu")
            .eval()
            .requires_grad_(False)
        )
    stats = json.loads(args.stats.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    with args.annotations.open() as stream:
        for i, line in enumerate(stream):
            sample = window(
                source,
                json.loads(line),
                cfg,
                args.cameras,
                round(source.fps),
                stats,
                tokens,
                vae,
            )
            torch.save(sample, args.output / f"{i:09d}.pt")


if __name__ == "__main__":
    main()
