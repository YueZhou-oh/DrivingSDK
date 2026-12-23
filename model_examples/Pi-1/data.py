"""Offline transition format, LeRobot windowing and deterministic test fixtures."""

from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


def synthetic(cfg, index=0):
    rng = torch.Generator().manual_seed(index)

    def rand(*size):
        return torch.rand(*size, generator=rng)

    return {
        "images": rand(cfg.history, cfg.views, 3, cfg.image, cfg.image),
        "next_images": rand(cfg.history, cfg.views, 3, cfg.image, cfg.image),
        "state": rand(cfg.state_dim),
        "next_state": rand(cfg.state_dim),
        "prompt": torch.tensor([5, 6, 7]),
        "memory": torch.tensor([8, 2]),
        "next_memory": torch.tensor([10, 2]),
        "metadata": rand(2),
        "task": torch.tensor([9, 2]),
        "plan": torch.tensor([10, 2]),
        "motion": torch.tensor([11, 12, 2]),
        "action": 2 * rand(cfg.horizon, cfg.action_dim) - 1,
        "future_latents": rand(cfg.video_tokens, cfg.latent_dim),
        "geometry": rand(cfg.views, (cfg.image // cfg.patch) ** 2, 5),
        "reward": torch.tensor(float(index % 2)),
        "done": torch.tensor(index % 2 == 1),
    }


def normalize(x, bounds):
    low, high = torch.tensor(bounds, dtype=torch.float32)
    if low.shape != x.shape[-1:] or (high <= low).any():
        raise ValueError("supply per-dimension bounds with high > low")
    return (2 * (x.float() - low) / (high - low) - 1).clamp(-1, 1)


def window(dataset, row, cfg, cameras, stride, stats, tokenize, encode_video):
    """Use H actions at t..t+H-1 and the observation at t+H. Never cross episodes."""
    t = row["index"]
    end = t + cfg.horizon
    if t < 0 or end >= len(dataset) or stride < 1 or len(cameras) != cfg.views:
        raise ValueError("invalid transition, history stride or camera count")
    frames = {}

    def get(i):
        if i not in frames:
            frames[i] = dataset[i]
        return frames[i]

    episode = int(get(t)["episode_index"])
    if any(int(get(i)["episode_index"]) != episode for i in range(t, end + 1)):
        raise ValueError("transition crosses episode boundary")

    def image(i):
        x = torch.stack([get(i)[key] for key in cameras]).float()
        if x.ndim != 4 or x.size(1) != 3 or x.min() < 0 or x.max() > 1:
            raise ValueError("expected LeRobot RGB CHW floats in [0,1]")
        return F.interpolate(
            x, (cfg.image, cfg.image), mode="bilinear", align_corners=False
        )

    def history(i):
        ids = [i]
        for _ in range(cfg.history - 1):
            j = ids[-1] - stride
            ids.append(
                j if j >= 0 and int(get(j)["episode_index"]) == episode else ids[-1]
            )
        return torch.stack([image(j) for j in reversed(ids)])

    def state(i):
        return normalize(get(i)["observation.state"], stats["state"])

    a = torch.stack([get(i)["action"] for i in range(t, end)])
    future = torch.stack([image(i) for i in range(t + 1, end + 1)])
    # The frozen wrapper receives [views, 3, time, height, width].
    with torch.no_grad():
        z = encode_video(future.permute(1, 2, 0, 3, 4).contiguous())
    if z.shape != (cfg.video_tokens, cfg.latent_dim):
        raise ValueError(
            "video wrapper must return [video_tokens,latent_dim] across all views"
        )
    if not isinstance(row["done"], bool):
        raise TypeError("done must be a JSON boolean")
    sample = {
        "images": history(t),
        "next_images": history(end),
        "state": state(t),
        "next_state": state(end),
        "action": normalize(a, stats["action"]),
        "metadata": torch.tensor(row["metadata"], dtype=torch.float32),
        "reward": torch.tensor(float(row["reward"])),
        "done": torch.tensor(row["done"]),
        "future_latents": z.float(),
    }
    for name in ("prompt", "memory", "task", "plan", "motion"):
        sample[name] = tokenize(row[name], name)
    for name in ("caption", "language"):
        if name in row:
            sample[name] = tokenize(row[name], name)
    sample["next_memory"] = sample["plan"].clone()
    return sample


class Transitions(Dataset):
    def __init__(self, root, cfg, vocab):
        self.files = sorted(Path(root).glob("*.pt"))
        if not self.files:
            raise ValueError("no .pt transitions")
        self.cfg, self.vocab = cfg, vocab

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        data = torch.load(self.files[i], map_location="cpu", weights_only=True)
        c = self.cfg
        for name in (
            "state",
            "next_state",
            "action",
            "metadata",
            "reward",
            "done",
            "images",
            "next_images",
            "future_latents",
        ):
            x = data[name]
            if name == "done":
                if x.dtype != torch.bool or x.ndim:
                    raise ValueError("done must be a scalar bool")
            elif x.dtype != torch.float32 or not torch.isfinite(x).all():
                raise ValueError(f"{name} requires finite float32")
        for name, shape in {
            "state": (c.state_dim,),
            "next_state": (c.state_dim,),
            "action": (c.horizon, c.action_dim),
            "metadata": (2,),
            "reward": (),
            "future_latents": (c.video_tokens, c.latent_dim),
            "images": (c.history, c.views, 3, c.image, c.image),
        }.items():
            if data[name].shape != shape:
                raise ValueError(f"{name} needs {shape}")
        if (
            data["next_images"].shape != data["images"].shape
            or data["action"].abs().max() > 1
        ):
            raise ValueError("check history shape and normalized actions")
        for name in ("prompt", "memory", "next_memory", "task", "plan", "motion"):
            x = data[name]
            if (
                x.ndim != 1
                or x.dtype != torch.long
                or not (x >= 0).any()
                or x.min() < -1
                or x.max() >= self.vocab
            ):
                raise ValueError(f"invalid {name} tokens")
        for name in ("language", "caption"):
            if name in data:
                x = data[name]
                if (
                    x.dtype != torch.long
                    or x.ndim != 1
                    or len(x) < 2
                    or (x[:2] < 0).any()
                    or x.max() >= self.vocab
                    or x.min() < -1
                ):
                    raise ValueError(f"invalid {name} tokens")
        return data
