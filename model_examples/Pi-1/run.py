"""Train or evaluate a Pi-1-inspired policy on CPU or Ascend, with torchrun support."""

import argparse
import json
import os
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer, Qwen3ForCausalLM

from data import Transitions, synthetic
from policy import Config, Policy


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "train", "eval"])
    parser.add_argument("--device", choices=["cpu", "npu"], default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--freeze-lm", action="store_true")
    parser.add_argument("--pi05-optimizer", action="store_true")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--load", type=Path)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--q", type=float, default=0.9)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1:
        parser.error("steps and batch must be positive")
    if args.mode == "train" and (not args.data or not args.save):
        parser.error("train requires --data and --save")
    if args.mode == "train" and not args.load and (not args.qwen or not args.config):
        parser.error(
            "new training requires --qwen and --config. Use smoke for the tiny fixture"
        )
    if args.mode == "eval" and not args.load:
        parser.error("eval requires --load")
    if args.mode == "smoke" and (args.qwen or args.config or args.data or args.load):
        parser.error("smoke is always a tiny synthetic run")
    if args.save and args.save.exists():
        parser.error("choose a new checkpoint name")
    return args


def device_for(kind, rank):
    if kind == "npu":
        import torch_npu  # noqa: F401

        if not torch.npu.is_available() or rank >= torch.npu.device_count():
            raise RuntimeError("check visible Ascend devices and LOCAL_RANK")
        torch.npu.set_device(rank)
        return torch.device(f"npu:{rank}")
    return torch.device("cpu")


def make_model(args):
    saved = (
        torch.load(args.load, map_location="cpu", weights_only=True, mmap=True)
        if args.load
        else None
    )
    cfg = Config(
        **(
            json.loads(args.config.read_text())
            if args.config
            else saved["config"]
            if saved
            else {}
        )
    )
    if saved and (
        asdict(cfg) != saved["config"] or bool(args.qwen) != saved["external"]
    ):
        raise ValueError(
            "match the checkpoint config and supply --qwen for external models"
        )
    lm = None
    if args.qwen:
        lm = Qwen3ForCausalLM.from_pretrained(
            args.qwen,
            local_files_only=True,
            attn_implementation="eager",
            dtype=torch.bfloat16 if args.bf16 and args.freeze_lm else torch.float32,
        )
        if not 0 <= cfg.eos < lm.config.vocab_size:
            raise ValueError("bad end-of-sequence ID")
    model = Policy(cfg, lm)
    if args.freeze_lm:
        model.lm.requires_grad_(False)
    if saved:
        model.load_state_dict(saved["model"])
    return model, saved


def save(path, policy, optimizer, step, args):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "config": asdict(policy.cfg),
            "model": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "external": bool(args.qwen),
            "frozen": args.freeze_lm,
        },
        tmp,
    )
    tmp.replace(path)


def run(args, device, world, rank):
    torch.manual_seed(args.seed)
    model, saved = make_model(args)
    model.to(device)
    cfg = model.cfg

    def precision():
        return (
            torch.autocast(args.device, torch.bfloat16) if args.bf16 else nullcontext()
        )

    if args.mode == "eval":
        if args.data:
            item = torch.load(args.data, map_location="cpu", weights_only=True)
        elif args.qwen:
            raise ValueError(
                "provide --data with a prepared observation for Qwen evaluation"
            )
        else:
            item = synthetic(cfg)
        batch = {
            k: item[k].unsqueeze(0).to(device)
            for k in ("images", "state", "memory", "metadata", "prompt")
        }
        with precision():
            outputs = model.eval().act(batch, q=args.q, max_tokens=args.tokens)
        if not torch.isfinite(outputs["action"]).all():
            raise FloatingPointError("invalid prediction")
        result = {k: v[0].cpu().tolist() for k, v in outputs.items()}
        if args.qwen:
            tokenizer = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True)
            for name in ("task", "plan", "motion"):
                result[name] = tokenizer.decode(result[name], skip_special_tokens=True)
        print(json.dumps(result))
        return

    if saved and args.freeze_lm != saved["frozen"]:
        raise ValueError("resume with the same --freeze-lm setting")
    if args.data:
        dataset = Transitions(args.data, cfg, model.lm.config.vocab_size)
    else:
        dataset = [synthetic(cfg, i) for i in range(args.batch * world)]
    if len(dataset) < world * args.batch:
        raise ValueError("need at least one global batch")
    sampler = DistributedSampler(
        dataset, num_replicas=world, rank=rank, seed=args.seed, drop_last=True
    )
    loader = DataLoader(dataset, batch_size=args.batch, sampler=sampler, drop_last=True)
    params = [p for p in model.parameters() if p.requires_grad]
    if args.pi05_optimizer:
        from lerobot.optim.fused_adamw import build_adamw

        optimizer = build_adamw(params, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW(params, lr=args.lr, foreach=False)
    start = 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
        del saved
    train = model.train()
    if world > 1:
        train = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "npu" else None,
            find_unused_parameters=True,
        )
    torch.manual_seed(args.seed + rank + start)
    for i in range(start, start + args.steps):
        if i == start or i % len(loader) == 0:
            sampler.set_epoch(i // len(loader))
            it = iter(loader)
            for _ in range(i % len(loader)):
                next(it)
        batch = {k: v.to(device) for k, v in next(it).items()}
        optimizer.zero_grad(set_to_none=True)
        with precision():
            losses = train(batch)
            total = sum(losses.values())
        if not torch.isfinite(total):
            raise FloatingPointError(f"nonfinite loss at step {i}")
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            params, 1.0, error_if_nonfinite=True, foreach=False
        )
        optimizer.step()
        if rank == 0:
            print(
                json.dumps(
                    {
                        "step": i + 1,
                        "norm": grad.item(),
                        "loss": total.item(),
                        **{k: v.item() for k, v in losses.items()},
                    }
                ),
                flush=True,
            )
    if rank == 0:
        if args.save:
            save(args.save, model, optimizer, i + 1, args)
        if args.mode == "smoke":
            with precision():
                actions = model.eval().act(
                    {k: v[:1] for k, v in batch.items()}, max_tokens=3
                )["action"]
            if not torch.isfinite(actions).all():
                raise FloatingPointError("invalid rollout")
            print("smoke passed", device, tuple(actions.shape))


def main():
    args = arguments()
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world > 1 and args.mode == "eval":
        raise ValueError("eval expects one process")
    device = device_for(args.device, int(os.getenv("LOCAL_RANK", "0")))
    if world > 1:
        dist.init_process_group("hccl" if args.device == "npu" else "gloo")
    try:
        run(args, device, world, dist.get_rank() if world > 1 else 0)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
