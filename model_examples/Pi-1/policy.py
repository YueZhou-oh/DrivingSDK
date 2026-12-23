"""Pi-1-inspired research policy. No dependency on Gemma internals or PI weights."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from experts import Generator, ValueExpert


@dataclass
class Config:
    image: int = 32
    patch: int = 16
    views: int = 2
    history: int = 6
    vision_width: int = 32
    vision_layers: int = 2
    vision_heads: int = 4
    pooled_grid: int = 2
    width: int = 48
    expert_layers: int = 2
    horizon: int = 4
    action_dim: int = 3
    state_dim: int = 3
    bins: int = 64
    video_tokens: int = 8
    latent_dim: int = 3
    atoms: int = 51
    bound: float = 5.0
    gamma: float = 0.99
    unconditional: float = 0.2
    eos: int = 2

    def __post_init__(self):
        if (
            self.image % self.patch
            or self.vision_width % self.vision_heads
            or self.width % 4
            or self.bins < 2
            or self.atoms < 2
            or self.bound <= 0
            or not 0 <= self.gamma <= 1
            or not 0 <= self.unconditional <= 1
        ):
            raise ValueError("invalid geometry, support or probability")


class RobotViT(nn.Module):
    def __init__(self, cfg, hidden):
        super().__init__()
        self.cfg = cfg
        d = cfg.vision_width
        side = cfg.image // cfg.patch
        self.patch = nn.Conv2d(3, d, cfg.patch, cfg.patch)
        self.pos = nn.Parameter(torch.randn(1, side**2, d) * 0.02)
        self.view = nn.Parameter(torch.randn(1, 1, cfg.views, 1, d) * 0.02)
        self.age = nn.Parameter(torch.randn(1, cfg.history, 1, 1, d) * 0.02)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    d,
                    cfg.vision_heads,
                    4 * d,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.vision_layers)
            ],
            nn.LayerNorm(d),
        )
        self.project = nn.Linear(d, hidden)
        self.control = nn.Linear(d, cfg.action_dim)
        self.align = nn.Linear(cfg.action_dim * cfg.horizon, d)
        # Optional patch targets: depth, normal xyz and foreground mask.
        self.dense = nn.Linear(d, 5)

    def forward(self, images):
        b, t, v, c, h, w = images.shape
        cfg = self.cfg
        if (v, c, h, w) != (
            cfg.views,
            3,
            cfg.image,
            cfg.image,
        ) or not 1 <= t <= cfg.history:
            raise ValueError("expected [batch, history, views, 3, image, image]")
        patches = self.patch(images.flatten(0, 2)).flatten(2).transpose(1, 2)
        x = self.blocks(patches + self.pos)
        current = x.reshape(b, t, v, *x.shape[1:])[:, -1]
        side = cfg.image // cfg.patch
        x = x.transpose(1, 2).reshape(b * t * v, -1, side, side)
        x = F.adaptive_avg_pool2d(x, cfg.pooled_grid).flatten(2).transpose(1, 2)
        x = x.reshape(b, t, v, *x.shape[1:]) + self.view + self.age[:, -t:]
        return self.project(x.flatten(1, 3)), current

    def auxiliary(self, current, batch):
        features = current.mean((1, 2))
        actions = batch["action"]
        loss = F.l1_loss(self.control(features).float(), actions[:, 0])
        if features.size(0) > 1:
            target = F.normalize(self.align(actions.flatten(1)).float())
            scores = F.normalize(features.float()) @ target.T / 0.07
            ids = torch.arange(len(actions), device=scores.device)
            loss = (
                loss
                + (F.cross_entropy(scores, ids) + F.cross_entropy(scores.T, ids)) / 2
            )
        if "geometry" in batch:
            labels = batch["geometry"]
            out = self.dense(current).float()
            if labels.shape != out.shape:
                raise ValueError("geometry needs [B,views,patches,5]")
            loss = loss + F.l1_loss(out[..., 0], labels[..., 0])
            loss = (
                loss
                + (
                    1 - F.cosine_similarity(out[..., 1:4], labels[..., 1:4], dim=-1)
                ).mean()
            )
            loss = loss + F.binary_cross_entropy_with_logits(
                out[..., 4], labels[..., 4]
            )
        return loss


def tiny_lm():
    return Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=48,
            intermediate_size=96,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=12,
            num_hidden_layers=2,
            vocab_size=320,
            eos_token_id=2,
            max_position_embeddings=4096,
            attn_implementation="eager",
        )
    )


def detached_context(cache, mask, length):
    # Only expose the causal prefix, never teacher-forced discrete action labels.
    key, value = cache[-1]

    def pack(x):
        return x[:, :, :length].detach().transpose(1, 2).flatten(2)

    return pack(key), pack(value), mask[:, :length]


class Policy(nn.Module):
    def __init__(self, cfg, lm=None):
        super().__init__()
        self.cfg = cfg
        self.lm = lm if lm is not None else tiny_lm()
        c = self.lm.config
        h = c.hidden_size
        kv_size = c.num_key_value_heads * c.head_dim
        self.vision = RobotViT(cfg, h)
        self.state = nn.Linear(cfg.state_dim, h)
        self.condition = nn.Linear(3, h)
        self.markers = nn.Parameter(torch.randn(3, h) * 0.02)
        self.action_embedding = nn.Embedding(cfg.bins, h)
        self.action_head = nn.Linear(h, cfg.bins)
        self.critic = ValueExpert(cfg, kv_size)
        self.generator = Generator(cfg, kv_size)

    def tokens(self, ids):
        # -1 denotes padding, including inside a sequence of text segments.
        return self.lm.get_input_embeddings()(ids.clamp_min(0)).float(), ids.ne(-1)

    def observation(self, batch, prefix=""):
        images, current = self.vision(batch[prefix + "images"])
        prompt, valid = self.tokens(batch["prompt"])
        memory, seen = self.tokens(batch[prefix + "memory"])
        state = self.state(batch[prefix + "state"])[:, None]
        x = torch.cat([prompt, memory, images, state], dim=1)
        mask = torch.cat(
            [
                valid,
                seen,
                torch.ones(
                    x.size(0), images.size(1) + 1, dtype=torch.bool, device=x.device
                ),
            ],
            dim=1,
        )
        return x, mask, current

    def encode(self, x, mask, cutoff=None):
        if x.size(1) > self.lm.config.max_position_embeddings:
            raise ValueError("sequence exceeds Qwen position limit")
        out = self.lm.model(
            inputs_embeds=x.to(self.lm.dtype),
            attention_mask=mask.long(),
            position_ids=(mask.long().cumsum(-1) - 1).clamp_min(0),
            use_cache=True,
            return_dict=True,
        )
        return out.last_hidden_state, detached_context(
            out.past_key_values, mask, cutoff or x.size(1)
        )

    @staticmethod
    def append(x, mask, y, valid=None):
        if valid is None:
            valid = torch.ones(y.shape[:2], dtype=torch.bool, device=x.device)
        return torch.cat([x, y], 1), torch.cat([mask, valid], 1)

    def conditioned(self, obs, metadata, quantile):
        cond = self.condition(torch.cat([metadata, quantile[:, None]], -1))
        return self.append(*obs, cond[:, None])

    def teacher(self, obs, batch, quantile):
        x, mask = self.conditioned(obs, batch["metadata"], quantile)
        spans = {}
        for marker, name in zip(self.markers, ("task", "plan", "motion")):
            x, mask = self.append(x, mask, marker.expand(x.size(0), 1, -1))
            start = x.size(1) - 1
            x, mask = self.append(x, mask, *self.tokens(batch[name]))
            spans[name] = slice(start, x.size(1) - 1)

        cutoff = x.size(1)
        bins = self.cfg.bins
        ids = (
            ((batch["action"].flatten(1).clamp(-1, 1) + 1) * (bins - 1) / 2)
            .round()
            .long()
        )
        # The final motion token may be padded. Use a separate valid action BOS.
        x, mask = self.append(
            x, mask, self.action_embedding.weight.mean(0).expand(ids.size(0), 1, -1)
        )
        x, mask = self.append(x, mask, self.action_embedding(ids[:, :-1]))
        hidden, context = self.encode(x, mask, cutoff)
        losses = {}
        for name, span in spans.items():
            logits = self.lm.lm_head(hidden[:, span]).float()
            losses[name] = F.cross_entropy(
                logits.transpose(1, 2), batch[name], ignore_index=-1
            )
        logits = self.action_head(hidden[:, cutoff:].float())
        losses["discrete"] = F.cross_entropy(logits.float().transpose(1, 2), ids)
        return losses, context

    def auxiliary_tokens(self, tokens, images=None):
        # A separate prefix prevents captions or extra text from leaking into control.
        embeddings, valid = self.tokens(tokens)
        start = 0
        if images is not None:
            visual, _ = self.vision(images)
            start = visual.size(1)
            embeddings, valid = self.append(
                visual,
                torch.ones(visual.shape[:2], device=visual.device, dtype=torch.bool),
                embeddings,
                valid,
            )
        hidden, _ = self.encode(embeddings[:, :-1], valid[:, :-1])
        logits = self.lm.lm_head(hidden[:, start:]).float()
        return F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], ignore_index=-1)

    def forward(self, batch):
        cfg = self.cfg
        obs, valid, current = self.observation(batch)
        # A no-grad forward can seed AMP's weight cache with detached Qwen
        # projections. Never share those casts with the teacher-forced pass.
        device = obs.device.type
        with (
            torch.no_grad(),
            torch.autocast(
                device,
                enabled=torch.is_autocast_enabled(device),
                dtype=torch.get_autocast_dtype(device),
                cache_enabled=False,
            ),
        ):
            _, state = self.encode(obs, valid)
            _, nxt = self.encode(*self.observation(batch, "next_")[:2])
        values = self.critic(state, batch["action"])
        loss_td = self.critic.td_loss(
            values, nxt, batch["reward"], batch["done"], cfg.gamma
        )
        q = self.critic.quality(values)
        # Train an explicit behavior-cloning mode for q=0.
        if self.training:
            q = q.masked_fill(torch.rand_like(q) < cfg.unconditional, 0.0)
        losses, context = self.teacher((obs, valid), batch, q)
        z = batch["future_latents"].detach().float()
        if z.shape[1:] != (cfg.video_tokens, cfg.latent_dim):
            raise ValueError("incorrect latent shape")
        a_loss, v_loss = self.generator.losses(context, batch["action"], z)
        losses.update(
            action=a_loss,
            video=v_loss,
            value=loss_td,
            vision=self.vision.auxiliary(current, batch),
        )
        if "caption" in batch:
            losses["caption"] = self.auxiliary_tokens(
                batch["caption"], batch.get("caption_images", batch["images"])
            )
        if "language" in batch:
            losses["language"] = self.auxiliary_tokens(batch["language"])
        return losses

    @torch.no_grad()
    def act(self, batch, q=0.9, steps=10, max_tokens=32, noise=None, reuse=None):
        """Greedy single-observation rollout. Pass the returned plan as the next memory."""
        if batch["state"].size(0) != 1 or not 0 <= q <= 1 or max_tokens < 1:
            raise ValueError("act expects batch=1, q in [0,1], positive token budget")
        x, mask, _ = self.observation(batch)
        x, mask = self.conditioned((x, mask), batch["metadata"], x.new_tensor([q]))
        outputs = {}
        for name, marker in zip(("task", "plan", "motion"), self.markers):
            x, mask = self.append(x, mask, marker[None, None])
            if reuse is not None and name in reuse:
                outputs[name] = reuse[name]
                x, mask = self.append(x, mask, *self.tokens(reuse[name]))
                continue
            tokens = []
            for _ in range(max_tokens):
                hidden, _ = self.encode(x, mask)
                token = self.lm.lm_head(hidden[:, -1:]).argmax(-1)
                tokens.append(token)
                x, mask = self.append(x, mask, *self.tokens(token))
                if token.item() == self.cfg.eos:
                    break
            outputs[name] = torch.cat(tokens, dim=1)
        _, context = self.encode(x, mask)
        if noise is None:
            noise = torch.randn(
                1, self.cfg.horizon, self.cfg.action_dim, device=x.device
            )
        outputs["action"] = self.generator.sample(context, noise, steps).clamp(-1, 1)
        return outputs


class Rollout:
    """Single-episode synchronous scheduler with bounded history and reusable reasoning."""

    def __init__(self, model, task_interval=1.5, motion_interval=0.25):
        if not 0 < motion_interval <= task_interval:
            raise ValueError("expected positive motion interval <= task interval")
        self.model = model.eval()
        self.task_interval = task_interval
        self.motion_interval = motion_interval
        self.reset()

    def reset(self):
        self.events = []
        self.last = None
        self.task_time = self.motion_time = float("-inf")
        self.previous = {}

    @torch.no_grad()
    def step(self, now, frame, state, prompt, metadata, **options):
        """Pass a monotonic timestamp (seconds), [views,3,H,W] RGB and unbatched tensors."""
        if self.last is not None and now < self.last:
            raise ValueError("timestamps must be monotonic")
        self.last = now
        if not self.events or now - self.events[-1][0] >= 1:
            self.events.append((now, frame.clone()))
            self.events = self.events[-self.model.cfg.history :]
        # At most one sample per second and the most recent image.
        previous = [
            v for ts, v in self.events if ts < now and now - ts < self.model.cfg.history
        ]
        images = torch.stack((previous + [frame])[-self.model.cfg.history :])
        memory = self.previous.get("plan", prompt.new_tensor([[self.model.cfg.eos]]))
        obs = {
            "images": images[None],
            "state": state[None],
            "prompt": prompt[None],
            "metadata": metadata[None],
            "memory": memory,
        }
        reuse = self.previous.copy()
        if now - self.task_time >= self.task_interval:
            reuse.clear()
            self.task_time = self.motion_time = now
        elif now - self.motion_time >= self.motion_interval:
            reuse.pop("motion", None)
            self.motion_time = now
        out = self.model.act(obs, reuse=reuse, **options)
        self.previous = {key: out[key] for key in ("task", "plan", "motion")}
        return out
