"""Independent generative and distributional experts for the Pi-1 example."""

import torch
from torch import nn
from torch.nn import functional as F


def attention(q, k, v, mask, heads=4):
    def split(x):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)

    y = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
    return y.transpose(1, 2).flatten(2)


class Block(nn.Module):
    """Self-attention plus cross-attention to a detached Qwen KV pair."""

    def __init__(self, width, kv_size):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.q = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.k = nn.Linear(kv_size, width)
        self.v = nn.Linear(kv_size, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x, context, mask=None):
        k, v, valid = context
        qkv = self.qkv(self.norm(x)).chunk(3, dim=-1)
        x = x + self.out(attention(*qkv, mask))
        x = x + attention(self.q(x), self.k(k), self.v(v), valid[:, None, None, :])
        return x + self.ff(x)


def interpolate(x, t):
    noise = torch.randn_like(x)
    return torch.lerp(noise, x, t), x - noise


class Generator(nn.Module):
    def __init__(self, cfg, kv_size):
        super().__init__()
        d = cfg.width
        self.steps = cfg.horizon
        self.action = nn.Linear(cfg.action_dim, d)
        self.video = nn.Linear(cfg.latent_dim, d)
        self.pos = nn.Parameter(
            torch.randn(1, cfg.horizon + cfg.video_tokens, d) * 0.02
        )
        self.time = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, kv_size) for _ in range(cfg.expert_layers))
        self.a_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.action_dim))
        self.z_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.latent_dim))

    def forward(self, context, a, ta, z=None, tz=None):
        x = self.action(a) + self.time(ta)
        mask = None
        if z is not None:
            x = torch.cat((x, self.video(z) + self.time(tz)), dim=1)
            # True means allowed. Video reads actions, actions never read video.
            i = torch.arange(x.size(1), device=x.device)
            mask = (i[:, None] >= self.steps) | (i[None, :] < self.steps)
        x = x + self.pos[:, : x.size(1)]
        for block in self.blocks:
            x = block(x, context, mask)
        va = self.a_out(x[:, : self.steps])
        vz = self.z_out(x[:, self.steps :]) if z is not None else None
        return va, vz

    def losses(self, context, actions, z):
        # Time increases from noise to data. Inverse CDF of Beta(1, 1.5)
        # and independent high-noise video schedule (research choices).
        u = torch.rand((actions.size(0), 1, 1), device=actions.device)
        ta = 1 - u.pow(2 / 3)
        tz = torch.rand_like(u).pow(3)
        a, da = interpolate(actions, ta)
        video, dz = interpolate(z, tz)
        va, vz = self(context, a, ta, video, tz)
        return F.mse_loss(va.float(), da), F.mse_loss(vz.float(), dz)

    def sample(self, context, noise, steps):
        if steps < 1:
            raise ValueError("steps must be positive")
        a = noise
        for i in range(steps):
            t = a.new_full((a.size(0), 1, 1), i / steps)
            velocity, _ = self(context, a, t)
            a = a + velocity.float() / steps
        return a


def project_td(support, probs, rewards, done, gamma):
    """Categorical Bellman projection. Rewards/discount refer to whole action chunks."""
    target = rewards[:, None] + gamma * (~done[:, None]).float() * support
    target = target.clamp(support[0], support[-1])
    spacing = (support[-1] - support[0]) / (len(support) - 1)
    weights = (1 - (target[:, :, None] - support).abs() / spacing).clamp_min(0)
    mass = (probs[:, :, None] * weights).sum(dim=1)
    return mass / mass.sum(-1, keepdim=True)


class ValueExpert(nn.Module):
    """V sees the state only. Q can additionally see the recorded action chunk."""

    def __init__(self, cfg, kv_size):
        super().__init__()
        d = cfg.width
        self.register_buffer(
            "support", torch.linspace(-cfg.bound, cfg.bound, cfg.atoms)
        )
        self.query = nn.Parameter(torch.randn(1, 2, d) * 0.02)
        self.action = nn.Linear(cfg.horizon * cfg.action_dim, d)
        self.block = Block(d, kv_size)
        self.head = nn.Linear(d, cfg.atoms)

    def forward(self, context, actions=None):
        b = context[0].size(0)
        x = self.query[:, :1].expand(b, -1, -1)
        if actions is not None:
            q = self.query[:, 1:] + self.action(actions.flatten(1))[:, None]
            x = torch.cat((x, q), dim=1)
        mask = torch.ones(
            x.size(1), x.size(1), device=x.device, dtype=torch.bool
        ).tril()
        return self.head(self.block(x, context, mask)).float()

    @staticmethod
    def quality(logits):
        # Mid-rank superiority probability P(return_Q > return_V) + 0.5 P(tie).
        v, q = logits.detach().softmax(-1).unbind(1)
        return ((v.cumsum(-1) - 0.5 * v) * q).sum(-1).clamp(0, 1)

    def td_loss(self, logits, next_context, reward, done, gamma):
        with torch.no_grad():
            next_probs = self(next_context)[:, 0].softmax(-1)
            target = project_td(self.support, next_probs, reward, done, gamma)
        # The logged actions sample the behavior policy for the marginal V target.
        return -(target[:, None] * logits.log_softmax(-1)).sum(-1).mean()
