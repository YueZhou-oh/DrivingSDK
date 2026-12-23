"""Contract tests exercise real small Qwen3 layers, without a network or checkpoint."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import default_collate

from data import Transitions, synthetic, window
from experts import ValueExpert, project_td
from policy import Config, Policy, tiny_lm
from run import run


@pytest.fixture
def model():
    torch.manual_seed(11)
    return Policy(Config())


@pytest.fixture
def batch(model):
    return default_collate([synthetic(model.cfg, i) for i in range(2)])


def grad(module):
    return sum(
        p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None
    )


def test_insulation_and_discrete_supervision(model, batch):
    losses = model(batch)
    assert set(losses) == {
        "task",
        "plan",
        "motion",
        "discrete",
        "vision",
        "action",
        "video",
        "value",
    }
    assert all(torch.isfinite(x) for x in losses.values())
    (losses["action"] + losses["video"]).backward()
    assert grad(model.generator) > 0 and grad(model.critic) == 0
    assert grad(model.lm) == grad(model.vision) == 0
    model.zero_grad(set_to_none=True)
    losses["value"].backward()
    assert grad(model.critic) > 0 and grad(model.generator) == 0
    assert grad(model.lm) == grad(model.vision) == 0
    losses["discrete"].backward()
    assert grad(model.lm) > 0 and grad(model.vision) > 0


def test_asymmetric_flow(model, batch):
    x, mask, _ = model.observation(batch)
    _, ctx = model.encode(x, mask)
    a = batch["action"].requires_grad_()
    z = batch["future_latents"].requires_grad_()
    t = torch.full((2, 1, 1), 0.5)
    va, vz = model.generator(ctx, a, t, z, t)
    torch.testing.assert_close(va, model.generator(ctx, a, t)[0], atol=1e-6, rtol=1e-5)
    assert torch.autograd.grad(va.sum(), z, retain_graph=True)[0].abs().max() == 0
    assert torch.autograd.grad(vz.sum(), a)[0].abs().sum() > 0


def test_action_labels_not_in_generation_prefix(model, batch):
    obs = model.observation(batch)[:2]
    q = torch.full((2,), 0.8)
    _, left = model.teacher(obs, batch, q)
    _, right = model.teacher(obs, {**batch, "action": -batch["action"]}, q)
    for i in range(3):
        torch.testing.assert_close(left[i], right[i])


def test_critic_state_is_action_independent(model, batch):
    _, ctx = model.encode(*model.observation(batch)[:2])
    values = model.critic(ctx, batch["action"])
    alt = model.critic(ctx, -batch["action"])
    torch.testing.assert_close(values[:, 0], alt[:, 0])
    torch.testing.assert_close(values[:, :1], model.critic(ctx))
    assert not torch.allclose(values[:, 1], alt[:, 1])


def test_td_and_quality():
    support = torch.tensor([-1.0, 0.0, 1.0])
    probs = torch.tensor([[0.0, 0.0, 1.0]]).expand(3, -1)
    out = project_td(
        support,
        probs,
        torch.tensor([0.0, 0.0, -5.0]),
        torch.tensor([False, True, True]),
        0.5,
    )
    torch.testing.assert_close(
        out, torch.tensor([[0.0, 0.5, 0.5], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    )
    logits = torch.tensor([[[0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]])
    assert ValueExpert.quality(logits) > 0.9
    assert ValueExpert.quality(logits.flip(1)) < 0.1


def test_rollout_without_training_inputs(model, batch):
    model.eval()
    obs = {k: batch[k][:1] for k in ("images", "state", "memory", "metadata", "prompt")}

    def predict(q):
        return model.act(obs, q=q, noise=torch.zeros(1, 4, 3), max_tokens=2, steps=2)

    first = predict(0)
    second = predict(0.9)
    assert set(first) == {"task", "plan", "motion", "action"}
    assert torch.isfinite(first["action"]).all()
    assert not torch.allclose(first["action"], second["action"])
    obs["memory"] = first["plan"]
    assert predict(0.9)["action"].shape == (1, 4, 3)


def test_window_and_episode_boundary(model, tmp_path):
    cfg = model.cfg
    frames = [
        {
            "episode_index": int(i > 0),
            "left": torch.full((3, 32, 32), i / 10),
            "right": torch.rand(3, 32, 32),
            "action": torch.zeros(3),
            "observation.state": torch.zeros(3),
        }
        for i in range(6)
    ]
    row = {key: key for key in ("prompt", "memory", "task", "plan", "motion")}
    row.update(index=1, done=True, reward=1.0, metadata=[1.0, 0.5])
    bounds = [[-1] * 3, [1] * 3]

    def video(x):
        assert x.shape == (2, 3, 4, 32, 32)
        return x.mean((-1, -2)).transpose(1, 2).reshape(8, 3)

    def prepare():
        return window(
            frames,
            row,
            cfg,
            ["left", "right"],
            1,
            {"action": bounds, "state": bounds},
            lambda text, name: torch.tensor([5, 2, -1]),
            video,
        )

    sample = prepare()
    assert torch.all(sample["images"][:, 0] == 0.1)
    torch.testing.assert_close(sample["future_latents"][:4, 0], torch.arange(2, 6) / 10)
    torch.save(sample, tmp_path / "sample.pt")
    dataset = Transitions(tmp_path, cfg, 320)
    assert torch.isfinite(sum(model(default_collate([dataset[0]])).values()))
    row["index"] = 0
    with pytest.raises(ValueError, match="episode"):
        prepare()
    sample["action"][0, 0] = float("nan")
    torch.save(sample, tmp_path / "sample.pt")
    with pytest.raises(ValueError, match="finite"):
        dataset[0]


def test_local_pretrained_training_resume_and_eval(tmp_path, capsys):
    path = tmp_path / "qwen"
    tiny_lm().save_pretrained(path)
    root = tmp_path / "data"
    root.mkdir()
    for i in range(2):
        torch.save(synthetic(Config(), i), root / f"{i}.pt")
    args = SimpleNamespace(
        mode="train",
        qwen=path,
        config=None,
        data=root,
        load=None,
        save=tmp_path / "step1.pt",
        freeze_lm=True,
        bf16=True,
        batch=2,
        seed=11,
        pi05_optimizer=False,
        device="cpu",
        lr=0.001,
        steps=1,
    )
    run(args, torch.device("cpu"), 1, 0)
    args.load, args.save = args.save, tmp_path / "step2.pt"
    run(args, torch.device("cpu"), 1, 0)
    first, second = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (first["step"], second["step"]) == (1, 2)
    assert second["norm"] > 0
    saved = torch.load(args.save, weights_only=True)
    model = Policy(Config())
    model.load_state_dict(saved["model"])
    assert torch.isfinite(
        model.eval().act(default_collate([synthetic(Config())]), max_tokens=1)["action"]
    ).all()


def test_fixed_batch_overfit(model, batch):
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)

    def step():
        torch.manual_seed(24)
        loss = sum(model(batch).values())
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()

    start = step()
    for _ in range(19):
        end = step()
    print(f"fixed batch loss {start:.3f} -> {end:.3f}")
    assert end < start * 0.65


def test_wan_target_encoder(tmp_path):
    wan = pytest.importorskip("diffusers").AutoencoderKLWan
    from prepare import wan_encoder

    m = wan(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
    )
    m.save_pretrained(tmp_path)
    encoder = wan_encoder(tmp_path, 2)
    x = torch.rand(2, 3, 5, 32, 32, requires_grad=True)
    z = encoder(x)
    assert z.shape == (16, 4) and not z.requires_grad and torch.isfinite(z).all()
    torch.testing.assert_close(z, encoder(x))
    with pytest.raises(ValueError, match="horizon"):
        encoder(x[:, :, :4])


def test_multirate_memory(model, batch):
    from policy import Rollout

    policy = Rollout(model)

    def step(t):
        return policy.step(
            t,
            batch["images"][0, -1],
            batch["state"][0],
            batch["prompt"][0],
            batch["metadata"][0],
            steps=1,
            max_tokens=1,
        )

    a = step(0)
    b = step(0.1)
    c = step(0.3)
    assert b["motion"] is a["motion"] and c["motion"] is not b["motion"]
    assert c["task"] is a["task"] and step(2)["task"] is not a["task"]
    for i in range(3, 11):
        step(i)
    assert len(policy.events) == model.cfg.history
    with pytest.raises(ValueError, match="monotonic"):
        step(1)
    policy.reset()
    assert not policy.previous and not policy.events


def test_amp_does_not_freeze_qwen(model, batch):
    with torch.autocast("cpu", torch.bfloat16):
        total = sum(model(batch).values())
    total.backward()
    missing = [
        k for k, p in model.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert not missing
    for layer in model.lm.model.layers:
        assert grad(layer.self_attn.q_proj) > 0 and grad(layer.mlp.up_proj) > 0


def test_joint_caption_and_text_training(model, batch):
    batch["caption"] = torch.tensor([[4, 6, 7, 2], [4, 9, 2, -1]])
    batch["language"] = torch.tensor([[4, 7, 8, 2], [4, 7, 8, 2]])
    losses = model(batch)
    losses["language"].backward()
    assert grad(model.lm) > 0 and grad(model.vision) == 0
    model.zero_grad(set_to_none=True)
    losses["caption"].backward()
    assert grad(model.lm) > 0 and grad(model.vision) > 0 and grad(model.generator) == 0
