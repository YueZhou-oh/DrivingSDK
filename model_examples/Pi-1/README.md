# Pi-1 research example for DrivingSDK

Independent implementation of the five main ideas in [Physical Intelligence's π₁ report, §3](https://www.pi.website/download/pi1.pdf). It uses a local **text-only Qwen3** checkpoint, LeRobot transitions and PyTorch. This is experimental code. There are no π₁ weights or robot performance claims. Use simulation or recorded data.

This example lives next to [Pi-0.5](../Pi-0.5/README.md). It follows that example's LeRobot state, action and camera fields, per-process batch convention, BF16 launch and optional patched AdamW. The Gemma-specific kernels, tokenizer and π₀.₅ weights are incompatible with Qwen3. Keep its Transformers environment separate. No existing policy or kernel is modified.

## Quick verification

Use an isolated Python environment with a working PyTorch install. CPU verification used Python 3.12 and torch 2.7.1+cpu. For Ascend, activate CANN and install a compatible PyTorch and torch_npu pair for the host driver first. The requirements leave those packages alone.

```bash
cd model_examples/Pi-1
python -m pip install -r requirements.txt
bash verify.sh cpu
# On an Ascend host with CANN configured
bash verify.sh npu
# Optional HCCL smoke run after the single-device checks
NPROC_PER_NODE=2 bash verify.sh npu
```

The CPU script runs the tests and a BF16 optimizer/checkpoint/prediction round trip. The NPU script runs the round trip, then optional multi-rank training. Select visible logical devices, not the physical board count. The default is one process. The NPU launcher fails if no NPU is available. No model downloads, LeRobot or robot are needed for smoke mode. It uses a two-layer random Qwen3 and synthetic transitions.

## What trains

| Component | Objective and data |
| --- | --- |
| RobotViT | Trainable patch encoder with age and camera embeddings. Next-action L1, in-batch action alignment for batch > 1 and optional depth, normal and foreground heads. |
| Qwen3 | Predict task, updated plan/object memory and short motion text with separate segment markers. Next-token supervision also covers quantized action coordinates via a small action vocabulary. Optional caption/grounding and language sequences train on independent prefixes. |
| Generation expert | Joint conditional flow matching on normalized action chunks and frozen future video latents. Independent times and a per-block attention mask let video read actions. Action queries never read future video. Euler sampling omits video. |
| Value expert | Categorical TD for V and Q. Each target uses the recorded chunk reward and discounted next V with terminal masking. Q reads the recorded actions. V cannot attend to Q. |
| Conditioning | Estimate relative quality with P(Q return > V return) plus half the tie probability. Randomly substitute zero in 20% of training examples for unconditional behavior cloning. At inference use a chosen q. This score is a proxy for the paper's unpublished quantile calculation. |

The two experts read detached last-layer Qwen KV tensors with independent projections. The critic sees only the observation, prompt and prior memory. The generation prefix ends before any discrete action input. Each optimization step sums the scalar objectives. Trainable Qwen parameters receive text and discrete action gradients. The optional frozen-LM run only trains the surrounding modules.

`Rollout.step` in [policy.py](policy.py) accepts timestamps, current multi-view RGB, normalized state, prompt IDs and metadata. It retains a bounded visual history, carries the predicted plan into the next observation, refreshes tasks every 1.5 s and motions every 0.25 s, and resamples actions on every call. Call `reset()` on task/episode changes. These are synchronous refresh intervals with no latency guarantee. Greedy decoding recomputes the prefix.

## Prepare local data

Use a LeRobot v3 dataset like the converted data in the Pi-0.5 example. Install a compatible LeRobot reader for preparation. The reader is only imported by `prepare.py`. Use a local Qwen3 directory containing the tokenizer and weights, and a local Diffusers Wan 2.1 VAE directory containing the encoder configuration and weights. The pretrained VAE runs offline in eval mode without gradients.

Edit [qwen3_8b.json](qwen3_8b.json) to match the robot. The example assumes two RGB views, seven action and seven state coordinates, 17 actions per chunk, and 16 latent channels. For Wan use a horizon of 4k+1, image resolution divisible by 8 and video_tokens = views × (k+1) × grid². With grid 4 the example uses 160 tokens. Check eos against the local tokenizer. A trusted TorchScript encoder can be supplied with `--vae-type torchscript` instead. It takes [views, 3, horizon, height, width] RGB in [0,1] and returns [video_tokens, latent_dim].

Provide one line per transition in annotations.jsonl. Indices are global LeRobot frame indices. Keep the fields consistent across examples. For example

```json
{"index":0,"prompt":"Put the block in the tray","memory":"Block on table","task":"Pick up the block","plan":"Grasp pending, tray empty","motion":"Lower the gripper toward the block","metadata":[0.8,0.6],"reward":0.1,"done":false,"caption":"Scene: a block on the table.","language":"A gripper can hold a block."}
```

- Supply aligned annotations and rewards. Standard π₀.₅ demonstrations alone do not contain these labels. Metadata is two selectable quality/speed controls. Avoid supplying future outcomes as observation text.
- The previous memory and prompt must be known at t. The plan is the updated memory available at t+H. The reward covers [t,t+H) and gamma is per chunk. The reader requires a recorded next observation at t+H in the same episode, even for terminal labels. History samples approximately 1 Hz, repeating the earliest available view near episode starts.
- Caption and language are optional. The first token provides context for subsequent tokens. Captions may include grounding coordinates. Prepacked examples can supply caption_images using the observation layout and geometry of shape [views, patches, 5] for depth, normal xyz and binary foreground. Use fixed shapes and the same keys within a batch.
- Supply per-coordinate low and high bounds in stats.json, computed on the training split. For illustration only

```json
{"state":[[-1,-1,-1,-1,-1,-1,-1],[1,1,1,1,1,1,1]],"action":[[-1,-1,-1,-1,-1,-1,-1],[1,1,1,1,1,1,1]]}
```

```bash
export QWEN=/path/to/Qwen3-8B
python prepare.py --dataset /path/to/lerobot-v3 --annotations annotations.jsonl \
    --config qwen3_8b.json --stats stats.json --qwen "$QWEN" \
    --vae /path/to/wan/vae --output outputs/transitions \
    --cameras observation.images.front observation.images.wrist
```

Choose actual camera keys. The output must be a fresh directory. The converter writes one tensor dictionary per transition. It validates episode boundaries, scales actions and state into [-1,1] and stores future latent targets. Split by episode before conversion. The per-transition files duplicate images and are intended for experiments on small subsets.

## Train, resume and predict

```bash
bash ascend.sh train --config qwen3_8b.json --qwen "$QWEN" --freeze-lm \
    --data outputs/transitions --steps 50 --batch 1 --lr 1e-4 --save outputs/pilot.pt

bash ascend.sh train --load outputs/pilot.pt --qwen "$QWEN" --freeze-lm \
    --data outputs/transitions --steps 50 --batch 1 --save outputs/resumed.pt

bash ascend.sh eval --load outputs/resumed.pt --qwen "$QWEN" --freeze-lm \
    --data outputs/transitions/000000000.pt --q 0.9 --tokens 32
```

For CPU use `python run.py` in place of `bash ascend.sh`. Omit `--freeze-lm` on a new run to train Qwen jointly. Training uses replicated DDP and AdamW. Full 8B training in FP32 with BF16 autocast can exceed 128 GB per rank including optimizer and activations. More DDP ranks do not shard the model. Start frozen or use a smaller Qwen3. Batch size is per rank. Resume restores optimizer settings and step, with a fresh RNG stream. Checkpoints include the backbone. Keep the same configuration, tokenizer, weights source and freezing mode. Use a new save path.

If the patched LeRobot from [Pi-0.5](../Pi-0.5/pi05.patch) is importable, `--pi05-optimizer` uses its build_adamw factory. With the patched module installed, it falls back to PyTorch AdamW when the optional mx_driving kernel is unavailable. Standard AdamW is the default.

Eval reads only the current observation fields and prints generated text and **normalized** actions. It performs a single offline prediction. Invert the action scaling and check coordinate conventions in a simulator before considering deployment. The example contains no robot driver.

## Reproduction limits

The paper does not publish the full training pipeline. The ViT size, fixed image grid, action bins, last-layer KV interface, TD projection, quality proxy, loss weights, noise schedules, VAE pooling and annotations are implementation choices. This example omits full ViT-g pretraining, NaViT packing, video self-flow, multi-view rotary embeddings, asynchronous serving and DFlash. See [verification notes](VERIFICATION.md) for measured coverage.
