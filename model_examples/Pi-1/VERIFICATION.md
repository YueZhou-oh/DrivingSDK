# Verification record

Tested with Python 3.12, torch 2.7.1+cpu, transformers 4.57.3 and diffusers 0.36.0 on CPU. Run `bash verify.sh cpu` from this directory to reproduce. All models in these checks were locally initialized miniature networks.

| Check | Result |
| --- | --- |
| Automated tests | 13 passed. A dependency emitted a CUDA-unavailable warning on CPU. |
| Three BF16 optimizer steps with fresh noise | Total loss 32.0582, 30.6454, 28.0159. Gradient norms finite. |
| Checkpoint load and greedy prediction | Finite normalized actions, shape (1, 4, 3) |
| Two-example overfit check | Loss 33.483 to 8.519 over 20 updates with fixed noise |
| Pi-0.5 optimizer factory | Tested the Python module extracted from the fork's patch on the unfused CPU path |
| Code checks | Ruff and Bash syntax checks passed |

The tests perturb future video and discrete labels, check action-to-video gradients and the reverse isolation, check V independence from the proposed action, and verify critic and generator gradient boundaries. They check categorical TD terminal handling, quality ranking, action conditioning, paired caption/text training, temporal scheduling, episode boundaries, local pretrained loading, checkpoint resume and a randomly initialized Wan video encoder. An AMP regression test checks for detached projections after an earlier no-gradient forward pass.

No Ascend hardware or HCCL was available. Two CPU ranks were attempted but Gloo could not initialize network interfaces in the sandbox (operation not permitted). Distributed training is unverified. The LeRobot adapter was tested with in-memory frames matching its interface. Full dataset decoding, pretrained Wan/Qwen3-8B, fused NPU kernels, real robot control and task success rates remain unverified. Synthetic loss reduction demonstrates learnability on a fixed batch only.
