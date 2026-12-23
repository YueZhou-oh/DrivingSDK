# Spirit-v1.5 Ascend NPU 推理适配

本目录提供基于官方Spirit-v1.5精确基线制作的推理适配增量补丁，以及RoboChallenge离线评测补丁。

## 1. 包内容

```bash
inference/
├── README.md
├── spirit_v15_npu_inference_inc.patch
└── spirit_v15_robochallenge_offline.patch
```

## 2. 官方基线

| 项目 | 值 |
| --- | --- |
| 仓库 | https://github.com/Spirit-AI-Team/spirit-v1.5.git |
| 提交 | `6d67377f16f67d6575447a1f29fdd83a2e0099d9` |
| 模型 | Spirit-V1.5（Qwen3-VL-4B-Instruct骨干+DiT flow-matching动作头，输出60步动作块） |

## 3. 适配范围

推理增量补丁修改以下文件：

```bash
model/modeling_spirit_vla.py     # transfer_to_npu迁移、离线骨干构造、采样别名修复
utils/logger.py                  # wandb改为可选依赖
```

主要改动：

- 通过`torch_npu.contrib.transfer_to_npu`完成CUDA到NPU迁移（与上级训练补丁同一方案）；两行import放在模型模块顶部，任何导入该模块的进程即生效；
- `backbone`指向本地目录时，仅凭配置文件按结构构造骨干并以fp32初始化，实际权重由Spirit checkpoint的`load_state_dict`整体恢复，无需下载主干权重；显式覆盖`torch_dtype=bfloat16`，避免fp32权重被静默舍入；
- Euler采样对调用方传入的`noise`张量做克隆，避免去噪循环的原地更新覆写输入；
- `wandb`改为可选导入。

RoboChallenge离线评测补丁修改`robochallenge/`下两个文件（设备选择、`--backbone`参数、autocast条件加入npu），供mock回放与离线动作打分使用；不接入RoboChallenge平台的部署不需要该补丁。

## 4. 环境准备

| 组件 | 版本 |
| --- | --- |
| 硬件 | Ascend 910B4（Atlas 300I A2，32GB HBM）×1 |
| NPU驱动 | 25.3.rc1.1 |
| CANN | 9.1.0 |
| Python | 3.10 |
| torch | 2.10.0+cpu |
| torch_npu | 2.10.0.post4（必须与torch主版本严格一致） |
| torchvision | 0.25.0+cpu |
| transformers | 4.57.1 |
| huggingface_hub | 0.36.2 |
| diffusers | 0.35.2 |
| numpy | 1.26.4 |

业务依赖见[../requirements.txt](../requirements.txt)。torch/torch_npu按上级README的版本表安装，必须先于业务依赖安装（`--no-deps`），避免被PyPI版本覆盖。

## 5. 拉取基线

```bash
export WORKSPACE=/home/spirit-run
export SPIRIT_REPO=$WORKSPACE/spirit-v1.5
export PATCH_DIR=/path/to/model_examples/Spirit-v1.5

cd "$WORKSPACE"
git clone https://github.com/Spirit-AI-Team/spirit-v1.5.git
cd "$SPIRIT_REPO"
git checkout --detach 6d67377f16f67d6575447a1f29fdd83a2e0099d9
```

## 6. 校验并应用补丁

按顺序应用：先训练补丁（必选前置），再推理增量；RoboChallenge补丁按需。

```bash
cd "$SPIRIT_REPO"

# 1) 训练适配补丁（本仓库上级目录）
git apply --check "$PATCH_DIR/spirit-v1.5.patch"
git apply --index "$PATCH_DIR/spirit-v1.5.patch"

# 2) 推理增量补丁
git apply --check "$PATCH_DIR/inference/spirit_v15_npu_inference_inc.patch"
git apply --index "$PATCH_DIR/inference/spirit_v15_npu_inference_inc.patch"
git diff --cached --stat

# 3) RoboChallenge离线评测（可选）
git apply --check "$PATCH_DIR/inference/spirit_v15_robochallenge_offline.patch"
git apply --index "$PATCH_DIR/inference/spirit_v15_robochallenge_offline.patch"
```

撤销尚未提交的补丁：

```bash
git reset --hard 6d67377f16f67d6575447a1f29fdd83a2e0099d9
```

## 7. 准备模型

```bash
export SPIRIT_MODEL=/weights/Spirit-v1.5
export QWEN_BACKBONE=/weights/qwen3vl-4b-small

test -f "$SPIRIT_MODEL/config.json"
test -f "$SPIRIT_MODEL/model.safetensors"

# 骨干结构文件：只需配置与小文件，不需要下载Qwen3-VL权重
# （Spirit checkpoint已含全部qwen.*参数，加载时整体覆盖）
export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen3-VL-4B-Instruct "*.json" "merges.txt" "*.jinja" "*.model" \
    --local-dir "$QWEN_BACKBONE"
```

## 8. 推理验证

```bash
cd "$SPIRIT_REPO"
python - <<'PY'
import torch
import model
from model.modeling_spirit_vla import SpiritVLAPolicy

policy = SpiritVLAPolicy.from_pretrained(
    "/weights/Spirit-v1.5", backbone_path="/weights/qwen3vl-4b-small"
)
policy.to("npu").eval()
print("device ok:", next(policy.parameters()).device)
PY
```

## 9. RoboChallenge评测

接入 RoboChallenge 平台需先应用第6节的可选评测补丁，并单独获取平台推理客户端仓库：

```bash
git clone https://gitcode.com/huangxiaodong/RoboChallengeInference.git
```

### 9.1 mock 回放

官方 mock server 回放录制 episode，Spirit 通过 HTTP API 拉取观测并回传动作，用于不依赖真机的接口联调：

```bash
cd "$WORKSPACE/RoboChallengeInference"

# 启动 mock server（后台，端口 9098）
( cd mock_server && MOCK_ROBOT_TAG=franka \
    MOCK_RECORD_DATA_DIR=../20250919/press_three_buttons/data/episode_FFFFFF \
    nohup python mock_robot_server.py > /tmp/mock_franka.log 2>&1 & )
for i in $(seq 1 40); do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:9098/clock-sync || true)
  [ "$code" = "200" ] && break; sleep 1
done

# 运行 mock 评测
SPIRIT_ROOT="$SPIRIT_REPO" python test_spirit.py \
--checkpoint "$SPIRIT_MODEL" --backbone "$QWEN_BACKBONE" --single_task press_three_buttons

# 结束后释放端口
fuser -k 9098/tcp 2>/dev/null || true
```

`MOCK_ROBOT_TAG` 与 `MOCK_RECORD_DATA_DIR` 按要回放的机型和 episode 调整。

### 9.2 离线动作打分

对录制的episode做开环动作打分，与GPU结果按物理量口径对照：

```bash
cd "$WORKSPACE/RoboChallengeInference"

# base 模型，4 任务
SPIRIT_ROOT="$SPIRIT_REPO" python offline_action_eval.py \
--checkpoint "$SPIRIT_MODEL" --backbone "$QWEN_BACKBONE" \
--device npu --num_samples 6 --output /tmp/offline_npu_base.json

# 微调模型，movebox 单任务
SPIRIT_ROOT="$SPIRIT_REPO" python offline_action_eval.py \
--checkpoint /weights/Spirit-v1.5-move-box --backbone "$QWEN_BACKBONE" --device npu \
--tag franka --task move_objects_into_box \
--record_dir 20250919/move_objects_into_box/data/episode_000000 \
--output /tmp/offline_npu_movebox_finetuned.json
```

实测参考（episode_000000，6 采样帧，horizon 60，stride 2）：base 位置 MAE 18.98 cm；微调权重 13.31 cm，接近官方数万步微调的 12.13 cm。离线打分为单 episode 少量采样，公开 episode 可能与微调训练集重叠，分数偏乐观；任务成功率以平台真机提交为准。

### 9.3 线上真机评测

需平台分配的 `user_token` 与 `run_id`，通过 `run_robochallenge.py` 提交（命令由平台任务下发），此处不展开。

## 10. 与训练补丁组合

两个补丁作用于同一基线的不同层面，按第6节顺序应用即可：

| 能力 | 训练补丁 | 推理增量 |
| --- | --- | --- |
| transfer_to_npu迁移 | ✔（train.py入口） | ✔（modeling模块顶部） |
| `--backbone_path`覆盖/NPU load_device/bf16输入转换 | ✔ | 复用 |
| 离线骨干构造（仅配置文件即可） | — | ✔ |
| 骨干构造强制fp32 | — | ✔ |
| Euler采样噪声克隆/wandb可选 | — | ✔ |

## 11. 常见问题

### ModuleNotFoundError: No module named 'torch_npu'

未安装昇腾wheel，或装到了别的Python环境。确认`which python`与`pip`一致后重装。

### import torch_npu报undefined symbol/ABI错误

torch与torch_npu版本不匹配，二者主版本必须严格对应。

### 推理增量patch does not apply

训练补丁未先应用或基线不对。先打`../spirit-v1.5.patch`，确认HEAD在`6d67377`。

### 离线骨干精度与GPU结果偏差大

骨干按Qwen配置的bf16构造导致fp32权重被舍入。本补丁已强制fp32；确认推理增量已应用。

### ModuleNotFoundError: No module named 'wandb'

上游logger无条件导入。本补丁已改为可选；确认推理增量已应用。
