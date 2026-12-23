# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# pylint: disable=undefined-variable,too-many-lines,possibly-used-before-assignment
# too-many-lines: 本文件为补丁集合,随新增补丁增长
# possibly-used-before-assignment: Qwen3VLEmbedsIndexPut.forward 与上游逐字一致,
#   deepstack_* 变量在使用前由 pixel_values* 分支保证赋值,上游同样如此
"""Transformers model patches for NPU optimization.

Patches:
- Qwen3RMSNorm: torch_npu.npu_rms_norm (transformers >= 4.51.0, including v5.x)
- Qwen3RoPE: torch_npu.npu_rotary_mul (transformers >= 4.51.0, including v5.x)
- Qwen3VLTextRMSNorm: torch_npu.npu_rms_norm for Qwen3-VL text model (transformers >= 4.57.0, including v5.x)
- Qwen3VLRoPE: torch_npu.npu_rotary_mul for Qwen3-VL vision rotary (transformers >= 4.57.0, including v5.x)
- Qwen3VL_get_placeholder_mask: fixed get_placeholder_mask for Qwen3-VL (transformers >= 4.57.0, including v5.x)
- Qwen3VLVisionPosEmbCache: last-key caching for rot_pos_emb / fast_pos_embed_interpolate (transformers 4.57.x)
- Qwen3VLGetRopeIndexNumpy: NumPy-CPU get_rope_index, avoids per-token NPU syncs (transformers 4.57.x)
- Qwen3VLEmbedsIndexPut: index_put instead of masked_scatter when merging visual embeds (transformers 4.57.x)
- BaseImageProcessorFast_preprocess: force device to NPU in image preprocessor (transformers == 4.57.0)
- Qwen2VL_preprocess: optimized vision preprocessing for Qwen3-VL using Qwen2-VL processor (transformers == 4.57.0)
- FlashAttention: mask caching via ATTN_MASK_NPU_CACHE (transformers 4.51.x, 4.52.x only)
- FlashAttentionVarlen: mask caching via ATTN_MASK_NPU_CACHE (transformers 4.51.x, 4.52.x only)

Version compatibility (source verified):
  Qwen3: 4.51.x+ and 5.x (v5 removed position_ids from apply_rotary_pos_emb, patch compatible)
  Qwen3-VL: 4.57.x+ and 5.x (vision patches compatible with the same NPU ops)
  FlashAttention: 4.51.x/4.52.x need patch (no mask caching); 4.53.x+ built-in caching, no patch needed
"""

import os
import importlib
from typing import List, Optional

# @with_imports injects optional modules into the replacement function globals.
from mx_driving.patcher.patch import AtomicPatch, BasePatch, Patch, with_imports
from mx_driving.patcher.version import get_version


# =============================================================================
# Version Detection
# =============================================================================


def _get_transformers_version() -> Optional[str]:
    return get_version("transformers")


def _parse_version(version_str: str) -> List[int]:
    try:
        parts = version_str.split('.')
        return [int(p.split('+')[0].split('-')[0]) for p in parts if p]
    except (ValueError, AttributeError):
        return []


def _is_transformers_compatible_for_qwen3() -> bool:
    """Qwen3 was added in 4.51.0. v5 removed position_ids from apply_rotary_pos_emb
    but our patch doesn't use it, so it remains compatible.
    """
    version = _get_transformers_version()
    if not version:
        return False

    parts = _parse_version(version)
    if len(parts) < 2:
        return False

    major, minor = parts[0], parts[1]

    if major == 4 and minor >= 51:
        return True
    if major >= 5:
        return True

    return False


def _is_transformers_compatible_for_preprocess() -> bool:
    """Check if transformers version supports preprocess patches (== 4.57.0)."""
    version = _get_transformers_version()
    if not version:
        return False

    parts = _parse_version(version)
    if len(parts) < 2:
        return False

    major, minor = parts[0], parts[1]

    if major == 4 and minor == 57:
        return True

    return False


def _is_transformers_compatible_for_qwen3_vl() -> bool:
    """Check if transformers version supports Qwen3-VL patches (>= 4.57.0 or 5.x)."""
    version = _get_transformers_version()
    if not version:
        return False

    parts = _parse_version(version)
    if len(parts) < 2:
        return False

    major, minor = parts[0], parts[1]

    if major == 4 and minor >= 57:
        return True
    if major >= 5:
        return True

    return False


def _is_transformers_compatible_for_qwen3_vl_perf() -> bool:
    """Check if transformers version can carry the Qwen3-VL performance patches (4.57.x).

    Qwen3-VL was added in transformers 4.57. All releases of the 4.57.x series
    (4.57.0 ~ 4.57.6, verified against PyPI) carry identical source for every
    function these patches replace or call, so an exact 4.57-series gate is
    sufficient. The 5.x series must be excluded: starting from 5.0.0 the
    relevant functions already diverged (e.g. get_rope_index gained the
    mm_token_type_ids argument), and in newer 5.x releases rot_pos_emb /
    fast_pos_embed_interpolate were removed entirely — applying the 4.57.1
    copies there would silently alter training semantics.
    """
    version = _get_transformers_version()
    if not version:
        return False

    parts = _parse_version(version)
    if len(parts) < 2:
        return False

    major, minor = parts[0], parts[1]

    if major == 4 and minor == 57:
        return True

    return False


def _is_transformers_compatible_for_flash_attention() -> bool:
    """FlashAttention patch provides mask caching (ATTN_MASK_NPU_CACHE).
    4.51.x/4.52.x: no caching in upstream, patch needed.
    4.53.x+: caching built-in, patch not needed.
    """
    version = _get_transformers_version()
    if not version:
        return False

    parts = _parse_version(version)
    if len(parts) < 2:
        return False

    major, minor = parts[0], parts[1]

    if major == 4 and minor in (51, 52):
        return True

    return False


def _is_qwen3_available() -> bool:
    try:
        importlib.import_module("transformers.models.qwen3.modeling_qwen3")
        return True
    except ImportError:
        return False


def _is_qwen3_vl_available() -> bool:
    try:
        importlib.import_module("transformers.models.qwen3_vl.modeling_qwen3_vl")
        return True
    except ImportError:
        return False


def _is_flash_attention_available() -> bool:
    try:
        importlib.import_module("transformers.modeling_flash_attention_utils")
        importlib.import_module("transformers.integrations.npu_flash_attention")
        return True
    except ImportError:
        return False


# =============================================================================
# Global State for Flash Attention
# =============================================================================

ATTN_MASK_NPU_CACHE = {}

TOP_LEFT_ALIGNED_CAUSAL_MASK_MODE = 2
DOWN_RIGHT_ALIGNED_CAUSAL_MASK_MODE = 3

SPARSE_MODE = int(os.getenv("NPU_FA2_SPARSE_MODE", default=str(DOWN_RIGHT_ALIGNED_CAUSAL_MASK_MODE)))


def get_attn_mask_npu(device):
    import torch

    if device not in ATTN_MASK_NPU_CACHE:
        ATTN_MASK_NPU_CACHE[device] = torch.triu(torch.ones([2048, 2048], device=device), diagonal=1).bool()
    return ATTN_MASK_NPU_CACHE[device]


# =============================================================================
# Qwen3 RMSNorm Patch
# =============================================================================


class Qwen3RMSNorm(Patch):
    """Replace Qwen3RMSNorm.forward with torch_npu.npu_rms_norm.

    Requirements: transformers >= 4.51.0 (including v5.x), torch_npu
    """

    name = "qwen3_rmsnorm"
    legacy_name = "qwen3_rmsnorm"
    target_module = "transformers.models.qwen3.modeling_qwen3"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_qwen3() and _is_qwen3_available()

    @staticmethod
    @with_imports("torch_npu")
    def forward(self, hidden_states):  # pylint: disable=bad-staticmethod-argument
        # pylint: disable=undefined-variable
        return torch_npu.npu_rms_norm(hidden_states, self.weight, epsilon=self.variance_epsilon)[0]  # noqa: F821

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm.forward",
                cls.forward,
                precheck=cls.precheck,
            ),
        ]


# =============================================================================
# Qwen3 RoPE Patch
# =============================================================================


class Qwen3RoPE(Patch):
    """Replace apply_rotary_pos_emb with torch_npu.npu_rotary_mul.

    v5 removed position_ids param but our patch doesn't use it, so compatible.

    Requirements: transformers >= 4.51.0 (including v5.x), torch_npu
    """

    name = "qwen3_rope"
    legacy_name = "qwen3_rope"
    target_module = "transformers.models.qwen3.modeling_qwen3"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_qwen3() and _is_qwen3_available()

    @staticmethod
    @with_imports("torch_npu")
    def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        # pylint: disable=undefined-variable
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        q_embed = torch_npu.npu_rotary_mul(q, cos, sin)  # noqa: F821
        k_embed = torch_npu.npu_rotary_mul(k, cos, sin)  # noqa: F821
        return q_embed, k_embed

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.models.qwen3.modeling_qwen3.apply_rotary_pos_emb",
                cls.apply_rotary_pos_emb,
                precheck=cls.precheck,
            ),
        ]


# =============================================================================
# Qwen3-VL Patches (activated when _is_qwen3_vl_available is True)
# =============================================================================


class Qwen3VLTextRMSNorm(Patch):
    """Replace Qwen3VLTextRMSNorm.forward with torch_npu.npu_rms_norm for Qwen3-VL text model.

    Requirements: transformers >= 4.57.0 (including v5.x), torch_npu
    """

    name = "qwen3vltext_rmsnorm"
    legacy_name = "qwen3vltext_rmsnorm"
    target_module = "transformers.models.qwen3_vl.modeling_qwen3_vl"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_qwen3_vl() and _is_qwen3_vl_available()

    @staticmethod
    @with_imports("torch_npu")
    def forward(self, hidden_states):  # pylint: disable=bad-staticmethod-argument
        # pylint: disable=undefined-variable
        return torch_npu.npu_rms_norm(hidden_states, self.weight, epsilon=self.variance_epsilon)[0]  # noqa: F821

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextRMSNorm.forward",
                cls.forward,
                precheck=cls.precheck,
            ),
        ]


class Qwen3VLRoPE(Patch):
    """Replace apply_rotary_pos_emb_vision with torch_npu.npu_rotary_mul for Qwen3-VL vision encoder.

    Requirements: transformers >= 4.57.0 (including v5.x), torch_npu
    """

    name = "qwen3_vl_rope_vision"
    legacy_name = "qwen3_vl_rope_vision"
    target_module = "transformers.models.qwen3_vl.modeling_qwen3_vl"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_qwen3_vl() and _is_qwen3_vl_available()

    @staticmethod
    @with_imports("torch_npu")
    def apply_rotary_pos_emb_vision(q, k, cos, sin):
        # pylint: disable=undefined-variable
        orig_q_dtype = q.dtype
        orig_k_dtype = k.dtype
        q, k = q.float(), k.float()
        cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
        q_embed = torch_npu.npu_rotary_mul(q, cos, sin)  # noqa: F821
        k_embed = torch_npu.npu_rotary_mul(k, cos, sin)  # noqa: F821
        q_embed = q_embed.to(orig_q_dtype)
        k_embed = k_embed.to(orig_k_dtype)
        return q_embed, k_embed

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.models.qwen3_vl.modeling_qwen3_vl.apply_rotary_pos_emb_vision",
                cls.apply_rotary_pos_emb_vision,
                precheck=cls.precheck,
            ),
        ]


class Qwen3VL_get_placeholder_mask(Patch):
    """Replace Qwen3VLModel.get_placeholder_mask with an NPU-optimized version.

    Requirements: transformers >= 4.57.0 (including v5.x)
    """

    name = "get_placeholder_mask"
    legacy_name = "get_placeholder_mask"
    target_module = "transformers.models.qwen3_vl.modeling_qwen3_vl"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_qwen3_vl() and _is_qwen3_vl_available()

    @staticmethod
    @with_imports("torch")
    def get_placeholder_mask(  # pylint: disable=bad-staticmethod-argument
        self,
        input_ids,
        inputs_embeds,
        image_features=None,
        video_features=None,
    ):
        # pylint: disable=undefined-variable
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.tensor(self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)  # noqa: F821
            )
            special_image_mask = special_image_mask.all(-1)
            special_video_mask = inputs_embeds == self.get_input_embeddings()(
                torch.tensor(self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)  # noqa: F821
            )
            special_video_mask = special_video_mask.all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id
            special_video_mask = input_ids == self.config.video_token_id

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if image_features is not None and special_image_mask.sum().item() != image_features.numel():
            raise ValueError(
                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {image_features.shape[0]}"
            )

        n_video_tokens = special_video_mask.sum()
        special_video_mask = special_video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if video_features is not None and special_video_mask.sum().item() != video_features.numel():
            raise ValueError(
                f"Videos features and video tokens do not match: tokens: {n_video_tokens}, features {video_features.shape[0]}"
            )

        return special_image_mask, special_video_mask

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLModel.get_placeholder_mask",
                cls.get_placeholder_mask,
                precheck=cls.precheck,
            ),
        ]


class Qwen3VLVisionPosEmbCache(Patch):
    """Cache the most recent rotary/patch positional embeddings per grid_thw key.

    Qwen3VLVisionModel.rot_pos_emb and fast_pos_embed_interpolate rebuild the full
    positional embedding tables on every call. When grid_thw is constant across
    steps (fixed resolution / frame count), this is pure waste; when it varies
    (multi-resolution or variable-frame batches), an unbounded dict cache would
    grow device memory monotonically. Caching only the most recent (key, value)
    bounds memory to one entry while still hitting the cache every step for
    constant-grid workloads.

    fast_pos_embed_interpolate only caches when pos_embed is frozen
    (requires_grad=False): a trainable pos embed would make a cached tensor part
    of a stale autograd graph.

    The cached tensor is a plain instance attribute, so model migrations
    (.to()/.half() etc.) neither move nor clear it; cache hits are therefore
    additionally validated against the current device/dtype of the module
    anchor (rotary inv_freq buffer / pos_embed weight) and miss after any
    migration.

    Requirements: transformers 4.57.x
    """

    name = "qwen3_vl_vision_pos_emb_cache"
    legacy_name = "qwen3_vl_vision_pos_emb_cache"
    target_module = "transformers.models.qwen3_vl.modeling_qwen3_vl"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_qwen3_vl_perf() and _is_qwen3_vl_available()

    @staticmethod
    @with_imports("torch")
    def rot_pos_emb(self, grid_thw):  # pylint: disable=bad-staticmethod-argument
        merge_size = self.spatial_merge_size

        _key = tuple(grid_thw.detach().cpu().flatten().tolist())
        _cache = getattr(self, "_rot_pos_emb_cache", None)
        # the cache is a plain instance attribute: .to()/.half() neither migrates
        # nor clears it, so validate device/dtype against the rotary anchor to
        # avoid returning a stale-device/dtype tensor after model migration
        if (
            _cache is not None
            and _cache[0] == _key
            and _cache[1].device == self.rotary_pos_emb.inv_freq.device
            and _cache[1].dtype == self.rotary_pos_emb.inv_freq.dtype
        ):
            return _cache[1].clone()

        # only cache the most recent grid key to bound memory growth

        max_hw = int(grid_thw[:, 1:].max().item())
        freq_table = self.rotary_pos_emb(max_hw)  # (max_hw, dim // 2)
        device = freq_table.device

        total_tokens = int(torch.prod(grid_thw, dim=1).sum().item())  # noqa: F821
        pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)  # noqa: F821

        offset = 0
        for num_frames, height, width in grid_thw:
            merged_h, merged_w = height // merge_size, width // merge_size

            block_rows = torch.arange(merged_h, device=device)  # noqa: F821 # block row indices
            block_cols = torch.arange(merged_w, device=device)  # noqa: F821 # block col indices
            intra_row = torch.arange(merge_size, device=device)  # noqa: F821 # intra-block row offsets
            intra_col = torch.arange(merge_size, device=device)  # noqa: F821 # intra-block col offsets

            # Compute full-resolution positions
            row_idx = block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
            col_idx = block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]

            row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
            col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)

            coords = torch.stack((row_idx, col_idx), dim=-1)  # noqa: F821

            if num_frames > 1:
                coords = coords.repeat(num_frames, 1)

            num_tokens = coords.shape[0]
            pos_ids[offset : offset + num_tokens] = coords
            offset += num_tokens

        embeddings = freq_table[pos_ids]  # lookup rotary embeddings
        embeddings = embeddings.flatten(1)
        self._rot_pos_emb_cache = (_key, embeddings)
        return embeddings

    @staticmethod
    @with_imports("torch")
    def fast_pos_embed_interpolate(self, grid_thw):  # pylint: disable=bad-staticmethod-argument
        _cache, _key = None, None
        if not self.pos_embed.weight.requires_grad:
            _key = tuple(grid_thw.detach().cpu().flatten().tolist())
            _cache = getattr(self, "_fast_pos_embed_cache", None)
            # validate device/dtype against pos_embed.weight: the cache is a
            # plain instance attribute that .to()/.half() does not migrate or
            # clear, so a stale entry must miss after model migration
            if (
                _cache is not None
                and _cache[0] == _key
                and _cache[1].device == self.pos_embed.weight.device
                and _cache[1].dtype == self.pos_embed.weight.dtype
            ):
                return _cache[1].clone()

            # only cache the most recent grid key to bound memory growth

        grid_ts, grid_hs, grid_ws = grid_thw[:, 0], grid_thw[:, 1], grid_thw[:, 2]

        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]

        for t, h, w in zip(grid_ts, grid_hs, grid_ws):
            h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h)  # noqa: F821
            w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w)  # noqa: F821

            h_idxs_floor = h_idxs.int()
            w_idxs_floor = w_idxs.int()
            h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
            w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)

            dh = h_idxs - h_idxs_floor
            dw = w_idxs - w_idxs_floor

            base_h = h_idxs_floor * self.num_grid_per_side
            base_h_ceil = h_idxs_ceil * self.num_grid_per_side

            indices = [
                (base_h[None].T + w_idxs_floor[None]).flatten(),
                (base_h[None].T + w_idxs_ceil[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
            ]

            weights = [
                ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                ((1 - dh)[None].T * dw[None]).flatten(),
                (dh[None].T * (1 - dw)[None]).flatten(),
                (dh[None].T * dw[None]).flatten(),
            ]

            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())

        idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=self.pos_embed.weight.device)  # noqa: F821
        # noqa 注释须与报错行同行:F821 报在 torch.tensor( 所在行而非参数行
        weight_tensor = torch.tensor(  # noqa: F821
            weight_list,
            dtype=self.pos_embed.weight.dtype,
            device=self.pos_embed.weight.device,
        )
        pos_embeds = self.pos_embed(idx_tensor) * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])

        patch_pos_embeds_permute = []
        merge_size = self.config.spatial_merge_size
        for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
            pos_embed = pos_embed.repeat(t, 1)
            pos_embed = (
                pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
                .permute(0, 1, 3, 2, 4, 5)
                .flatten(0, 4)
            )
            patch_pos_embeds_permute.append(pos_embed)
        patch_pos_embeds = torch.cat(patch_pos_embeds_permute)  # noqa: F821
        if _key is not None:
            self._fast_pos_embed_cache = (_key, patch_pos_embeds)
        return patch_pos_embeds

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        target = "transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel"
        return [
            AtomicPatch(f"{target}.rot_pos_emb", cls.rot_pos_emb, precheck=cls.precheck),
            AtomicPatch(f"{target}.fast_pos_embed_interpolate", cls.fast_pos_embed_interpolate, precheck=cls.precheck),
        ]


class Qwen3VLGetRopeIndexNumpy(Patch):
    """Replace Qwen3VLModel.get_rope_index with a NumPy CPU implementation.

    The upstream implementation builds mrope position ids with a per-sample
    Python loop of small torch ops on the input device. On NPU every
    ``.item()`` / ``tolist()`` in that loop forces a device sync, so building
    position ids dominates the vision-tower step time. Doing the same indexing
    in NumPy on CPU and copying the final (3, bsz, seq_len) int64 tensor to the
    device once removes all per-token device synchronization. Semantics are
    identical to the upstream torch version (verified against v4.57.1).

    Requirements: transformers 4.57.x
    """

    name = "qwen3_vl_get_rope_index_numpy"
    legacy_name = "qwen3_vl_get_rope_index_numpy"
    target_module = "transformers.models.qwen3_vl.modeling_qwen3_vl"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_qwen3_vl_perf() and _is_qwen3_vl_available()

    @staticmethod
    @with_imports("torch", "numpy")
    def get_rope_index(  # pylint: disable=bad-staticmethod-argument
        self,
        input_ids=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
    ):
        """Different from the original implementation, Qwen3VL use timestamps rather than absolute time position ids."""

        # Since we use timestamps to seperate videos, like <t1> <vision_start> <frame1> <vision_end> <t2> <vision_start> <frame2> <vision_end>, the video_grid_thw should also be split
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)  # noqa: F821
            video_grid_thw[:, 0] = 1

        spatial_merge_size = self.config.vision_config.spatial_merge_size
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id
        mrope_position_deltas = []
        if input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
            device = input_ids.device
            ids_np = input_ids.detach().cpu().numpy()
            mask_np = (
                numpy.ones_like(ids_np)  # noqa: F821
                if attention_mask is None
                else attention_mask.detach().cpu().numpy()
            )
            img_thw_np = image_grid_thw.detach().cpu().numpy() if image_grid_thw is not None else None
            vid_thw_np = video_grid_thw.detach().cpu().numpy() if video_grid_thw is not None else None

            bsz, seq_len = ids_np.shape
            position_ids_np = numpy.ones((3, bsz, seq_len), dtype=numpy.int64)  # noqa: F821

            image_index, video_index = 0, 0
            for i in range(bsz):
                tokens = ids_np[i][mask_np[i] == 1]
                vision_start_indices = numpy.argwhere(tokens == vision_start_token_id).ravel()  # noqa: F821
                vision_tokens = (
                    tokens[vision_start_indices + 1]
                    if vision_start_indices.size
                    else numpy.array([], dtype=numpy.int64)  # noqa: F821
                )
                image_nums = int((vision_tokens == image_token_id).sum())
                video_nums = int((vision_tokens == video_token_id).sum())

                tokens_list = tokens.tolist()
                llm_pos_ids_list = []
                st = 0
                remain_images, remain_videos = image_nums, video_nums
                for _ in range(image_nums + video_nums):
                    if image_token_id in tokens_list and remain_images > 0:
                        ed_image = tokens_list.index(image_token_id, st)
                    else:
                        ed_image = len(tokens_list) + 1
                    if video_token_id in tokens_list and remain_videos > 0:
                        ed_video = tokens_list.index(video_token_id, st)
                    else:
                        ed_video = len(tokens_list) + 1
                    if ed_image < ed_video:
                        t, h, w = img_thw_np[image_index]
                        image_index += 1
                        remain_images -= 1
                        ed = ed_image
                    else:
                        t, h, w = vid_thw_np[video_index]
                        video_index += 1
                        remain_videos -= 1
                        ed = ed_video
                    llm_grid_t, llm_grid_h, llm_grid_w = (
                        int(t),
                        int(h) // spatial_merge_size,
                        int(w) // spatial_merge_size,
                    )
                    text_len = ed - st

                    st_idx = int(llm_pos_ids_list[-1].max()) + 1 if len(llm_pos_ids_list) > 0 else 0
                    llm_pos_ids_list.append(
                        numpy.broadcast_to(numpy.arange(text_len).reshape(1, -1) + st_idx, (3, text_len))  # noqa: F821
                    )

                    # t_index is always 0 because llm_grid_t is always 1 (we use timestamps to encode the temporal information for videos)
                    t_index = numpy.repeat(numpy.arange(llm_grid_t), llm_grid_h * llm_grid_w)  # noqa: F821
                    h_index = numpy.tile(numpy.repeat(numpy.arange(llm_grid_h), llm_grid_w), llm_grid_t)  # noqa: F821
                    w_index = numpy.tile(numpy.arange(llm_grid_w), llm_grid_t * llm_grid_h)  # noqa: F821
                    llm_pos_ids_list.append(numpy.stack([t_index, h_index, w_index]) + text_len + st_idx)  # noqa: F821
                    st = ed + llm_grid_t * llm_grid_h * llm_grid_w

                if st < len(tokens_list):
                    st_idx = int(llm_pos_ids_list[-1].max()) + 1 if len(llm_pos_ids_list) > 0 else 0
                    text_len = len(tokens_list) - st
                    llm_pos_ids_list.append(
                        numpy.broadcast_to(numpy.arange(text_len).reshape(1, -1) + st_idx, (3, text_len))  # noqa: F821
                    )

                llm_positions = numpy.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)  # noqa: F821
                position_ids_np[:, i, mask_np[i] == 1] = llm_positions
                mrope_position_deltas.append(int(llm_positions.max()) + 1 - seq_len)

            position_ids = torch.tensor(position_ids_np, dtype=torch.long, device=device)  # noqa: F821
            mrope_position_deltas = torch.tensor(mrope_position_deltas, dtype=torch.long, device=device).unsqueeze(1)  # noqa: F821
            return position_ids, mrope_position_deltas
        else:
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
                max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
                mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[-1]
            else:
                position_ids = (
                    torch.arange(input_ids.shape[1], device=input_ids.device)  # noqa: F821
                    .view(1, 1, -1)
                    .expand(3, input_ids.shape[0], -1)
                )
                mrope_position_deltas = torch.zeros(  # noqa: F821
                    [input_ids.shape[0], 1],
                    device=input_ids.device,
                    dtype=input_ids.dtype,
                )

            return position_ids, mrope_position_deltas

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLModel.get_rope_index",
                cls.get_rope_index,
                precheck=cls.precheck,
            ),
        ]


class Qwen3VLEmbedsIndexPut(Patch):
    """Replace masked_scatter with index_put when merging image/video embeds in Qwen3VLModel.forward.

    Upstream merges visual features into inputs_embeds with Tensor.masked_scatter,
    which is not supported (or falls back to a slow path) on Ascend NPU.
    index_put on the flattened token positions is equivalent: the placeholder
    mask selects exactly the visual token rows, in order, which is what
    masked_scatter fills row-by-row.

    Body copied verbatim from transformers v4.57.1 Qwen3VLModel.forward except
    the two masked_scatter call sites.

    Requirements: transformers 4.57.x
    """

    name = "qwen3_vl_embeds_index_put"
    legacy_name = "qwen3_vl_embeds_index_put"
    target_module = "transformers.models.qwen3_vl.modeling_qwen3_vl"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_qwen3_vl_perf() and _is_qwen3_vl_available()

    @staticmethod
    @with_imports(
        "torch",
        ("transformers.models.qwen3_vl.modeling_qwen3_vl", "is_torchdynamo_compiling", "Qwen3VLModelOutputWithPast"),
    )
    def forward(  # pylint: disable=bad-staticmethod-argument
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        cache_position=None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_mask = None
        video_mask = None

        if pixel_values is not None:
            image_embeds, deepstack_image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)  # noqa: F821
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            # masked_scatter is unsupported/slow on NPU; index_put on the token
            # positions is equivalent because the mask selects the visual rows in order
            token_pos = image_mask[..., 0].reshape(-1).nonzero(as_tuple=True)[0]
            inputs_embeds = (
                inputs_embeds.reshape(-1, image_embeds.shape[-1])
                .index_put((token_pos,), image_embeds)
                .reshape(inputs_embeds.shape)
            )

        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)  # noqa: F821
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            token_pos = video_mask[..., 0].reshape(-1).nonzero(as_tuple=True)[0]
            inputs_embeds = (
                inputs_embeds.reshape(-1, video_embeds.shape[-1])
                .index_put((token_pos,), video_embeds)
                .reshape(inputs_embeds.shape)
            )

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            # aggregate visual_pos_masks and deepstack_visual_embeds
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask = video_mask[..., 0]
            visual_pos_masks = video_mask
            deepstack_visual_embeds = deepstack_video_embeds

        if position_ids is None:
            attention_mask_tensor = (
                attention_mask if not isinstance(attention_mask, dict) else attention_mask["full_attention"]
            )
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = torch.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)  # noqa: F821
                # Only apply conversion for floating point tensors (inverted masks)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min  # noqa: F821
                    attention_mask_tensor = (1.0 - attention_mask_tensor).int()

            # Calculate RoPE index once per generation in the pre-fill stage only.
            # When compiling, we can't check tensor values thus we check only input length
            # It is safe to assume that `length!=1` means we're in pre-fill because compiled
            # models currently cannot do asssisted decoding
            prefill_compiled_stage = is_torchdynamo_compiling() and (  # noqa: F821
                (input_ids is not None and input_ids.shape[1] != 1)
                or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
            )
            prefill_noncompiled_stage = not is_torchdynamo_compiling() and (  # noqa: F821
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (prefill_compiled_stage or prefill_noncompiled_stage) or self.rope_deltas is None:
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask=attention_mask_tensor,
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device) if cache_position is not None else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)  # noqa: F821
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )

        return Qwen3VLModelOutputWithPast(  # noqa: F821
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            rope_deltas=self.rope_deltas,
        )

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLModel.forward",
                cls.forward,
                precheck=cls.precheck,
            ),
        ]


class BaseImageProcessorFast_preprocess(Patch):
    """Override BaseImageProcessorFast.preprocess to force device to NPU.

    Requirements: transformers == 4.57.0
    """

    name = "preprocess"
    legacy_name = "preprocess"
    target_module = "transformers.image_processing_utils_fast"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_preprocess() and _is_qwen3_vl_available()

    @staticmethod
    @with_imports("os", "transformers")
    def preprocess(self, images, *args, **kwargs):  # pylint: disable=bad-staticmethod-argument
        # pylint: disable-next=undefined-variable
        @transformers.utils.auto_docstring  # noqa: F821
        # pylint: disable=undefined-variable
        def preprocess_auto(self, images, *args, **kwargs):
            # args are not validated, but their order in the `preprocess` and `_preprocess` signatures must be the same
            transformers.image_utils.validate_kwargs(  # noqa: F821
                captured_kwargs=kwargs.keys(), valid_processor_keys=self._valid_kwargs_names
            )
            # Set default kwargs from self. This ensures that if a kwarg is not provided
            # by the user, it gets its default value from the instance, or is set to None.
            for kwarg_name in self._valid_kwargs_names:
                kwargs.setdefault(kwarg_name, getattr(self, kwarg_name, None))
            # Extract parameters that are only used for preparing the input images
            do_convert_rgb = kwargs.pop("do_convert_rgb")
            input_data_format = kwargs.pop("input_data_format")
            device = kwargs.pop("device")

            local_rank = int(os.environ["LOCAL_RANK"])  # noqa: F821
            device = f"npu:{local_rank}"

            # Update kwargs that need further processing before being validated
            kwargs = self._further_process_kwargs(**kwargs)

            # Validate kwargs
            self._validate_preprocess_kwargs(**kwargs)

            # Pop kwargs that are not needed in _preprocess
            kwargs.pop("data_format")

            return self._preprocess_image_like_inputs(
                images,
                *args,
                do_convert_rgb=do_convert_rgb,
                input_data_format=input_data_format,
                device=device,
                **kwargs,
            )

        return preprocess_auto(self, images, *args, **kwargs)

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.image_processing_utils_fast.BaseImageProcessorFast.preprocess",
                cls.preprocess,
                precheck=cls.precheck,
            ),
        ]


class Qwen2VL_preprocess(Patch):
    """Replace Qwen2VLImageProcessorFast._preprocess with an NPU-optimized version.

    Requirements: transformers == 4.57.0
    """

    name = "_preprocess"
    legacy_name = "_preprocess"
    target_module = "transformers.models.qwen2_vl.image_processing_qwen2_vl_fast"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_preprocess() and _is_qwen3_vl_available()

    @staticmethod
    @with_imports("torch", "transformers")
    def _preprocess(  # pylint: disable=bad-staticmethod-argument
        self,
        images,
        do_resize,
        size,
        interpolation,
        do_rescale,
        rescale_factor,
        do_normalize,
        image_mean,
        image_std,
        patch_size,
        temporal_patch_size,
        merge_size,
        disable_grouping,
        return_tensors,
        **kwargs,
    ):
        # Group images by size for batched resizing
        # pylint: disable=undefined-variable
        grouped_images, grouped_images_index = transformers.image_processing_utils_fast.group_images_by_shape(  # noqa: F821
            images, disable_grouping=disable_grouping
        )
        resized_images_grouped = {}
        for shape, stacked_images in grouped_images.items():
            height, width = stacked_images.shape[-2:]
            if do_resize:
                resized_height, resized_width = transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize(  # noqa: F821
                    height,
                    width,
                    factor=patch_size * merge_size,
                    min_pixels=size["shortest_edge"],
                    max_pixels=size["longest_edge"],
                )
                stacked_images = self.resize(
                    image=stacked_images,
                    size=transformers.image_utils.SizeDict(height=resized_height, width=resized_width),  # noqa: F821
                    interpolation=interpolation,
                )
            resized_images_grouped[shape] = stacked_images
        resized_images = transformers.image_processing_utils_fast.reorder_images(  # noqa: F821
            resized_images_grouped, grouped_images_index
        )

        # Group images by size for further processing
        # Needed in case do_resize is False, or resize returns images with different sizes
        grouped_images, grouped_images_index = transformers.image_processing_utils_fast.group_images_by_shape(  # noqa: F821
            resized_images, disable_grouping=disable_grouping
        )
        processed_images_grouped = {}
        processed_grids = {}
        for shape, stacked_images in grouped_images.items():
            resized_height, resized_width = stacked_images.shape[-2:]
            # Fused rescale and normalize
            patches = self.rescale_and_normalize(
                stacked_images, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            if patches.ndim == 4:
                # add a temporal dimension if we have images
                patches = patches.unsqueeze(1)
            if patches.shape[1] % temporal_patch_size != 0:
                repeats = patches[:, -1:].repeat(1, temporal_patch_size - 1, 1, 1, 1)
                patches = torch.cat([patches, repeats], dim=1)  # noqa: F821
            batch_size, grid_t, channel = patches.shape[:3]
            grid_t = grid_t // temporal_patch_size
            grid_h, grid_w = resized_height // patch_size, resized_width // patch_size

            tmp1 = patches.view(
                batch_size,
                grid_t,
                temporal_patch_size
                * channel
                * (grid_h // merge_size)
                * merge_size
                * patch_size
                * (grid_w // merge_size)
                * merge_size,
                patch_size,
            ).permute(0, 1, 3, 2)
            tmp2 = tmp1.reshape(
                batch_size * grid_t * patch_size,
                temporal_patch_size,
                channel,
                grid_h // merge_size,
                merge_size,
                patch_size,
                grid_w // merge_size,
                merge_size,
            ).permute(0, 3, 6, 4, 7, 2, 1, 5)
            tmp3 = tmp2.reshape(
                batch_size * grid_t * patch_size, grid_h * grid_w, channel * temporal_patch_size * patch_size
            )
            tmp4 = tmp3.view(
                batch_size, grid_t, patch_size, grid_h * grid_w, channel * temporal_patch_size * patch_size
            ).permute(0, 1, 3, 4, 2)
            flatten_patches = tmp4.reshape(
                batch_size,
                grid_t * grid_h * grid_w,
                channel * temporal_patch_size * patch_size * patch_size,
            )

            processed_images_grouped[shape] = flatten_patches
            processed_grids[shape] = [[grid_t, grid_h, grid_w]] * batch_size

        processed_images = transformers.image_processing_utils_fast.reorder_images(  # noqa: F821
            processed_images_grouped, grouped_images_index
        )
        processed_grids = transformers.image_processing_utils_fast.reorder_images(processed_grids, grouped_images_index)  # noqa: F821
        pixel_values = torch.cat(processed_images, dim=0)  # noqa: F821
        image_grid_thw = torch.tensor(processed_grids)  # noqa: F821

        return transformers.BatchFeature(  # noqa: F821
            data={"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}, tensor_type=return_tensors
        )

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.models.qwen2_vl.image_processing_qwen2_vl_fast.Qwen2VLImageProcessorFast._preprocess",
                cls._preprocess,
                precheck=cls.precheck,
            ),
        ]


# =============================================================================
# Flash Attention Patches
# =============================================================================


class FlashAttention(Patch):
    """Replace flash_attn_func with torch_npu.npu_fusion_attention, adding mask caching.

    4.51.x/4.52.x: upstream creates mask on every call, patch adds caching.
    4.53.x+: upstream already caches mask, patch not needed.

    Requirements: transformers >= 4.51.0, < 4.53.0, torch_npu
    """

    name = "flash_attention"
    legacy_name = "flash_attention"
    target_module = "transformers.integrations.npu_flash_attention"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_flash_attention() and _is_flash_attention_available()

    @staticmethod
    @with_imports("torch_npu", "torch")
    def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
        # pylint: disable=undefined-variable
        keep_prob = 1.0 - dropout_p

        if not causal:
            head_num = q.shape[2]
            output = torch_npu.npu_fusion_attention(  # noqa: F821
                q, k, v, head_num, "BSND", keep_prob=keep_prob, scale=softmax_scale
            )[0]
        else:
            attn_mask_npu = get_attn_mask_npu(q.device)
            head_num = q.shape[2]
            output = torch_npu.npu_fusion_attention(  # noqa: F821
                q,
                k,
                v,
                head_num,
                "BSND",
                keep_prob=keep_prob,
                scale=softmax_scale,
                atten_mask=attn_mask_npu,
                sparse_mode=SPARSE_MODE,
            )[0]

        return output

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.modeling_flash_attention_utils.flash_attn_func",
                cls.flash_attn_func,
                precheck=cls.precheck,
                aliases=[
                    "transformers.integrations.npu_flash_attention.flash_attn_func",
                    "transformers.integrations.npu_flash_attention.npu_flash_attn_func",
                    "transformers.modeling_flash_attention_utils.npu_flash_attn_func",
                ],
            ),
        ]


class FlashAttentionVarlen(Patch):
    """Replace flash_attn_varlen_func with torch_npu.npu_fusion_attention, adding mask caching.

    4.51.x/4.52.x: upstream creates mask on every call, patch adds caching.
    4.53.x+: upstream already caches mask, patch not needed.

    Requirements: transformers >= 4.51.0, < 4.53.0, torch_npu
    """

    name = "flash_attention_varlen"
    legacy_name = "flash_attention_varlen"
    target_module = "transformers.integrations.npu_flash_attention"

    @staticmethod
    def precheck() -> bool:
        return _is_transformers_compatible_for_flash_attention() and _is_flash_attention_available()

    @staticmethod
    @with_imports("torch_npu", "torch")
    def flash_attn_varlen_func(
        q, k, v, cu_seqlens_q, cu_seqlens_k, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs
    ):
        # pylint: disable=undefined-variable
        keep_prob = 1.0 - dropout_p

        if not causal:
            head_num = q.shape[1]
            output = torch_npu.npu_fusion_attention(  # noqa: F821
                q,
                k,
                v,
                head_num,
                pse=None,
                atten_mask=None,
                scale=softmax_scale,
                keep_prob=keep_prob,
                input_layout="TND",
                actual_seq_qlen=tuple(cu_seqlens_q[1:].cpu().numpy().tolist()),
                actual_seq_kvlen=tuple(cu_seqlens_k[1:].cpu().numpy().tolist()),
            )[0]
        else:
            attn_mask_npu = get_attn_mask_npu(q.device)
            head_num = q.shape[1]
            output = torch_npu.npu_fusion_attention(  # noqa: F821
                q,
                k,
                v,
                head_num,
                pse=None,
                padding_mask=None,
                atten_mask=attn_mask_npu,
                scale=softmax_scale,
                keep_prob=keep_prob,
                input_layout="TND",
                actual_seq_qlen=tuple(cu_seqlens_q[1:].cpu().numpy().tolist()),
                actual_seq_kvlen=tuple(cu_seqlens_k[1:].cpu().numpy().tolist()),
                sparse_mode=SPARSE_MODE,
            )[0]

        return output

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        return [
            AtomicPatch(
                "transformers.modeling_flash_attention_utils.flash_attn_varlen_func",
                cls.flash_attn_varlen_func,
                precheck=cls.precheck,
                aliases=[
                    "transformers.integrations.npu_flash_attention.flash_attn_varlen_func",
                    "transformers.integrations.npu_flash_attention.npu_flash_attn_varlen_func",
                    "transformers.modeling_flash_attention_utils.npu_flash_attn_varlen_func",
                ],
            ),
        ]


# =============================================================================
# Composite Patch
# =============================================================================


class TransformersNPU(Patch):
    """Composite patch: Qwen3RMSNorm + Qwen3RoPE (>=4.51.0) + Qwen3-VL patches (>=4.57.0) + FlashAttention (4.51.x/4.52.x).

    FlashAttention patches only apply to 4.51.x/4.52.x (4.53.x+ has built-in mask caching).
    Qwen3-VL patches activate when the Qwen3-VL model is available and transformers >= 4.57.0 (or 5.x).

    Requirements: transformers >= 4.51.0, torch_npu
    """

    name = "transformers_npu"
    legacy_name = "transformers_npu"
    target_module = "transformers"

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        all_patches = []
        if _is_qwen3_available():
            all_patches.extend(Qwen3RMSNorm.patches(options))
            all_patches.extend(Qwen3RoPE.patches(options))
        if _is_qwen3_vl_available():
            all_patches.extend(Qwen3VLTextRMSNorm.patches(options))
            all_patches.extend(Qwen3VLRoPE.patches(options))
            all_patches.extend(Qwen3VL_get_placeholder_mask.patches(options))
            all_patches.extend(BaseImageProcessorFast_preprocess.patches(options))
            all_patches.extend(Qwen2VL_preprocess.patches(options))
        if _is_flash_attention_available():
            all_patches.extend(FlashAttention.patches(options))
            all_patches.extend(FlashAttentionVarlen.patches(options))
        return all_patches


class QWen3VLNPU(Patch):
    name = "qwen3vl_npu"
    legacy_name = "qwen3vl_npu"
    target_module = "transformers"

    @classmethod
    def patches(cls, options=None) -> List[BasePatch]:
        all_patches = []
        if _is_qwen3_vl_available():
            all_patches.extend(Qwen3VLTextRMSNorm.patches(options))
            all_patches.extend(Qwen3VLRoPE.patches(options))
            all_patches.extend(Qwen3VL_get_placeholder_mask.patches(options))
            all_patches.extend(Qwen3VLVisionPosEmbCache.patches(options))
            all_patches.extend(Qwen3VLGetRopeIndexNumpy.patches(options))
            all_patches.extend(Qwen3VLEmbedsIndexPut.patches(options))
        return all_patches
