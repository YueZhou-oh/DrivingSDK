# Model Migration

Model migration refers to adapting an open-source autonomous driving model developed on the CUDA ecosystem to the Ascend NPU platform so that the model can complete training and inference on Ascend. Driving SDK provides two migration paths:

- **Traditional migration (manual code replacement)**: Modify the model source code directly, replace CUDA operators one by one, adapt distributed training, and adjust third-party library dependencies.
- **Advanced capability (automatic replacement with the One-Click Patcher)**: Runtime replacement based on Monkey Patch. It does not modify the original code, and a few lines of code complete the adaptation.

## Migration Paths at a Glance

The two migration paths differ in implementation principles and applicable scenarios as follows:

| Comparison Dimension | Traditional Migration (Manual Code Replacement) | One-Click Patcher |
|----------|--------------------------|--------------|
| Implementation principle | Modify the model source code directly | Runtime Monkey Patch with zero intrusion |
| Scope of changes | Changes are scattered across multiple files of the model source code | Migration code is centralized in an independent directory, and the original code stays untouched |
| Third-party library dependencies | You must recompile the code after modifying third-party libraries such as `mmcv` | Runtime replacement, with no recompilation required |
| Upgrade and maintenance | You must re-adapt the code after upstream updates | Patches are independent of the model code and can be reused |
| Applicable scenario | The model structure requires in-depth rework, or no ready-made patch is available for an operator | Standard CUDA operator replacement and common dependency handling |
| Barrier to adoption | High, requiring point-by-point investigation and modification | Low, ready to use after configuration |

The first part of this document (traditional migration) uses the BEVDet model as an example to demonstrate the complete manual migration process, and the second part (advanced capability) describes the quick usage of the One-Click Patcher.

## Traditional Migration: Manual Code Replacement

Traditional migration modifies the model source code directly. Typical operations include the following:

- Replace CUDA-specific operators with NPU implementations (or Driving SDK fused operators).
- Adapt distributed training interfaces (DDP) to the NPU version.
- Adjust third-party library version compatibility and remove CUDA-related code.
- Adapt to NPU operator constraints, such as the matmul dimension limit.

The following uses the BEVDet model as an example to demonstrate the complete traditional migration process.

### Why BEVDet Is Used as the Example

BEVDet is a 3D object detection model based on the bird's-eye view, and it is widely used in fields such as autonomous driving and intelligent transportation. Its migration process covers the typical steps of traditional migration, which helps you apply the same approach to other models:

| Migration Step | How It Appears in BEVDet |
|----------|-----------------|
| Operator replacement | Replace `bev_pool_v2` (CUDA) with `bev_pool_v3` from Driving SDK |
| Distributed adaptation | Adapt `MMDataParallel`/`MMDistributedDataParallel` to the NPU version |
| Third-party library compatibility | Adapt `mmcv` version compatibility and remove CUDA-related code |
| NPU constraint adaptation | Adapt to the fact that matmul does not support tensors with more than six dimensions |

After the migration is complete and the model runs properly on the NPU, see [Model Optimization](./model_optimization.md) to further optimize model performance.

### Environment and Dependency Preparation

1. **Reference implementation**

    - Original implementation: `https://github.com/HuangJunJie2017/BEVDet.git`, commit_id=`58c2587a8f89a1927926f0bdb6cde2917c91a9a5`
    - Implementation adapted for the Ascend AI processor: `https://gitcode.com/Ascend/DrivingSDK.git`, code_path=`model_examples/BEVDet`

2. **Install model dependencies**

    Autonomous driving models are currently configured mainly with PyTorch 2.1, and the following uses PyTorch 2.1 as an example. Create a `requirements.txt` file and add the following dependencies and versions:

    ```python
    setuptools==65.7.0
    torchvision==0.16.0
    nuscenes-devkit==1.1.11
    numba==0.58.1
    numpy==1.23.1
    lyft_dataset_sdk
    scikit-image
    trimesh==2.35.39
    tensorboard
    networkx
    attrs
    decorator
    sympy
    cffi
    pyyaml
    pathlib2
    psutil
    protobuf==4.25.0
    scipy
    requests
    absl-py
    yapf
    mmdet==2.28.2
    mmsegmentation==0.30.0
    ninja
    ```

    Install them by running `pip install -r requirements.txt`.

3. **Compile and install mmcv**

    mmcv 1.7.2 supports the NPU, and you need to manually download the code and compile it from source:

    ```python
    git clone -b 1.x https://github.com/open-mmlab/mmcv.git
    ```

    To adapt to PyTorch 2.x, modify line 159 of `mmcv/mmcv/parallel/distributed.py`. The original code is as follows:

    ```python
    module_to_run = self._replicated_tensor_module if self._use_replicated_tensor_module else self.module
    ```

    Replace it with the following code:

    ```python
    module_to_run = self.module
    ```

    Go to the mmcv root directory and run the following command to compile and install it:

    ```python
    MMCV_WITH_OPS=1 FORCE_NPU=1 python setup.py install
    ```

### Migration Adaptation

> [!NOTE]
>
> The steps in this section only ensure that the model runs in the Ascend environment and do not involve performance optimization. After the migration is complete, see [Model Optimization](./model_optimization.md) if you need to improve performance.

1. **Download the official model source code and specify the commit ID**

    ```python
    git clone https://github.com/HuangJunJie2017/BEVDet.git
    cd BEVDet
    git checkout 58c2587a8f89a1927926f0bdb6cde2917c91a9a5
    ```

2. **Add automatic migration code to `tools/train.py` and `tools/test.py`**

    ```python
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
    ```

3. **Adapt DDP calls to the NPU version**

    Modify `tools/test.py` and change the original code:

    ```python
    from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
    ```

    to the following code:

    ```python
    from mmcv.device.npu import NPUDataParallel, NPUDistributedDataParallel
    ```

    Then change the original code:

    ```python
    model = MMDataParallel(model, device_ids=cfg.gpu_ids)
    …
    model = MMDistributedDataParallel(
    model.cuda(),
    ```

    to the following code:

    ```python
    model = NPUDataParallel(model.npu(), device_ids=cfg.gpu_ids)
    …
    model = NPUDistributedDataParallel(
    model.npu(),
    ```

    Modify `mmdet3d/apis/train.py` and change the original code:

    ```python
    from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
    ```

    to the following code:

    ```python
    from mmcv.device.npu import NPUDataParallel, NPUDistributedDataParallel
    ```

    Change the corresponding code in the file:

    ```python
    model = MMDistributedDataParallel(
    model = MMDataParallel(
    ```

    to the following code:

    ```python
    model = NPUDistributedDataParallel(
    model = NPUDataParallel(
    ```

4. **Adapt to PyTorch 2.1 and add the `--local-rank` parameter**

    In `tools/train.py` and `tools/test.py`, the original code is as follows:

    ```python
    parser.add_argument('--local_rank', type=int, default=0)
    ```

    Add the following code before it:

    ```python
    parser.add_argument('--local-rank', type=int, default=0)
    ```

5. **Remove CUDA-related code**

    Modify `mmdet3d/models/detectors/__init__.py` and change the original code:

    ```python
    from .bevdet import BEVDepth4D, BEVDet, BEVDet4D, BEVDetTRT, BEVStereo4D
    ```

    to the following code:

    ```python
    from .bevdet import BEVDepth4D, BEVDet, BEVDet4D, BEVStereo4D
    ```

    Comment out the original code:

    ```python
    from .dal import DAL
    ```

    Change the original code:

    ```python
    all = [
    'Base3DDetector', 'VoxelNet', 'DynamicVoxelNet', 'MVXTwoStageDetector',
    'DynamicMVXFasterRCNN', 'MVXFasterRCNN', 'PartA2', 'VoteNet', 'H3DNet',
    'CenterPoint', 'SSD3DNet', 'ImVoteNet', 'SingleStageMono3DDetector',
    'FCOSMono3D', 'ImVoxelNet', 'GroupFree3DNet', 'PointRCNN', 'SMOKEMono3D',
    'MinkSingleStage3DDetector', 'SASSD', 'BEVDet', 'BEVDet4D', 'BEVDepth4D',
    'BEVDetTRT', 'BEVStereo4D', 'BEVStereo4DOCC'
    ]
    ```

    to the following code:

    ```python
    all = [
    'Base3DDetector', 'VoxelNet', 'DynamicVoxelNet', 'MVXTwoStageDetector',
    'DynamicMVXFasterRCNN', 'MVXFasterRCNN', 'PartA2', 'VoteNet', 'H3DNet',
    'CenterPoint', 'SSD3DNet', 'ImVoteNet', 'SingleStageMono3DDetector',
    'FCOSMono3D', 'ImVoxelNet', 'GroupFree3DNet', 'PointRCNN', 'SMOKEMono3D',
    'MinkSingleStage3DDetector', 'SASSD', 'BEVDet', 'BEVDet4D', 'BEVDepth4D',
    'BEVStereo4D', 'BEVStereo4DOCC'
    ]
    ```

    Modify `mmdet3d/models/detectors/bevdet.py` and delete or comment out the following code:

    ```python
    from mmdet3d.ops.bev_pool_v2.bev_pool import TRTBEVPoolv2
    …
    @DETECTORS.register_module()
    class BEVDetTRT(BEVDet):

        def result_serialize(self, outs):
            outs_ = []
            for out in outs:
                for key in ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']:
                    outs_.append(out[0][key])
            return outs_

        def result_deserialize(self, outs):
            outs_ = []
            keys = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']
            for head_id in range(len(outs) // 6):
                outs_head = [dict()]
                for kid, key in enumerate(keys):
                    outs_head[0][key] = outs[head_id * 6 + kid]
                outs_.append(outs_head)
            return outs_

        def forward(
            self,
            img,
            ranks_depth,
            ranks_feat,
            ranks_bev,
            interval_starts,
            interval_lengths,
        ):
            x = self.img_backbone(img)
            x = self.img_neck(x)
            x = self.img_view_transformer.depth_net(x)
            depth = x[:, :self.img_view_transformer.D].softmax(dim=1)
            tran_feat = x[:, self.img_view_transformer.D:(
                self.img_view_transformer.D +
                self.img_view_transformer.out_channels)]
            tran_feat = tran_feat.permute(0, 2, 3, 1)
            x = TRTBEVPoolv2.apply(depth.contiguous(), tran_feat.contiguous(),
                                ranks_depth, ranks_feat, ranks_bev,
                                interval_starts, interval_lengths)
            x = x.permute(0, 3, 1, 2).contiguous()
            bev_feat = self.bev_encoder(x)
            outs = self.pts_bbox_head([bev_feat])
            outs = self.result_serialize(outs)
            return outs

        def get_bev_pool_input(self, input):
            input = self.prepare_inputs(input)
            coor = self.img_view_transformer.get_lidar_coor(*input[1:7])
            return self.img_view_transformer.voxel_pooling_prepare_v2(coor)
    ```

6. **Adapt mmdet3d version compatibility**

    Modify `mmdet3d/__init__.py` and change the original code:

    ```python
    mmcv_maximum_version = '1.7.0'
    ```

    to the following code:

    ```python
    mmcv_maximum_version = '1.7.2'
    ```

    Comment out or delete the following original code:

    ```python
    import mmseg
    …
    mmseg_version = digit_version(mmseg.__version__)
    assert (mmseg_version >= digit_version(mmseg_minimum_version)
        and mmseg_version <= digit_version(mmseg_maximum_version)),
        f'MMSEG=={mmseg.__version__} is used but incompatible. '
        f'Please install mmseg>={mmseg_minimum_version}, '
        f'<={mmseg_maximum_version}.'
    ```

7. **Replace the BEV pooling operator with the Driving SDK version**

    In the original code, the `bev_pool_v2` operator is CUDA code, and you need to replace it with `bev_pool_v3` from the Driving SDK repository (an NPU-friendly implementation, as described in [Replacing Fused Operators](./model_optimization.md#replacing-fused-operators) in the [Model Optimization](./model_optimization.md) document). To install Driving SDK, see <https://gitcode.com/Ascend/DrivingSDK/blob/master/README_en.md>.

    Modify `mmdet3d/models/necks/view_transformer.py` and delete the original code:

    ```python
    from mmdet3d.ops.bev_pool_v2.bev_pool import bev_pool_v2
    ```

    Then add the import:

    ```python
    from mx_driving.point import bev_pool_v3
    ```

    In the `LSSViewTransformer` class, the original code of the `voxel_pooling_v2` function is as follows:

    ```python
    bev_feat = bev_pool_v2(depth, feat, ranks_depth,
            ranks_feat, ranks_bev,
            bev_feat_shape, interval_starts,
            interval_lengths)
    ```

    Replace it with:

    ```python
    bev_feat = bev_pool_v3(depth, feat, ranks_depth,
            ranks_feat, ranks_bev,
            bev_feat_shape)
    ```

    In the `LSSViewTransformer` class, the original code of the `view_transform_core` function is as follows:

    ```python
    bev_feat = bev_pool_v2(depth, feat, self.ranks_depth,
            self.ranks_feat, self.ranks_bev,
            bev_feat_shape, self.interval_starts,
            self.interval_lengths)
    ```

    Replace it with:

    ```python
    bev_feat = bev_pool_v3(depth, feat, self.ranks_depth,
            self.ranks_feat, self.ranks_bev,
            bev_feat_shape)
    ```

8. **Adapt to the matmul dimension limit**

    On the NPU, matmul does not support tensors with more than six dimensions. Therefore, you need to adapt the code. Replace the `get_lidar_coor` function of the `LSSViewTransformer` class in `mmdet3d/models/necks/view_transformer.py`:

    ```python
    def get_lidar_coor(self, sensor2ego, ego2global, cam2imgs, post_rots, post_trans, bda):
        """Calculate the locations of the frustum points in the lidar
        coordinate system.

        Args:
            rots (torch.Tensor): Rotation from camera coordinate system to
                lidar coordinate system in shape (B, N_cams, 3, 3).
            trans (torch.Tensor): Translation from camera coordinate system to
                lidar coordinate system in shape (B, N_cams, 3).
            cam2imgs (torch.Tensor): Camera intrinsic matrixes in shape
                (B, N_cams, 3, 3).
            post_rots (torch.Tensor): Rotation in camera coordinate system in
                shape (B, N_cams, 3, 3). It is derived from the image view
                augmentation.
            post_trans (torch.Tensor): Translation in camera coordinate system
                derived from image view augmentation in shape (B, N_cams, 3).

        Returns:
            torch.tensor: Point coordinates in shape
                (B, N_cams, D, ownsample, 3)
        """
        B, N, _, _ = sensor2ego.shape

        # Post-transformation
        # B x N x D x H x W x 3
        points = self.frustum.to(sensor2ego) - post_trans.view(B, N, 1, 1, 1, 3)
        B, N, D, H, W, _ = points.shape
        points = points.view(B, N, D*H*W, 3, 1)
        points = torch.inverse(post_rots).view(B, N, 1, 3, 3).matmul(points)

        # cam_to_ego
        points = torch.cat((points[..., :2, :] * points[..., 2:3, :], points[..., 2:3, :]), 3)
        combine = sensor2ego[:,:,:3,:3].matmul(torch.inverse(cam2imgs))
        points = combine.view(B, N, 1, 3, 3).matmul(points).squeeze(-1)
        points += sensor2ego[:,:,:3, 3].view(B, N, 1, 3)
        points = bda[:, :3, :3].view(B, 1, 1, 3, 3).matmul(
            points.unsqueeze(-1)).squeeze(-1)
        points += bda[:, :3, 3].view(B, 1, 1, 3)
        return points.view(B, N, D, H, W, 3)
    ```

After you complete the modifications, the BEVDet model can be trained on the NPU. This document provides only the specific steps for model adaptation and migration. For more detailed model training guidance, see the [BEVDet model documentation](../../../model_examples/BEVDet/README.md).

## Advanced Capability: One-Click Patcher

Driving SDK provides the One-Click Patcher capability for efficient and convenient model migration, enabling you to train your model on the Ascend NPU by adding just a few lines of code.

> [!NOTE]
>
> The following steps only guide you on how to quickly migrate models with the One-Click Patcher. For a quick-start guide to the One-Click Patcher, see [One-Click Patcher (Quick Start)](../features/patcher.md). For the underlying logic, implementation principles, and interface descriptions of each feature, see [One-Click Patcher (Feature Details)](../features/patcher_features.md).

### Minimal Usage

Add the following code at the **very top** of the training script (usually `train.py`), before all other `import` statements:

```python
# At the top of train.py
from mx_driving.patcher import default_patcher
default_patcher.apply()

# ↓↓↓ The following is an example of the original model code. Use your actual model, and you do not need to change a single character. ↓↓↓
import mmcv
import torch
from my_model import build_model
...
```

> [!NOTE]
>
> **Why place it at the very top?** The Patcher uses the Monkey Patch mechanism to replace the functions and classes of the target modules. If a target module is imported before `apply()` is called, the patch may not take effect correctly.
>
> **About the `torch`/`torch_npu` dependency:** The Patcher imports `torch` and `torch_npu` automatically. You do not need to import these modules manually before importing the Patcher.

After adding the code, run the model normally. If the model still has custom CUDA operators that are not covered, you can define a custom patch and add it to `default_patcher`. For the syntax, see [One-Click Patcher (Quick Start): Extending on Top of `default_patcher`](../features/patcher.md#extending-on-top-of-default_patcher).

## How to Choose Between the Two Paths

| Criterion | Recommended Path |
|----------|----------|
| The migration item is standard CUDA operator replacement, missing dependency handling, or a missing export | One-Click Patcher |
| You need in-depth rework of the model structure, such as replacing an entire network module | Traditional migration (manual code replacement) |
| No ready-made NPU patch is available for the operator, and you need fine-grained control over the implementation | Traditional migration (manual code replacement) |
| An existing model has been migrated in a similar manual way, and the changes are reusable | Traditional migration (manual code replacement) |

You are advised to follow this practice path:

- **First get the model running quickly with the One-Click Patcher**: For most models, the migration items center on operator replacement and dependency handling. The Patcher has a low cost and is reusable. Therefore, it is suitable as the first choice.
- **Then replace individual operators manually**: For modules that the Patcher does not cover or that require deep customization, supplement the migration in the traditional manual way. You can combine the two paths.
- **Traditional migration is better suited as a foundation for learning and troubleshooting**: If you understand each step of manual replacement, you can quickly locate the problem when the Patcher does not take effect.
