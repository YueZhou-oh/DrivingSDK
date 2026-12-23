# Copyright (c) 2026, Huawei Technologies.All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""knn_query 算子测试: golden 参考实现 + NPU kernel 精度对拍 + 边界用例。

golden 语义 (与 kernel 逐项对齐):
  - batch 归属: 线性扫描 new_offset, 查询点属于首个满足 pt < new_offset[i] 的 batch
  - 源点区间: start = 0 (首 batch) 或 offset[bt-1], end = offset[bt]
  - 距离: d2 = (dx² + dy²) + dz², fp32 逐步舍入, 无 FMA
  - top-k: 大根堆, 仅 d2 < 堆顶时替换 (同距先到先得, 按遍历顺序); 结束后原地堆排序升序
  - 哨兵: 未满位 idx=-1、dist2=1e10 (门面开方后为 1e5); 空 batch 输出全哨兵
  - 缺省回退: 仅当 new_xyz 与 new_offset 同时为 None 时一起回退为 xyz/offset;
    只传其一时抛 ValueError
  - golden 返回 (idx, dist2) (未开方); Python 门面返回 (idx, sqrt(dist2)),
    对拍时以 dist² 重建统一量纲; nsample ∈ [1,128]

对拍判据:
  - 主判据: idx 逐元素相等; 不一致时要求行内 idx 集合一致且 dist2 在容差内
    (RTOL=1e-5 / ATOL=1e-6)
  - dist2 逐值比对 + fp64 坐标重建交叉核验 + 非零断言, 防止"全零巧合"通过
  - 不变量: 行内升序、非哨兵 idx 落在查询点所属 batch 的源段、idx 与 dist2 哨兵配对

已知未覆盖:
  - n=0 (xyz 为空张量): 契约未定义
  - n 逼近 2^31-1: 受内存限制无法构造
"""

# 单文件包含 golden 参考实现与全部边界用例, 行数超过 pylint 默认上限。
# pylint: disable=too-many-lines

import os

import torch
from data_cache import golden_data_cache
from torch_npu.testing.testcase import TestCase, run_tests

import mx_driving

# ════════════════════════════════════════════════════════════════════════
# golden 参考实现 (与 kernel 独立实现, 作为对拍基准)
# ════════════════════════════════════════════════════════════════════════

_DEVICE = None
_HAS_NPU = False

try:
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available() and torch.npu.device_count() > 0
except ImportError:
    raise ImportError("torch_npu is not installed. Please install it first:\n  pip install torch_npu")


def _get_device() -> torch.device:
    global _DEVICE
    if _DEVICE is None:
        if not _HAS_NPU:
            _DEVICE = torch.device("cpu")
        else:
            device_id = int(os.environ.get("ASCEND_DEVICE_ID", "0"))
            torch.npu.set_device(device_id)
            _DEVICE = torch.device(f"npu:{device_id}")
    return _DEVICE


def _reheap(dist, idx, k):
    """逐机制复刻 reheap (大根堆下沉, dist/idx 同步交换)。

    严格 > 早退; dist[root] > dist[child] 不成立 (含相等) 即交换,
    tie 排列由堆机制决定, 与参考堆算法逐字节同构。
    """
    root = 0
    child = 1
    while child < k:
        if child + 1 < k and dist[child + 1] > dist[child]:
            child += 1
        if dist[root] > dist[child]:
            return
        dist[root], dist[child] = dist[child], dist[root]
        idx[root], idx[child] = idx[child], idx[root]
        root, child = child, child * 2 + 1


def _heap_topk(d2_list, start, nsample):
    """逐机制复刻主循环 + heap_sort。

    哨兵: dist=1e10 / idx=-1; 仅 d2 < 堆顶 严格小于替换;
    heap_sort i 从 k-1 到 1, 输出升序, 哨兵排尾。
    d2_list 为 fp32 精确值 (tolist 无精度损失), Python float 比较与 fp32 比较等价。
    """
    best_dist = [1e10] * nsample
    best_idx = [-1] * nsample
    for i, d2 in enumerate(d2_list):
        if d2 < best_dist[0]:
            best_dist[0] = d2
            best_idx[0] = start + i
            _reheap(best_dist, best_idx, nsample)
    for i in range(nsample - 1, 0, -1):
        best_dist[0], best_dist[i] = best_dist[i], best_dist[0]
        best_idx[0], best_idx[i] = best_idx[i], best_idx[0]
        _reheap(best_dist, best_idx, i)
    return best_idx, best_dist


# 大用例的 golden 为逐点 Python 堆循环, 按入参缓存结果; CI 通过 MXDRIVING_CACHE_PATH 跨运行复用。
@golden_data_cache(__file__)
def knn_query_golden(nsample, xyz, offset, new_xyz=None, new_offset=None):
    """KNN query golden (有 NPU 时在 NPU 上计算, 否则回退 CPU; 结果确定性)。

    Args:
        nsample: int, 近邻个数 k, 1 <= nsample <= 128 (越界 ValueError)。
        xyz: (n, 3) float32, 全 batch 拼接源点云。
        offset: (b,) int32/int64, 源点云累计 end 索引, offset[-1] == n。
        new_xyz: (m, 3) float32, 查询点; 仅当 new_offset 也为 None 时回退为 xyz/offset。
        new_offset: (b,) int32/int64, 查询点累计 end 索引, new_offset[-1] == m。

    Returns:
        (idx, dist2):
          idx:   (m, nsample) int32   NPU tensor, 全局源点索引, 按距离升序, 未满位 -1。
          dist2: (m, nsample) float32 NPU tensor, 平方欧氏距离 (未开方), 未满位 1e10。
    """
    nsample = int(nsample)
    if nsample < 1 or nsample > 128:
        raise ValueError(f"nsample must be in [1, 128], got {nsample}")
    device = _get_device()

    if xyz.dtype != torch.float32:
        raise ValueError(f"xyz must be float32, got {xyz.dtype}")
    xyz = xyz.to(device).contiguous()
    # 入口 .int() 口径 (offset/new_offset 统一转 int32)
    offset = offset.to(device).to(torch.int32).contiguous()

    if new_xyz is None and new_offset is None:  # 两值同时缺省才回退
        new_xyz, new_offset = xyz, offset
    elif new_xyz is None or new_offset is None:
        raise ValueError("new_xyz and new_offset must be both None or both provided.")
    if new_xyz.dtype != torch.float32:
        raise ValueError(f"new_xyz must be float32, got {new_xyz.dtype}")
    new_xyz = new_xyz.to(device).contiguous()
    new_offset = new_offset.to(device).to(torch.int32).contiguous()

    m = int(new_xyz.shape[0])
    off = offset.tolist()
    new_off = new_offset.tolist()

    idx_rows = []
    dist_rows = []
    for pt in range(m):
        bt = 0
        while pt >= new_off[bt]:  # 线性扫描定位所属 batch
            bt += 1
        start = 0 if bt == 0 else off[bt - 1]  # 首 batch 起点为 0
        end = off[bt]
        if end > start:
            # 逐 op 独立舍入, 加法结合序 (dx²+dy²)+dz², 无 FMA
            dx = new_xyz[pt, 0] - xyz[start:end, 0]
            dy = new_xyz[pt, 1] - xyz[start:end, 1]
            dz = new_xyz[pt, 2] - xyz[start:end, 2]
            d2 = dx * dx + dy * dy
            d2 = d2 + dz * dz
            row_idx, row_dist = _heap_topk(d2.tolist(), start, nsample)
        else:
            # 空 batch (start == end): 内层循环不执行, 输出全哨兵
            row_idx = [-1] * nsample
            row_dist = [1e10] * nsample
        idx_rows.append(row_idx)
        dist_rows.append(row_dist)

    if m == 0:
        idx = torch.empty((0, nsample), dtype=torch.int32, device=device)
        dist2 = torch.empty((0, nsample), dtype=torch.float32, device=device)
    else:
        idx = torch.tensor(idx_rows, dtype=torch.int32, device=device)
        dist2 = torch.tensor(dist_rows, dtype=torch.float32, device=device)
    return idx, dist2  # 未开方; sqrt 在 python 封装层


def _make_inputs(device):
    """构造典型输入 (b=2, n=2048, m=256, 云尺寸 1000/1048 不等, k=16)。

    CPU 固定种子生成后显式 .to(device): 跨设备/跨运行位级一致 (无随机性)。

    Returns:
        (args_list, kwargs_dict): args_list 按 knn_query_golden 签名顺序
        (nsample 为首个位置参数, 标量亦按位传递)。
    """
    dev = torch.device(device) if device is not None else _get_device()
    g = torch.Generator().manual_seed(0)
    cloud1 = torch.rand(1000, 3, generator=g) * 10
    cloud2 = torch.randn(1048, 3, generator=g)
    xyz = torch.cat([cloud1, cloud2], dim=0).contiguous()
    offset = torch.tensor([1000, 2048], dtype=torch.int32)
    new_xyz = xyz[:256].contiguous()
    new_offset = torch.tensor([128, 256], dtype=torch.int32)
    return [16, xyz.to(dev), offset.to(dev), new_xyz.to(dev), new_offset.to(dev)], {}


def _check_invariants(name, idx, dist2, xyz, new_xyz, off, new_off, nsample):
    """值域/结构不变量检查。"""
    m = idx.shape[0]
    assert idx.shape == (m, nsample) and dist2.shape == (m, nsample), f"{name}: shape"
    assert idx.dtype == torch.int32 and dist2.dtype == torch.float32, f"{name}: dtype"
    assert bool(torch.isfinite(dist2).all()), f"{name}: NaN/Inf in dist2"
    assert bool((dist2 >= 0).all()), f"{name}: dist2 < 0"
    # 哨兵一致性: idx==-1 ⟺ dist2==1e10 (fp32 1e10 精确可表示)
    is_sent = idx == -1
    is_1e10 = dist2 == 1e10
    assert bool((is_sent == is_1e10).all()), f"{name}: sentinel mismatch idx<->dist2"
    # 行内升序 (非降)
    assert bool((dist2[:, 1:] >= dist2[:, :-1]).all()), f"{name}: dist2 not ascending"
    # 成员性: 非哨兵 idx ∈ [start, end)
    for pt in range(m):
        bt = 0
        while pt >= new_off[bt]:
            bt += 1
        start = 0 if bt == 0 else off[bt - 1]
        end = off[bt]
        row = idx[pt].to(torch.int64)
        in_cloud = (row >= start) & (row < end)
        assert bool((in_cloud | (row == -1)).all()), f"{name}: pt {pt} idx out of cloud"
    # d2 一致性: dist2[pt,j] == ||new_xyz[pt] - xyz[idx[pt,j]]||² (float64 重算)
    if m > 0:
        flat = idx.reshape(-1).to(torch.int64)
        valid = flat >= 0
        if bool(valid.any()):
            gath = xyz.to(torch.float64)[flat[valid]]
            ref = new_xyz.to(torch.float64)[:, None, :].expand(m, nsample, 3).reshape(-1, 3)[valid]
            d2 = ((gath - ref) ** 2).sum(-1)
            got = dist2.reshape(-1).to(torch.float64)[valid]
            assert torch.allclose(d2, got, rtol=1e-5, atol=1e-3), f"{name}: d2 inconsistent"


def _validate():
    """golden 自校验: 已知解(按语义给出; 并列次序按参考堆排序推演) + 典型/泛化/稳定性 + cdist 独立口径交叉核验。"""
    device = _get_device()

    # -- 1. 已知解验证: 期望值不引用 golden 输出(并列次序按参考堆排序推演) --
    # KA1: tie(重复点 d2=49×2) + 未满位哨兵 + 多 batch; 选中集合由遍历序决定,
    # 并列输出次序 [4,3] 按参考堆排序推演(确定性回归, 非规格定义的独立真值)
    xyz = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [0, 2, 0], [3, 0, 0], [3, 0, 0], [0, 0, 4]], dtype=torch.float32, device=device
    )
    idx, dist2 = knn_query_golden(
        4,
        xyz,
        torch.tensor([3, 6], dtype=torch.int32, device=device),
        torch.tensor([[0, 0, 0], [10, 0, 0]], dtype=torch.float32, device=device),
        torch.tensor([1, 2], dtype=torch.int32, device=device),
    )
    assert idx.tolist() == [[0, 1, 2, -1], [4, 3, 5, -1]], f"KA1 idx: {idx.tolist()}"
    assert dist2.tolist() == [[0.0, 1.0, 4.0, 1e10], [49.0, 49.0, 116.0, 1e10]], f"KA1 dist2: {dist2.tolist()}"

    # KA2: 缺省回退 (new_xyz/new_offset 同时回退) + 自身 NN d2=0 + nsample=1 下界
    xyz = torch.tensor([[0, 0, 0], [1, 1, 1], [-1, 0, 0]], dtype=torch.float32, device=device)
    idx, dist2 = knn_query_golden(1, xyz, torch.tensor([3], dtype=torch.int32, device=device))
    assert idx.tolist() == [[0], [1], [2]], f"KA2 idx: {idx.tolist()}"
    assert dist2.tolist() == [[0.0], [0.0], [0.0]], f"KA2 dist2: {dist2.tolist()}"

    # KA2b: 只传 new_xyz/new_offset 之一 → 明确报错，不再静默回退
    try:
        knn_query_golden(1, xyz, torch.tensor([3], dtype=torch.int32, device=device), new_xyz=xyz)
        raise AssertionError("partial new_xyz must raise")
    except ValueError:
        pass
    try:
        knn_query_golden(
            1,
            xyz,
            torch.tensor([3], dtype=torch.int32, device=device),
            new_offset=torch.tensor([3], dtype=torch.int32, device=device),
        )
        raise AssertionError("partial new_offset must raise")
    except ValueError:
        pass

    # KA3: 空 batch (offset=[2,2,4]) 全哨兵行 + 未满位升序排尾
    xyz = torch.tensor([[0, 0, 0], [1, 0, 0], [5, 0, 0], [5, 1, 0]], dtype=torch.float32, device=device)
    idx, dist2 = knn_query_golden(
        3,
        xyz,
        torch.tensor([2, 2, 4], dtype=torch.int32, device=device),
        torch.tensor([[0, 0, 0], [99, 99, 99], [4, 0, 0]], dtype=torch.float32, device=device),
        torch.tensor([1, 2, 3], dtype=torch.int32, device=device),
    )
    assert idx.tolist() == [[0, 1, -1], [-1, -1, -1], [2, 3, -1]], f"KA3 idx: {idx.tolist()}"
    assert dist2.tolist() == [[0.0, 1.0, 1e10], [1e10, 1e10, 1e10], [1.0, 2.0, 1e10]], f"KA3 dist2: {dist2.tolist()}"

    # KA4: nsample 越界拒绝
    try:
        knn_query_golden(129, torch.zeros(1, 3, device=device), torch.tensor([1], dtype=torch.int32, device=device))
        raise AssertionError("nsample=129 must raise")
    except ValueError:
        pass

    # -- 2. 典型 case 验证 --
    args, kwargs = _make_inputs(device)
    nsample, xyz, offset, new_xyz, new_offset = args
    idx, dist2 = knn_query_golden(*args, **kwargs)
    _check_invariants("P0", idx, dist2, xyz, new_xyz, offset.tolist(), new_offset.tolist(), nsample)

    # -- 3. 泛化 case 验证 (nsample 边界 1/128, b=1/3, m=1) --
    g = torch.Generator().manual_seed(1)
    for name, n, b_sizes, m_sizes, k in [
        ("gen1 k=1 下界", 512, [512], [64], 1),
        ("gen2 k=128 上界", 2048, [2048], [16], 128),
        ("gen3 b=3", 400, [100, 250, 400], [50, 120, 192], 8),
        ("gen4 m=1 单点", 300, [300], [1], 10),
    ]:
        xyz = torch.randn(n, 3, generator=g).to(device).contiguous()
        offset = torch.tensor([sum(b_sizes[: i + 1]) for i in range(len(b_sizes))], dtype=torch.int32, device=device)
        m = m_sizes[-1]
        new_xyz = xyz[:: max(n // m, 1)][:m].contiguous() if n >= m else xyz.contiguous()
        new_offset = torch.tensor(
            [sum(m_sizes[: i + 1]) for i in range(len(m_sizes))], dtype=torch.int32, device=device
        )
        idx, dist2 = knn_query_golden(k, xyz, offset, new_xyz, new_offset)
        _check_invariants(name, idx, dist2, xyz, new_xyz, offset.tolist(), new_offset.tolist(), k)

    # -- 4. 数值稳定性 + 确定性检查 --
    # 大值坐标 (d2 ~ 3e6 << 1e10, 哨兵仍有效)
    xyz = torch.rand(64, 3, generator=g).to(device) * 1000.0
    idx, dist2 = knn_query_golden(8, xyz, torch.tensor([64], dtype=torch.int32, device=device))
    assert bool(torch.isfinite(dist2).all()) and bool((dist2 < 1e10).all()), "大值坐标"
    # 全重复点 (极端 tie): 前 k 个遍历序点存活, d2 全 0
    xyz = torch.zeros(32, 3, device=device)
    idx, dist2 = knn_query_golden(8, xyz, torch.tensor([32], dtype=torch.int32, device=device))
    assert set(idx[0].tolist()) == set(range(8)) and bool((dist2 == 0).all()), "全重复点 tie"
    # 确定性: 同输入两次执行位级一致
    args, _ = _make_inputs(device)
    idx_a, dist2_a = knn_query_golden(*args)
    idx_b, dist2_b = knn_query_golden(*args)
    assert torch.equal(idx_a, idx_b) and torch.equal(dist2_a, dist2_b), "确定性"

    # -- 5. 独立口径交叉核验 (torch.cdist, CPU float64) --
    args, _ = _make_inputs(device)
    nsample, xyz, offset, new_xyz, new_offset = args
    idx, dist2 = knn_query_golden(*args)
    off = offset.cpu().tolist()
    new_off = new_offset.cpu().tolist()
    dmat = torch.cdist(new_xyz.cpu().to(torch.float64), xyz.cpu().to(torch.float64), p=2) ** 2  # (m, n)
    for pt in range(new_xyz.shape[0]):
        bt = 0
        while pt >= new_off[bt]:
            bt += 1
        start = 0 if bt == 0 else off[bt - 1]
        end = off[bt]
        seg_sorted = dmat[pt, start:end].sort().values[:nsample]
        assert torch.allclose(seg_sorted, dist2[pt].cpu().to(torch.float64), rtol=1e-5, atol=1e-6), (
            f"cdist value mismatch at pt {pt}"
        )


# ════════════════════════════════════════════════════════════════════════
# NPU kernel 精度对拍与边界用例
# ════════════════════════════════════════════════════════════════════════

RTOL = 1e-5
ATOL = 1e-6
REL_FLOOR = 1.0
REL_LIMIT = 1e-5
SQRT_SENTINEL = 1e5  # sqrt(1e10)=1e5, fp32 精确可表示（1e10=5^10*2^10）
SENT_TOL = 1e-3  # 哨兵判别容差


def _uneven_split(total, b, g):
    """随机不等长切分(每段 ≥1), 自然产生单点批/大小悬殊批组合。"""
    cuts = torch.randperm(total - 1, generator=g)[: b - 1].sort().values.tolist()
    bounds = [0] + cuts + [total]
    return [bounds[i + 1] - bounds[i] for i in range(b)]


class KnnQueryTestBase(TestCase):
    """公共基类: 门面 vs golden 全量对拍(A1-A8 判据, 全部测试类共用)。"""

    seed = 1024

    def setUp(self):
        torch.manual_seed(self.seed)

    # ---------- 内部工具 ----------

    def _check_case(self, name, nsample, xyz, offset, new_xyz=None, new_offset=None, expect_nonzero=True):
        """单用例完整对拍。输入均为 CPU 固定种子张量（参数化构造, 跨运行确定）。返回门面输出。"""
        nsample = int(nsample)  # 门面/golden 均已 int() 截断, 工具侧保持一致（float 标量 8.0/8.9 → 8）
        m = new_xyz.shape[0] if new_xyz is not None else xyz.shape[0]
        # kernel（python 封装契约: idx int32 / dist=sqrt(dist2) fp32; 缺省回退在封装内）
        idx, dist = mx_driving.knn_query(
            nsample, xyz.npu(), offset, new_xyz.npu() if new_xyz is not None else None, new_offset
        )
        # golden（参考实现, 返回 dist2 未开方, 内部自迁移设备）
        g_idx, g_dist2 = knn_query_golden(nsample, xyz, offset, new_xyz, new_offset)
        g_idx_c = g_idx.cpu()
        g_d2 = g_dist2.cpu().double()

        # A1 shape/dtype
        self.assertEqual(idx.shape, (m, nsample), name)
        self.assertEqual(dist.shape, (m, nsample), name)
        self.assertEqual(idx.dtype, torch.int32, name)
        self.assertEqual(dist.dtype, torch.float32, name)
        self.assertEqual(g_idx_c.dtype, torch.int32, name)
        self.assertEqual(g_d2.dtype, torch.float64, name)

        # A2 量纲统一: kernel dist2 = dist² 重建（float64 域比较）
        dist_c = dist.cpu()
        k_d2 = dist_c.double() ** 2
        k_idx_c = idx.cpu()

        # A3 哨兵一致性: idx==-1 ⟺ dist≈sqrt(1e10)=1e5（封装契约: 以 idx 判别哨兵）
        sent_k = k_idx_c == -1
        self.assertTrue(
            bool((sent_k == ((dist_c - SQRT_SENTINEL).abs() <= SENT_TOL)).all()),
            f"{name}: sentinel mismatch idx<->dist",
        )

        # A4 行内非降（升序语义）
        self.assertTrue(bool((dist_c[:, 1:] >= dist_c[:, :-1] - 1e-6).all()), f"{name}: dist not ascending")

        # A5 idx 主判据: 逐元素相等（位级目标）; 不一致行走兜底判据（集合 100% + dist2 容差）
        if not bool(torch.equal(k_idx_c, g_idx_c)):
            bad = (k_idx_c != g_idx_c).any(dim=1).nonzero(as_tuple=True)[0].tolist()
            for pt in bad:
                self.assertEqual(
                    sorted(k_idx_c[pt].tolist()),
                    sorted(g_idx_c[pt].tolist()),
                    f"{name}: row {pt} idx set mismatch (fallback failed)",
                )

        # A6 dist2 逐值比对（防全零巧合的逐值复核）+ max_rel_err（阈值 1e-5）
        rel = (k_d2 - g_d2).abs() / g_d2.abs().clamp_min(REL_FLOOR)
        max_rel = float(rel.max())
        self.assertTrue(bool((rel < REL_LIMIT).all()), f"{name}: dist2 max_rel_err {max_rel:.3e} >= {REL_LIMIT}")
        self.assertTrue(
            torch.allclose(k_d2, g_d2, rtol=RTOL, atol=ATOL), f"{name}: dist2 allclose(rtol={RTOL}, atol={ATOL}) failed"
        )

        # A7 检出力（防"全零巧合"）: fp64 坐标重建 dist2 交叉核验 + 非零断言
        flat = k_idx_c.reshape(-1).to(torch.int64)
        valid = flat >= 0
        if bool(valid.any()):
            q = (new_xyz if new_xyz is not None else xyz).double()
            ref = q[:, None, :].expand(m, nsample, 3).reshape(-1, 3)[valid]
            d2_ref = ((xyz.double()[flat[valid]] - ref) ** 2).sum(-1)
            self.assertTrue(
                torch.allclose(k_d2.reshape(-1)[valid], d2_ref, rtol=1e-5, atol=1e-3),
                f"{name}: dist2 inconsistent with fp64 coordinate reconstruction",
            )
            if expect_nonzero:
                self.assertGreater(
                    float(k_d2.reshape(-1)[valid].max()), 0.0, f"{name}: all-zero dist2 (detection-power guard)"
                )

        # A8 成员性: 非哨兵 idx ∈ [start, end)（batch 归属语义）
        off_l = offset.to(torch.int64).flatten().tolist()
        new_off_l = (new_offset if new_offset is not None else offset).to(torch.int64).flatten().tolist()
        for pt in range(m):
            bt = 0
            while pt >= new_off_l[bt]:
                bt += 1
            start = 0 if bt == 0 else off_l[bt - 1]
            end = off_l[bt]
            row = k_idx_c[pt].to(torch.int64)
            self.assertTrue(
                bool((((row >= start) & (row < end)) | (row == -1)).all()),
                f"{name}: pt {pt} idx out of cloud [{start}, {end})",
            )
        return idx, dist

    def _assert_sentinel_rows(self, name, idx_rows):
        """整行哨兵断言: idx 全 -1（dist 侧等价性已由 _check_case A3 覆盖）。"""
        self.assertTrue(bool((idx_rows == -1).all()), f"{name}: idx must be all -1")


# ════════════════════════════════════════════════════════════════════════
# B0. 功能主链路
# ════════════════════════════════════════════════════════════════════════


class TestKnnQuery(KnnQueryTestBase):
    """功能主链路: golden 自校验、基础结果与确定性、缺省回退、大规模跨 chunk、dtype 拒绝。"""

    def test_golden_self_validation(self):
        # golden 自校验: 已知解(按语义/参考堆给出) + 不变量 + 泛化 + 稳定性 + cdist 独立口径交叉验证 (不依赖被测 kernel)
        _validate()

    def test_small_basic_determinism(self):
        # 小规模基本 n=12, m=4, nsample=3 单 batch + 确定性（同输入双跑位级一致）
        g = torch.Generator().manual_seed(11)
        xyz = torch.randn(12, 3, generator=g).contiguous()
        offset = torch.tensor([12], dtype=torch.int32)
        new_xyz = torch.randn(4, 3, generator=g).contiguous()
        new_offset = torch.tensor([4], dtype=torch.int32)
        self._check_case("small_basic n=12,m=4,nsample=3", 3, xyz, offset, new_xyz, new_offset)
        idx_a, dist_a = mx_driving.knn_query(3, xyz.npu(), offset, new_xyz.npu(), new_offset)
        idx_b, dist_b = mx_driving.knn_query(3, xyz.npu(), offset, new_xyz.npu(), new_offset)
        self.assertTrue(
            torch.equal(idx_a.cpu(), idx_b.cpu()) and torch.equal(dist_a.cpu(), dist_b.cpu()),
            "determinism: repeated runs differ",
        )

    def test_default_fallback(self):
        # new_xyz/new_offset 仅同时缺省才回退（自身 kNN, 自 NN d2=0）
        g = torch.Generator().manual_seed(12)
        xyz = torch.randn(300, 3, generator=g).contiguous()
        offset = torch.tensor([300], dtype=torch.int32)
        self._check_case("default_fallback new_xyz=None", 5, xyz, offset)
        idx, dist = mx_driving.knn_query(5, xyz.npu(), offset)
        self.assertLess(float(dist[:, 0].abs().max()), 1e-6, "self nearest-neighbor dist must be 0 under fallback")

    def test_partial_fallback_reject(self):
        # 只传 new_xyz / new_offset 之一 → 显式 ValueError（不再静默回退）
        g = torch.Generator().manual_seed(13)
        xyz = torch.randn(32, 3, generator=g).contiguous()
        offset = torch.tensor([32], dtype=torch.int32)
        new_xyz = torch.randn(4, 3, generator=g).contiguous()
        new_offset = torch.tensor([4], dtype=torch.int32)
        with self.assertRaises(ValueError):
            mx_driving.knn_query(4, xyz.npu(), offset, new_xyz.npu())
        with self.assertRaises(ValueError):
            mx_driving.knn_query(4, xyz.npu(), offset, None, new_offset)

    def test_large_scale_scannet(self):
        # 大规模随机 n=100000, m=5000, nsample=32
        # （跨 chunk: batch 点数 > CHUNK=2048; golden 为分钟级 python 堆循环, 结果走 data_cache）
        g = torch.Generator().manual_seed(5)
        cloud1 = torch.randn(40000, 3, generator=g) * 2
        cloud2 = torch.randn(60000, 3, generator=g) * 2 + torch.tensor([10.0, 0.0, 0.0])
        xyz = torch.cat([cloud1, cloud2], dim=0).contiguous()
        offset = torch.tensor([40000, 100000], dtype=torch.int32)
        new_xyz = xyz[::20][:5000].contiguous()
        new_offset = torch.tensor([2500, 5000], dtype=torch.int32)
        self._check_case("large_scale n=100000,m=5000,nsample=32", 32, xyz, offset, new_xyz, new_offset)

    def test_knn_query_float16_reject(self):
        # knn_query 入口必须拒绝非 fp32 坐标:
        # kernel 按 fp32 解释 GM（static_assert），fp16 若放行会按 fp32 位模式误读而非报错。
        offset = torch.tensor([4], dtype=torch.int32)
        xyz_fp16 = torch.randn(4, 3, dtype=torch.float16)
        with self.assertRaises(RuntimeError):
            mx_driving.knn_query(2, xyz_fp16.npu(), offset)


# ════════════════════════════════════════════════════════════════════════
# B1. 输入域边界
# ════════════════════════════════════════════════════════════════════════


class TestKnnQueryInputDomainBoundary(KnnQueryTestBase):
    """nsample/n/m/b 四个输入维度的边界扫描与拒绝路径。"""

    def test_nsample_sweep(self):
        # k 扫描: 下界 1 / 上界 128 / 2 的幂邻近缝 63/64/65/127
        g = torch.Generator().manual_seed(21)
        xyz = torch.randn(300, 3, generator=g).contiguous()
        offset = torch.tensor([150, 300], dtype=torch.int32)
        new_xyz = torch.cat([xyz[:16], xyz[150:166]], dim=0).contiguous()
        new_offset = torch.tensor([16, 32], dtype=torch.int32)
        # 查询点 ⊂ 源点 → 各行含自身 d2=0, expect_nonzero=False（检出力由 fp64 重建核验承担）
        for k in (1, 2, 8, 63, 64, 65, 127, 128):
            self._check_case(f"nsample_sweep k={k}", k, xyz, offset, new_xyz, new_offset, expect_nonzero=False)

    def test_nsample_invalid_reject(self):
        # nsample 越界: 0/负数/129/2^31 → 门面显式 ValueError
        g = torch.Generator().manual_seed(22)
        xyz = torch.randn(8, 3, generator=g).contiguous()
        offset = torch.tensor([8], dtype=torch.int32)
        for bad in (0, -1, 129, 2**31):
            with self.assertRaises(ValueError, msg=f"nsample={bad} must raise ValueError"):
                mx_driving.knn_query(bad, xyz.npu(), offset)

    def test_nsample_float_scalar(self):
        # float 标量 int() 截断口径: 8.0/8.9 → k=8 正常对拍; 0.5 → int 后 0 → kernel tiling 拒绝
        g = torch.Generator().manual_seed(23)
        xyz = torch.randn(64, 3, generator=g).contiguous()
        offset = torch.tensor([64], dtype=torch.int32)
        new_xyz = xyz[:8].contiguous()
        new_offset = torch.tensor([8], dtype=torch.int32)
        self._check_case("float nsample 8.0", 8.0, xyz, offset, new_xyz, new_offset, expect_nonzero=False)
        self._check_case(
            "float nsample 8.9 truncates to 8", 8.9, xyz, offset, new_xyz, new_offset, expect_nonzero=False
        )
        with self.assertRaises(RuntimeError):
            mx_driving.knn_query(0.5, xyz.npu(), offset)

    def test_source_points_sweep(self):
        # n 扫描: k±1(k=8) 与 CHUNK=2048 缝(2047/2048/2049); n=1/2 极小源(n<k → 哨兵路径)
        g = torch.Generator().manual_seed(24)
        big = torch.randn(2049, 3, generator=g)
        new_xyz = torch.randn(4, 3, generator=g).contiguous()
        new_offset = torch.tensor([4], dtype=torch.int32)
        for n in (1, 2, 7, 8, 9, 2047, 2048, 2049):
            xyz = big[:n].contiguous()
            offset = torch.tensor([n], dtype=torch.int32)
            self._check_case(f"source_points n={n} (k=8)", 8, xyz, offset, new_xyz, new_offset)

    def test_query_points_sweep(self):
        # m 扫描: 1/2 与 mPerCore 分核缝 63/64/65、127/128/129、256
        g = torch.Generator().manual_seed(25)
        xyz = torch.randn(512, 3, generator=g).contiguous()
        offset = torch.tensor([512], dtype=torch.int32)
        for m in (1, 2, 63, 64, 65, 127, 128, 129, 256):
            new_xyz = xyz[:m].contiguous()
            new_offset = torch.tensor([m], dtype=torch.int32)
            # 查询点 ⊂ 源点: 每行首位 d2=0, expect_nonzero=False(检出力由 fp64 重建核验承担)
            self._check_case(f"query_points m={m}", 4, xyz, offset, new_xyz, new_offset, expect_nonzero=False)

    def test_batch_size_sweep(self):
        # b 扫描: 随机不等长切分(自然含单点批), m=n 全点查询
        g = torch.Generator().manual_seed(26)
        xyz = torch.randn(512, 3, generator=g).contiguous()
        for b in (2, 3, 8, 32):
            sizes = _uneven_split(512, b, g)
            offset = torch.tensor(torch.cumsum(torch.tensor(sizes), dim=0).tolist(), dtype=torch.int32)
            self._check_case(f"batch_size b={b} sizes={sizes[:4]}...", 8, xyz, offset, xyz, offset)

    def test_batch_num_limit_512_513(self):
        # b=512 = tiling 硬上限(合法); b=513 超限 → tiling 拒绝 RuntimeError
        g = torch.Generator().manual_seed(27)
        b = 512
        xyz = torch.randn(2048, 3, generator=g).contiguous()  # 每批 4 点
        offset = torch.arange(1, b + 1, dtype=torch.int32) * 4
        new_xyz = xyz[::4].contiguous()  # 每批首点, m=512(每批 1 查询点)
        new_offset = torch.arange(1, b + 1, dtype=torch.int32)
        self._check_case("batch_num=512 tiling upper bound", 4, xyz, offset, new_xyz, new_offset)
        # b=513: 每批 1 点, 超过 kernel offBuf 单 slot 容量
        xyz2 = torch.randn(513, 3, generator=g).contiguous()
        offset2 = torch.arange(1, 514, dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            mx_driving.knn_query(4, xyz2.npu(), offset2)

    def test_m_zero_reject(self):
        # m=0(空 new_xyz): csrc TORCH_CHECK(m>0) 拒绝(golden 侧返回空张量, 门面契约为硬失败)
        g = torch.Generator().manual_seed(28)
        xyz = torch.randn(8, 3, generator=g).contiguous()
        offset = torch.tensor([8], dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            mx_driving.knn_query(4, xyz.npu(), offset, torch.empty(0, 3), torch.empty(0, dtype=torch.int32))


# ════════════════════════════════════════════════════════════════════════
# B2. 结构语义边界
# ════════════════════════════════════════════════════════════════════════


class TestKnnQueryStructuralBoundary(KnnQueryTestBase):
    """批结构/归属/隔离语义边界。"""

    def test_empty_and_singleton_batches(self):
        # 单点批 / 中间空批(查询点落入空批) / 首批空 / 空查询批
        g = torch.Generator().manual_seed(31)
        # ① 单点批 [1]: k=4 → 1 满槽(自身 d2=0) + 3 哨兵
        xyz = torch.randn(1, 3, generator=g).contiguous()
        self._check_case(
            "singleton_batch n=1",
            4,
            xyz,
            torch.tensor([1], dtype=torch.int32),
            xyz,
            torch.tensor([1], dtype=torch.int32),
            expect_nonzero=False,
        )
        # ② 中间空批 [1,0,1]: pt1 归属空批 1 → 全哨兵行
        xyz = torch.randn(2, 3, generator=g).contiguous()
        offset = torch.tensor([1, 1, 2], dtype=torch.int32)
        idx, _ = self._check_case(
            "middle_empty_batch [1,0,1]",
            4,
            xyz,
            offset,
            xyz,
            torch.tensor([1, 2, 3], dtype=torch.int32),
            expect_nonzero=False,
        )
        self._assert_sentinel_rows("middle_empty_batch pt1", idx.cpu()[1])
        # ③ 首批空 [0,1]: pt0 归属空批 0 → 哨兵行; pt1 → 批1 [0,1) 真实
        xyz = torch.randn(1, 3, generator=g).contiguous()
        offset = torch.tensor([0, 1], dtype=torch.int32)
        new_xyz = torch.cat([torch.randn(1, 3, generator=g), xyz], dim=0).contiguous()
        idx, _ = self._check_case(
            "first_empty_batch [0,1]",
            4,
            xyz,
            offset,
            new_xyz,
            torch.tensor([1, 2], dtype=torch.int32),
            expect_nonzero=False,
        )
        self._assert_sentinel_rows("first_empty_batch pt0", idx.cpu()[0])
        # ④ 空查询批 new_offset=[0,2]: 批0 无查询点, pt0/pt1 均归属批1 → 源段 [2,4)
        xyz = torch.randn(4, 3, generator=g).contiguous()
        offset = torch.tensor([2, 4], dtype=torch.int32)
        new_xyz = torch.randn(2, 3, generator=g).contiguous()
        self._check_case(
            "empty_query_batch new_offset=[0,2]", 4, xyz, offset, new_xyz, torch.tensor([0, 2], dtype=torch.int32)
        )

    def test_cumulative_offset_and_isolation(self):
        # offset 累计语义(start=offset[bt-1])+ 跨批隔离:
        # 批0=[10,y,0](idx 0..4), 批1=[0,y,0](idx 5..9); 查询 [0,0,0] ∈ 批0 →
        # 本批最近 d2=100(idx0); 若隔离失效, 批1 的 idx5(d2=0) 会越批胜出
        xyz = torch.tensor(
            [
                [10.0, 0.0, 0.0],
                [10.0, 1.0, 0.0],
                [10.0, 2.0, 0.0],
                [10.0, 3.0, 0.0],
                [10.0, 4.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 4.0, 0.0],
            ],
            dtype=torch.float32,
        ).contiguous()
        offset = torch.tensor([5, 10], dtype=torch.int32)
        new_xyz = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=torch.float32).contiguous()
        new_offset = torch.tensor([1, 2], dtype=torch.int32)
        idx, dist = self._check_case(
            "cumulative_offset_isolation", 4, xyz, offset, new_xyz, new_offset, expect_nonzero=False
        )
        idx_c = idx.cpu()
        self.assertEqual(int(idx_c[0, 0]), 0, "batch0 query must resolve within batch0 (cross-batch idx5 forbidden)")
        self.assertEqual(int(idx_c[1, 0]), 5, "batch1 query self-NN must be idx5 (cumulative start=offset[0]=5)")
        self.assertLess(
            abs(float(dist.cpu()[1, 0]) - 10.0), 1e-6
        )  # 批1 查询 [10,0,0] 最近为 idx5=[0,0,0], d2=100 → dist=10

    def test_query_batch_boundary_assignment(self):
        # ① 进位语义: pt==new_off[bt] 归属批 bt+1(new_offset=[2,4], pt2 → 批1)
        g = torch.Generator().manual_seed(32)
        xyz = torch.randn(20, 3, generator=g).contiguous()
        offset = torch.tensor([10, 20], dtype=torch.int32)
        new_xyz = torch.cat([xyz[:2], xyz[10:12]], dim=0).contiguous()  # pt2 = 批1 的源点
        new_offset = torch.tensor([2, 4], dtype=torch.int32)
        idx, _ = self._check_case(
            "query_batch_boundary pt==new_off", 4, xyz, offset, new_xyz, new_offset, expect_nonzero=False
        )
        idx_c = idx.cpu().to(torch.int64)
        self.assertTrue(
            bool(((idx_c[2] >= 10) & (idx_c[2] < 20) | (idx_c[2] == -1)).all()), "pt2 must use batch1 [10,20)"
        )
        self.assertTrue(
            bool(((idx_c[1] >= 0) & (idx_c[1] < 10) | (idx_c[1] == -1)).all()), "pt1 must use batch0 [0,10)"
        )

    def test_batch_split_invariance(self):
        # 批切分不变性: 同一源段 [0,50) 的查询结果与"是否存在其它批"无关(位级一致)
        g = torch.Generator().manual_seed(33)
        base = torch.randn(50, 3, generator=g).contiguous()
        tail = torch.randn(50, 3, generator=g).contiguous() + 10.0
        q = base[:10].contiguous()
        # A: 两批 [50,100], 查询前 10 点 ∈ 批0
        xyz_a = torch.cat([base, tail], dim=0).contiguous()
        new_xyz_a = torch.cat([q, tail[:10]], dim=0).contiguous()
        idx_a, dist_a = mx_driving.knn_query(
            8,
            xyz_a.npu(),
            torch.tensor([50, 100], dtype=torch.int32),
            new_xyz_a.npu(),
            torch.tensor([10, 20], dtype=torch.int32),
        )
        # B: 仅批0 [50]
        idx_b, dist_b = mx_driving.knn_query(
            8, base.npu(), torch.tensor([50], dtype=torch.int32), q.npu(), torch.tensor([10], dtype=torch.int32)
        )
        self.assertTrue(
            torch.equal(idx_a[:10].cpu(), idx_b.cpu()), "split invariance: idx must not depend on other batches"
        )
        self.assertTrue(
            torch.equal(dist_a[:10].cpu(), dist_b.cpu()), "split invariance: dist must not depend on other batches"
        )

    def test_identical_query_rows(self):
        # 64 个完全相同的查询点 → 各行位级一致(逐点独立性的确定性)
        g = torch.Generator().manual_seed(34)
        xyz = torch.randn(256, 3, generator=g).contiguous()
        offset = torch.tensor([256], dtype=torch.int32)
        new_xyz = torch.full((64, 3), 0.5).contiguous()
        new_offset = torch.tensor([64], dtype=torch.int32)
        idx, dist = self._check_case("identical_query_rows", 8, xyz, offset, new_xyz, new_offset)
        idx_c = idx.cpu()
        dist_c = dist.cpu()
        self.assertTrue(bool((idx_c == idx_c[0:1]).all()), "identical queries must yield bit-identical idx rows")
        self.assertTrue(bool((dist_c == dist_c[0:1]).all()), "identical queries must yield bit-identical dist rows")


# ════════════════════════════════════════════════════════════════════════
# B3. 数值边界
# ════════════════════════════════════════════════════════════════════════


class TestKnnQueryNumericBoundary(KnnQueryTestBase):
    """CHUNK 缝/fp32 tie/哨兵饱和/特殊浮点值边界。"""

    def test_chunk_seam_ungrouped(self):
        # 非分组路径(m=1 < 4)CHUNK=2048 缝: 最近邻精确落在 idx 2047(缝前)/2048(缝后)/4095(末尾)
        g = torch.Generator().manual_seed(41)
        xyz = torch.rand(4096, 3, generator=g) * 100 + 200  # 远离缝点(≥199/维)
        seams = [2047, 2048, 4095]
        for i, s in enumerate(seams):
            xyz[s] = torch.tensor([float(i + 1), 0.0, 0.0])
        xyz = xyz.contiguous()
        new_xyz = torch.stack([torch.tensor([float(i + 1), 0.0, 0.0]) for i in range(len(seams))], dim=0).contiguous()
        idx, _ = self._check_case(
            "chunk_seam_ungrouped n=4096,m=1",
            4,
            xyz,
            torch.tensor([4096], dtype=torch.int32),
            new_xyz[:1],
            torch.tensor([1], dtype=torch.int32),
        )
        self.assertEqual(int(idx.cpu()[0, 0]), 2047, "nearest across chunk seam must be found (idx 2047)")
        # m=3 覆盖三个缝点(仍非分组)
        idx3, _ = self._check_case(
            "chunk_seam_ungrouped m=3",
            4,
            xyz,
            torch.tensor([4096], dtype=torch.int32),
            new_xyz,
            torch.tensor([3], dtype=torch.int32),
        )
        for i, s in enumerate(seams):
            self.assertEqual(int(idx3.cpu()[i, 0]), s, f"seam point {s} must be its own nearest")

    def test_fp32_exact_tie(self):
        # 勾股数精确 tie: (3,4,0)/(5,0,0)/(4,-3,0)/(0,-5,0) 的 d2 均为 fp32 精确 25,
        # (6,8,0) d2=100 随后; 先到先得 → k=2 存活集 {0,1}, k=4 全 4 点
        pts = [
            [3.0, 4.0, 0.0],
            [5.0, 0.0, 0.0],
            [4.0, -3.0, 0.0],
            [0.0, -5.0, 0.0],
            [6.0, 8.0, 0.0],
        ]
        xyz = torch.tensor(pts, dtype=torch.float32).contiguous()
        offset = torch.tensor([5], dtype=torch.int32)
        new_xyz = torch.zeros(1, 3, dtype=torch.float32).contiguous()
        new_offset = torch.tensor([1], dtype=torch.int32)
        # k=4: 全部存活, d2 均 25 → dist 均 sqrt(25)=5.0(fp32 精确)
        idx4, dist4 = self._check_case(
            "fp32 tie pythagorean k=4", 4, xyz, offset, new_xyz, new_offset, expect_nonzero=False
        )
        self.assertEqual(sorted(idx4.cpu()[0].tolist()), [0, 1, 2, 3], "k=4 survivors must be all 4 tie points")
        self.assertTrue(bool((dist4.cpu()[0] == 5.0).all()), "sqrt(25)=5.0 must be exact in fp32")
        # k=2: 仅遍历序前 2 点存活(25 < 25 不成立)——先到先得 + 截断
        idx2, _ = self._check_case(
            "fp32 tie pythagorean k=2", 2, xyz, offset, new_xyz, new_offset, expect_nonzero=False
        )
        self.assertEqual(sorted(idx2.cpu()[0].tolist()), [0, 1], "k=2 survivors must be first-2 traversal order")

    def test_sentinel_saturation(self):
        # 哨兵饱和语义: 堆替换条件为严格 d2 < 1e10。坐标 [i*1e5,0,0] 等距点列的批内最近邻
        # d2 恰为 1e10(相邻点, fp32 精确可表示)→ 不满足严格小于 → 全哨兵, 即使源点存在;
        # d2==1e10 的"恰好踩线"同时钉死严格小于边界, 且结果确定无随机性。
        # 混合批: 批0 常规坐标 → 真实结果; 批1 饱和坐标 → 全哨兵 → 饱和仅影响本批
        pts = torch.arange(32, dtype=torch.float32).unsqueeze(1) * 1e5
        cloud1 = torch.cat([pts, torch.zeros(32, 2)], dim=1).contiguous()  # [i*1e5, 0, 0]
        g = torch.Generator().manual_seed(42)
        cloud0 = torch.randn(32, 3, generator=g).contiguous()
        xyz = torch.cat([cloud0, cloud1], dim=0).contiguous()
        offset = torch.tensor([32, 64], dtype=torch.int32)
        new_xyz = torch.cat([xyz[:2], xyz[32:34]], dim=0).contiguous()
        new_offset = torch.tensor([2, 4], dtype=torch.int32)
        idx, _ = self._check_case("sentinel_saturation mixed batches", 8, xyz, offset, new_xyz, new_offset)
        idx_c = idx.cpu()
        self.assertTrue(bool((idx_c[:2] != -1).all()), "batch0 (normal coords) must produce real results")
        # batch1 饱和批: 查询点取自本批 → 自身 d2=0 必入选; 其余相邻点 d2 恰为 1e10,
        # 不满足严格 `d2 < 1e10` → 仅自身一槽, 其余全哨兵（逐行核验自身索引, 而非整行 -1）。
        for r, self_idx in enumerate((32, 33)):
            self.assertEqual(sorted(idx_c[2 + r].tolist()), [-1] * 7 + [self_idx], "sentinel_saturation batch1")
        # 纯饱和批(查询点亦取自饱和批): 自身 d2=0 必入选, 相邻点 d2 恰 = 1e10 不入选 → 每行仅自身一槽
        # 每行唯一有效项即自身(d2=0), 故合法"全零 dist2", detection-power guard 不适用 → expect_nonzero=False
        idx_pure, _ = self._check_case(
            "sentinel_saturation pure batch",
            8,
            cloud1,
            torch.tensor([32], dtype=torch.int32),
            cloud1[:4].contiguous(),
            torch.tensor([4], dtype=torch.int32),
            expect_nonzero=False,
        )
        for r in range(4):
            self.assertEqual(sorted(idx_pure.cpu()[r].tolist()), [-1] * 7 + [r], "sentinel_saturation pure")

    def test_huge_coords_below_saturation(self):
        # 大坐标下界: 坐标 ±1000 → d2 最高 ~1.2e7 << 1e10, 哨兵不参与, 全真实结果
        g = torch.Generator().manual_seed(43)
        xyz = (torch.rand(256, 3, generator=g) * 2000 - 1000).contiguous()
        offset = torch.tensor([256], dtype=torch.int32)
        new_xyz = (torch.rand(16, 3, generator=g) * 2000 - 1000).contiguous()
        new_offset = torch.tensor([16], dtype=torch.int32)
        _, dist = self._check_case("huge_coords_below_saturation", 16, xyz, offset, new_xyz, new_offset)
        self.assertLess(float(dist.cpu().max()), 1e5, "all dist must be below sqrt(1e10) sentinel")

    def test_nan_inf_robustness(self):
        # 特殊浮点值(与 golden 同构语义: d2=NaN/Inf 永不满足 d2 < 1e10 → 永不入选):
        # NaN 源点(idx7)与 Inf 源点(idx3)必须不出现在任何结果行; NaN 查询点 → 全哨兵。
        # 若 kernel 向量比较语义与 golden 不一致导致入选, A6 rel=NaN 判失败 → 即为真实缺陷信号。
        g = torch.Generator().manual_seed(44)
        xyz = torch.randn(16, 3, generator=g).contiguous()
        xyz[7] = float("nan")
        xyz[3] = float("inf")
        offset = torch.tensor([16], dtype=torch.int32)
        new_xyz = torch.randn(4, 3, generator=g).contiguous()
        new_offset = torch.tensor([4], dtype=torch.int32)
        idx, _ = self._check_case("nan_inf source exclusion", 8, xyz, offset, new_xyz, new_offset)
        idx_c = idx.cpu()
        self.assertTrue(bool((idx_c != 7).all()), "NaN source point must never be selected")
        self.assertTrue(bool((idx_c != 3).all()), "Inf source point must never be selected")
        # NaN 查询点: 所有 d2=NaN → 全哨兵
        new_nan = torch.full((2, 3), float("nan")).contiguous()
        idx_nan, _ = self._check_case(
            "nan query all sentinel", 8, xyz, offset, new_nan, torch.tensor([2], dtype=torch.int32)
        )
        self._assert_sentinel_rows("nan query", idx_nan.cpu())


# ════════════════════════════════════════════════════════════════════════
# B4. 分组路径阈值(m/b≥4 ∧ n/b≥2048 → G=8; G 只改 source 搬入复用, 不改任何判定)
# ════════════════════════════════════════════════════════════════════════


class TestKnnQueryGroupingBoundary(KnnQueryTestBase):
    """分组 tiling 路径(G=8)与逐点路径(G=1)的阈值/组合边界。"""

    def test_group_threshold_matrix(self):
        # 阈值矩阵: (m4,n2048)恰好开启 / (m3,n2048)查询数不足关闭 / (m4,n2047)源点不足关闭 /
        # (m8,n4096)充分开启。G 路径与 G=1 语义逐位一致 → golden 相等即通过
        g = torch.Generator().manual_seed(51)
        big = torch.randn(4096, 3, generator=g)
        for name, m, n in (
            ("m4_n2048_on", 4, 2048),
            ("m3_n2048_off", 3, 2048),
            ("m4_n2047_off", 4, 2047),
            ("m8_n4096_on", 8, 4096),
        ):
            xyz = big[:n].contiguous()
            offset = torch.tensor([n], dtype=torch.int32)
            new_xyz = xyz[:m].contiguous()
            new_offset = torch.tensor([m], dtype=torch.int32)
            self._check_case(f"group_threshold {name}", 8, xyz, offset, new_xyz, new_offset, expect_nonzero=False)

    def test_group_chunk_span_seam(self):
        # 分组 × 4-chunk(n=8192): 6 个缝点(2047/2048/4095/4096/6143/6144)各自为唯一最近邻
        g = torch.Generator().manual_seed(53)
        xyz = torch.rand(8192, 3, generator=g) * 100 + 200
        seams = [2047, 2048, 4095, 4096, 6143, 6144]
        for i, s in enumerate(seams):
            xyz[s] = torch.tensor([float(i + 1), 0.0, 0.0])
        xyz = xyz.contiguous()
        new_xyz = torch.stack([torch.tensor([float(i + 1), 0.0, 0.0]) for i in range(len(seams))], dim=0).contiguous()
        new_offset = torch.tensor([6], dtype=torch.int32)
        idx, _ = self._check_case(
            "group_chunk_span_seam n=8192,m=6", 4, xyz, torch.tensor([8192], dtype=torch.int32), new_xyz, new_offset
        )
        idx_c = idx.cpu()
        for i, s in enumerate(seams):
            self.assertEqual(int(idx_c[i, 0]), s, f"chunk-seam nearest {s} must be found under grouped path")

    def test_group_max_nsample_128(self):
        # 分组 × k=128 满堆容量(n=4096 ≥ 128 → 全满无哨兵; 与逐点路径 k=128 上界互补)
        g = torch.Generator().manual_seed(54)
        xyz = torch.randn(4096, 3, generator=g).contiguous()
        offset = torch.tensor([4096], dtype=torch.int32)
        new_xyz = xyz[:8].contiguous()
        new_offset = torch.tensor([8], dtype=torch.int32)
        self._check_case("group_max_nsample_128", 128, xyz, offset, new_xyz, new_offset, expect_nonzero=False)

    def test_group_tie_all_duplicate(self):
        # 分组 × 全重复点: 4096 个零点, k=8 → 存活集 = 遍历序前 8 点, d2 全 0
        xyz = torch.zeros(4096, 3).contiguous()
        offset = torch.tensor([4096], dtype=torch.int32)
        new_xyz = torch.zeros(4, 3).contiguous()
        new_offset = torch.tensor([4], dtype=torch.int32)
        idx, dist = self._check_case(
            "group_tie_all_duplicate", 8, xyz, offset, new_xyz, new_offset, expect_nonzero=False
        )
        idx_c = idx.cpu()
        dist_c = dist.cpu()
        self.assertEqual(sorted(idx_c[0].tolist()), list(range(8)), "tie survivors must be first-8 traversal order")
        self.assertTrue(bool((dist_c[0] == 0.0).all()), "all-zero tie dist must be exactly 0")
        self.assertTrue(bool((idx_c == idx_c[0:1]).all()), "identical queries must yield identical rows")


# ════════════════════════════════════════════════════════════════════════
# B5. pad_start=v2(_C 直调)
# ════════════════════════════════════════════════════════════════════════


class TestKnnQueryV2PadStart(KnnQueryTestBase):
    """v2(未满位 idx=批首 start)与 v1(未满位 idx=-1)的边界对照。
    门面不暴露 pad_start, 经 _C 直调（pybind 绑定缺省 false=v1, true=v2）。
    v2 仅改堆初始化常量, 满槽决策序列与 v1 逐位一致 → 有效槽 idx/dist2 必须 bit-exact
    相同, 仅未满位哨兵不同（v1=-1 / v2=start）。
    """

    def _call_v(self, xyz, offset, new_xyz, new_offset, nsample, pad_start):
        xyz_t = xyz.t().contiguous().npu()
        new_xyz_t = new_xyz.t().contiguous().npu()
        return mx_driving._C.knn_query(xyz_t, new_xyz_t, offset.npu(), new_offset.npu(), nsample, pad_start)

    def test_v2_full_rows_bit_identical(self):
        # 全满(批点数 ≥ nsample)→ 无未满位 → v1/v2 全张量位级一致
        g = torch.Generator().manual_seed(61)
        xyz = torch.cat([torch.randn(100, 3, generator=g), torch.randn(200, 3, generator=g) + 10.0], dim=0).contiguous()
        offset = torch.tensor([100, 300], dtype=torch.int32)
        new_xyz = torch.cat([xyz[:8], xyz[100:108]], dim=0).contiguous()
        new_offset = torch.tensor([8, 16], dtype=torch.int32)
        self._check_case("v2_full v1 golden", 64, xyz, offset, new_xyz, new_offset, expect_nonzero=False)
        idx_v1, d2_v1 = self._call_v(xyz, offset, new_xyz, new_offset, 64, False)
        idx_v2, d2_v2 = self._call_v(xyz, offset, new_xyz, new_offset, 64, True)
        self.assertTrue(
            torch.equal(idx_v1.cpu(), idx_v2.cpu()), "fully-filled rows: v2 idx must be bit-identical to v1"
        )
        self.assertTrue(
            torch.equal(d2_v1.cpu(), d2_v2.cpu()), "fully-filled rows: v2 dist2 must be bit-identical to v1"
        )

    def test_v2_unfilled_batch_start(self):
        # 未满位 idx = 批首 start 的歧义/组合场景:
        # (a) n=1: 唯一满槽 idx=0 与 v2 未满位哨兵值(批首 start=0)同值 → 必须按位置掩码区分
        g = torch.Generator().manual_seed(62)
        xyz = torch.randn(1, 3, generator=g).contiguous()
        offset = torch.tensor([1], dtype=torch.int32)
        new_xyz = torch.randn(2, 3, generator=g).contiguous()
        new_offset = torch.tensor([2], dtype=torch.int32)
        idx_v1, d2_v1 = self._call_v(xyz, offset, new_xyz, new_offset, 8, False)
        idx_v2, d2_v2 = self._call_v(xyz, offset, new_xyz, new_offset, 8, True)
        idx_v1_c = idx_v1.cpu()
        idx_v2_c = idx_v2.cpu()
        filled = idx_v1_c != -1  # 位置掩码: v1 的 -1 即未满位(与 v2 值 0 区分)
        self.assertTrue(bool((idx_v1_c[filled] == 0).all()), "v1 filled slot must be the only source idx 0")
        self.assertTrue(bool((idx_v2_c[filled] == 0).all()), "v2 filled slot must match v1 (idx 0)")
        self.assertTrue(bool((idx_v2_c[~filled] == 0).all()), "v2 unfilled slots must be batch start (0)")
        self.assertTrue(bool((d2_v1.cpu()[:, 1:] == 1e10).all()), "v1 unfilled dist2 must be 1e10")
        self.assertTrue(torch.equal(d2_v1.cpu(), d2_v2.cpu()), "v2 dist2 must be bit-identical to v1 (incl. sentinels)")
        # (b) b=3 批点数 [3,127,2], k=128 → 未满位 125/1/126, v2 未满位 idx = 批首 start = 0/3/130
        g = torch.Generator().manual_seed(63)
        xyz = torch.randn(132, 3, generator=g).contiguous()
        offset = torch.tensor([3, 130, 132], dtype=torch.int32)
        new_xyz = torch.stack([xyz[0], xyz[50], xyz[131]], dim=0).contiguous()
        new_offset = torch.tensor([1, 2, 3], dtype=torch.int32)
        # v1 门面过 golden 对拍(同时覆盖混合填充语义)
        self._check_case("v2_mixed v1 golden", 128, xyz, offset, new_xyz, new_offset, expect_nonzero=False)
        idx_v1, d2_v1 = self._call_v(xyz, offset, new_xyz, new_offset, 128, False)
        idx_v2, d2_v2 = self._call_v(xyz, offset, new_xyz, new_offset, 128, True)
        idx_v1_c = idx_v1.cpu()
        idx_v2_c = idx_v2.cpu()
        expect_unfilled_start = [0, 3, 130]  # 各批首全局索引
        expect_unfilled_cnt = [125, 1, 126]
        for pt in range(3):
            filled = idx_v1_c[pt] != -1  # 位置掩码(哨兵值 0/3/130 可能与真实索引同值)
            self.assertEqual(int((~filled).sum()), expect_unfilled_cnt[pt], f"pt {pt} unfilled count")
            self.assertTrue(
                torch.equal(idx_v1_c[pt][filled], idx_v2_c[pt][filled]),
                f"pt {pt} filled slots must match v1",
            )
            self.assertTrue(
                bool((idx_v2_c[pt][~filled] == expect_unfilled_start[pt]).all()),
                f"pt {pt} v2 unfilled idx must be batch start {expect_unfilled_start[pt]}",
            )
        self.assertTrue(bool((d2_v2.cpu() == d2_v1.cpu()).all()), "v2 dist2 must be bit-identical to v1")

    def test_v2_empty_batch_and_grouping(self):
        # (a) 空 batch 全哨兵行: idx 行全部 = 批首 start(KA3 空 batch 场景的 v2 变体)
        g = torch.Generator().manual_seed(7)
        xyz2 = torch.randn(5, 3, generator=g).contiguous()
        offset2 = torch.tensor([2, 2, 5], dtype=torch.int32)  # 批 1 为空: start=end=2
        new_xyz2 = xyz2[:3].contiguous()
        new_offset2 = torch.tensor([1, 2, 3], dtype=torch.int32)
        idx_v2e, d2_v2e = self._call_v(xyz2, offset2, new_xyz2, new_offset2, 4, True)
        # 查询点 1 ∈ 空 batch 1（start=2, end=2）: 全未满位 → idx 全 = 2, dist2 全 = 1e10
        self.assertTrue(bool((idx_v2e[1] == 2).all()), "v2 empty-batch row must be all batch start (2)")
        self.assertTrue(bool((d2_v2e[1] == 1e10).all()), "v2 empty-batch row dist2 must be 1e10")
        # 其余查询点（非空 batch）满槽语义与 v1 一致: 以 v1 行的 -1 掩码对位提取满槽比较
        # （start 哨兵可能与真实索引同值, 须按位置而非值过滤）
        idx_v1e, _ = self._call_v(xyz2, offset2, new_xyz2, new_offset2, 4, False)
        batch_start = {0: 0, 2: 2}  # offset2=[2,2,5]: 批0 start=0 / 批2 start=offset2[1]=2
        for pt, start in batch_start.items():
            filled_mask = idx_v1e[pt] != -1
            self.assertTrue(
                torch.equal(idx_v1e[pt][filled_mask].cpu(), idx_v2e[pt][filled_mask].cpu()),
                f"v2 filled slots of pt {pt} must match v1",
            )
            unfilled_mask = ~filled_mask
            self.assertTrue(
                bool((idx_v2e[pt][unfilled_mask] == start).all()),
                f"v2 unfilled slots of pt {pt} must be batch start ({start})",
            )

        # (b) 分组复用（G=8）× v2 组合: 批0 大段 4096 点 + 批1 仅 8 点（m/b=8≥4 且 n/b=2052≥2048
        # → 分组路径; G 只消除重复 source 搬入, 不改任何判定）。批1 的 8 个查询点 nsample=16 >
        # 批内点数 8 → 分组路径下未满位 idx=批1 首全局索引 4096。
        g3 = torch.Generator().manual_seed(9)
        xyz3 = torch.randn(4104, 3, generator=g3).contiguous()
        offset3 = torch.tensor([4096, 4104], dtype=torch.int32)
        new_xyz3 = torch.cat([xyz3[:8], xyz3[4096:4104]], dim=0).contiguous()  # 每批 8 个查询点
        new_offset3 = torch.tensor([8, 16], dtype=torch.int32)
        # v1 先过 golden 对拍（该形状同时覆盖分组路径的满槽/未满位语义）
        self._check_case("v2_grouped v1 golden ref", 16, xyz3, offset3, new_xyz3, new_offset3)
        idx_v3v1, _ = self._call_v(xyz3, offset3, new_xyz3, new_offset3, 16, False)
        idx_v3, d2_v3 = self._call_v(xyz3, offset3, new_xyz3, new_offset3, 16, True)
        # 批1 行（pt 8..15）: 8 满槽 + 8 未满位 idx=批首全局索引 4096, dist2=1e10
        self.assertTrue(bool((idx_v3[8:, 8:] == 4096).all()), "v2 grouped unfilled slots must be batch start (4096)")
        self.assertTrue(bool((d2_v3[8:, 8:] == 1e10).all()), "v2 grouped unfilled dist2 must be 1e10")
        # 满槽互验（含批0 全满行）：以 v1 行的 -1 掩码对位比较（start 哨兵可能与真实索引同值）
        for pt in range(16):
            filled_mask = idx_v3v1[pt] != -1
            self.assertTrue(
                torch.equal(idx_v3v1[pt][filled_mask].cpu(), idx_v3[pt][filled_mask].cpu()),
                f"v2 grouped filled slots of pt {pt} must match v1",
            )


# ════════════════════════════════════════════════════════════════════════
# B6. 契约边界
# ════════════════════════════════════════════════════════════════════════


class TestKnnQueryContractBoundary(KnnQueryTestBase):
    """dtype/形状/连续性契约与 offset 违约钳位扩展。"""

    def test_int64_offset_conversion(self):
        # int64 offset/new_offset(值域 int32 内)→ 门面无损转换, 与 int32 版本位级一致
        g = torch.Generator().manual_seed(71)
        xyz = torch.randn(300, 3, generator=g).contiguous()
        offset32 = torch.tensor([150, 300], dtype=torch.int32)
        new_xyz = torch.randn(16, 3, generator=g).contiguous()
        new_offset32 = torch.tensor([8, 16], dtype=torch.int32)
        idx32, dist32 = mx_driving.knn_query(8, xyz.npu(), offset32, new_xyz.npu(), new_offset32)
        idx64, dist64 = mx_driving.knn_query(
            8, xyz.npu(), offset32.to(torch.int64), new_xyz.npu(), new_offset32.to(torch.int64)
        )
        self.assertTrue(torch.equal(idx32.cpu(), idx64.cpu()), "int64 offset must convert losslessly")
        self.assertTrue(torch.equal(dist32.cpu(), dist64.cpu()), "int64 offset must convert losslessly")
        self._check_case("int64 offset golden", 8, xyz, offset32.to(torch.int64), new_xyz, new_offset32.to(torch.int64))

    def test_offset_float32_integral(self):
        # float32 整值 offset → .to(int32) 精确转换, 与 int32 输入等价
        g = torch.Generator().manual_seed(72)
        xyz = torch.randn(16, 3, generator=g).contiguous()
        new_xyz = torch.randn(4, 3, generator=g).contiguous()
        idx_i, dist_i = mx_driving.knn_query(
            4,
            xyz.npu(),
            torch.tensor([8, 16], dtype=torch.int32),
            new_xyz.npu(),
            torch.tensor([2, 4], dtype=torch.int32),
        )
        idx_f, dist_f = mx_driving.knn_query(
            4,
            xyz.npu(),
            torch.tensor([8.0, 16.0], dtype=torch.float32),
            new_xyz.npu(),
            torch.tensor([2.0, 4.0], dtype=torch.float32),
        )
        self.assertTrue(torch.equal(idx_i.cpu(), idx_f.cpu()), "integral float32 offset must equal int32 offset")
        self.assertTrue(torch.equal(dist_i.cpu(), dist_f.cpu()), "integral float32 offset must equal int32 offset")

    def test_non_contiguous_xyz_reject(self):
        # 门面显式 ValueError 拒绝非连续 xyz/new_xyz；C++ 层对非连续 (3,n)/(3,m) 同样兜底
        g = torch.Generator().manual_seed(73)
        xyz = torch.randn(32, 3, generator=g).contiguous()
        offset = torch.tensor([32], dtype=torch.int32)
        with self.assertRaises(ValueError):
            mx_driving.knn_query(4, xyz[::2], offset)  # stride 2 → 非连续（不 .npu(): NPU 拷贝会变连续）
        new_bad = torch.randn(8, 3, generator=g)[::2]
        with self.assertRaises(ValueError):
            mx_driving.knn_query(4, xyz.npu(), offset, new_bad, torch.tensor([4], dtype=torch.int32))
        # 绕过门面直接调 _C：非连续 (3,n)/(3,m)（.t() 结果）必须被 TORCH_CHECK 拒绝
        new_xyz = torch.randn(4, 3, generator=g).contiguous()
        xyz_t_noncontig = xyz.npu().t()  # (3, 32), 非连续
        new_xyz_t_noncontig = new_xyz.npu().t()  # (3, 4), 非连续
        xyz_t = xyz_t_noncontig.contiguous()
        new_xyz_t = new_xyz_t_noncontig.contiguous()
        offset_npu = offset.npu()
        new_offset_npu = torch.tensor([4], dtype=torch.int32).npu()
        with self.assertRaises(RuntimeError):
            mx_driving._C.knn_query(xyz_t_noncontig, new_xyz_t, offset_npu, new_offset_npu, 4)
        with self.assertRaises(RuntimeError):
            mx_driving._C.knn_query(xyz_t, new_xyz_t_noncontig, offset_npu, new_offset_npu, 4)

    def test_batch_mismatch_reject(self):
        # offset/new_offset 批数不一致 → tiling "same length" 检查拒绝
        g = torch.Generator().manual_seed(74)
        xyz = torch.randn(16, 3, generator=g).contiguous()
        new_xyz = torch.randn(4, 3, generator=g).contiguous()
        with self.assertRaises(RuntimeError):
            mx_driving.knn_query(
                4,
                xyz.npu(),
                torch.tensor([16], dtype=torch.int32),
                new_xyz.npu(),
                torch.tensor([2, 4], dtype=torch.int32),
            )

    def test_offset_not_1d_reject(self):
        # offset 非一维(2,1) → tiling dim 检查拒绝
        g = torch.Generator().manual_seed(75)
        xyz = torch.randn(16, 3, generator=g).contiguous()
        with self.assertRaises(RuntimeError):
            mx_driving.knn_query(4, xyz.npu(), torch.tensor([[8], [16]], dtype=torch.int32))

    def test_xyz_wrong_coord_dim_reject(self):
        # xyz 坐标维错误: (n,4) 转置后首维 4≠3 / 1 维张量 → csrc 形状检查拒绝
        g = torch.Generator().manual_seed(76)
        offset = torch.tensor([8], dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            mx_driving.knn_query(4, torch.randn(8, 4, generator=g).npu(), offset)
        with self.assertRaises(RuntimeError):
            mx_driving.knn_query(4, torch.randn(8, generator=g).npu(), offset)

    def test_offset_clamp_extension(self):
        # offset 违约输入: 仅验证功能降级（钳位到 [0, n]）不回归, 不做 golden 对拍
        # （golden 的 python 负索引切片语义与 kernel 不同）; 越界读类问题无法由 UT 判定。
        g = torch.Generator().manual_seed(77)
        xyz = torch.randn(16, 3, generator=g).contiguous()
        # ① 单批负 end: offset=[-1] → end 钳到 0 → 全部查询点空段 → 全哨兵
        idx_neg, _ = mx_driving.knn_query(4, xyz.npu(), torch.tensor([-1], dtype=torch.int32))
        self._assert_sentinel_rows("clamp negative single batch", idx_neg.cpu())
        # ② 非单调 offset=[16,8,20](n=20): 批0 [0,16) 正常; 批1 start=16>end=8 → 空段全哨兵;
        #    批2 start=offset[1]=8, end=20 → [8,20) 正常
        xyz2 = torch.randn(20, 3, generator=g).contiguous()
        new_xyz2 = torch.stack([xyz2[0], xyz2[10], xyz2[15]], dim=0).contiguous()
        idx_nm, dist_nm = mx_driving.knn_query(
            4,
            xyz2.npu(),
            torch.tensor([16, 8, 20], dtype=torch.int32),
            new_xyz2.npu(),
            torch.tensor([1, 2, 3], dtype=torch.int32),
        )
        idx_nm_c = idx_nm.cpu().to(torch.int64)
        dist_nm_c = dist_nm.cpu()
        self.assertTrue(
            bool(((idx_nm_c[0] >= 0) & (idx_nm_c[0] < 16) | (idx_nm_c[0] == -1)).all()),
            "batch0 idx must stay in [0,16)",
        )
        self.assertTrue(bool((idx_nm_c[0] != -1).all()), "batch0 has 16 legal points, no sentinel expected")
        self.assertTrue(bool((idx_nm_c[1] == -1).all()), "non-monotonic batch1 (start>end) must be all sentinel")
        self.assertTrue(
            bool(((dist_nm_c[1] - SQRT_SENTINEL).abs() <= SENT_TOL).all()), "batch1 sentinel dist must be 1e5"
        )
        self.assertTrue(
            bool(((idx_nm_c[2] >= 8) & (idx_nm_c[2] < 20) | (idx_nm_c[2] == -1)).all()),
            "batch2 idx must stay in [8,20)",
        )
        self.assertTrue(bool((idx_nm_c[2] != -1).all()), "batch2 has 12 legal points, no sentinel expected")
        # ③ end > n 钳位: offset=[8,100], n=16 → 批1 end 钳到 16 → 批1 仍在合法段 [8,16) 取近邻
        new_xyz3 = torch.randn(4, 3, generator=g).contiguous()
        idx_hi, dist_hi = mx_driving.knn_query(
            4,
            xyz.npu(),
            torch.tensor([8, 100], dtype=torch.int32),
            new_xyz3.npu(),
            torch.tensor([2, 4], dtype=torch.int32),
        )
        idx_hi = idx_hi.cpu()
        dist_hi = dist_hi.cpu()
        row0 = idx_hi[:2].to(torch.int64)
        row1 = idx_hi[2:].to(torch.int64)
        self.assertTrue(bool(((row0 >= 0) & (row0 < 8)).all()), "batch0 (legal) idx must stay in [0, 8)")
        self.assertTrue(bool(((row1 >= 8) & (row1 < 16)).all()), "clamped end: batch1 idx must stay in [8, 16)")
        self.assertTrue(bool((idx_hi[2:] != -1).all()), "clamped end: batch1 has 8 legal points, no sentinel expected")
        self.assertTrue(
            bool((dist_hi[2:, 0] < 1e5).all()), "clamped end: batch1 first dist must be real (< sqrt(1e10))"
        )


if __name__ == "__main__":
    run_tests()
