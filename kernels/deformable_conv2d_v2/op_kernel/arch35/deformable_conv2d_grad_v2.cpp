/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel_operator.h"
#include "deformable_conv2d_utils.h"

using namespace AscendC;

namespace MdcnCvStream {
using DeformableConv2dDetail::KERNEL_H;
using DeformableConv2dDetail::KERNEL_POINTS;
using DeformableConv2dDetail::KERNEL_W;
using DeformableConv2dDetail::MASK_ELEMS;
using DeformableConv2dDetail::OFFSET_ELEMS;

constexpr int32_t R = 128, PREFIX = 32 * 1024;
constexpr uint16_t RX_READY = 8, RX_FREE = 10, COL_READY = 12, COL_FREE = 14;
// Fixpipe configurations require static storage for reference template arguments.
constexpr FixpipeConfig UB_OUTPUT{CO2Layout::ROW_MAJOR, true};
constexpr FixpipeConfig GM_ROW_MAJOR_OUTPUT{CO2Layout::ROW_MAJOR, false};
__aicore__ inline int32_t Pad(int32_t v) { return (v + 15) / 16 * 16; }
__aicore__ inline int32_t KernelIndex(int32_t job, int32_t slices, int32_t kernelStart) {
    return (job / slices + kernelStart) % KERNEL_POINTS;
}

// Shape parameters only affect storage and tile sizes. All specializations share
// the MM0 -> Vector pipeline -> MM1 producer/consumer protocol.
template <typename T, int32_t InChannels, int32_t OutChannels> struct Config {
    using Type = T;
    static constexpr int32_t C = InChannels, CO = OutChannels;
    static constexpr int32_t C0 = 32 / sizeof(T), VEC = 256 / sizeof(T), N = 256;
    static constexpr int32_t WEIGHT_K = sizeof(T) == 4 ? 64 : 256;
    static constexpr int32_t BATCH = sizeof(T) == 2 ? 13 : 2;
    // A third input slot preserves the B13 VF workload while permitting two-batch lookahead.
    static constexpr bool INPUT_LOOKAHEAD = sizeof(T) == 2 && C == 256 && CO == 256;
    static constexpr int32_t INPUT_SLOTS = INPUT_LOOKAHEAD ? 3 : 2, OUTPUT_SLOTS = 2;
    static constexpr int32_t SLICES = C / N, JOBS = KERNEL_POINTS * SLICES;
    static constexpr int32_t WEIGHT_ROW_ELEMS = KERNEL_POINTS * C;
    static constexpr int32_t WEIGHT_SLOTS = 2, WEIGHT_PARTS = CO / WEIGHT_K;
    static constexpr bool STREAM_TILES = sizeof(T) == 2 && C == 256 && CO == 256;
    static constexpr int32_t DY_SLOTS = STREAM_TILES ? 2 : 1;
    static constexpr int32_t COL_SLOTS = sizeof(T) == 4 && CO == 512 ? 1 : 2;
    static constexpr int32_t COL_BASE = (DY_SLOTS * R * CO + WEIGHT_SLOTS * WEIGHT_K * N) * sizeof(T);
    static constexpr int32_t L1_BYTES = COL_BASE + COL_SLOTS * R * N * sizeof(T);
    static constexpr int32_t OFFSET_STRIDE = (OFFSET_ELEMS + C0 - 1) / C0 * C0;
    static constexpr int32_t KERNEL_STRIDE = (MASK_ELEMS + C0 - 1) / C0 * C0;
    static constexpr int32_t PARTIALS = C / C0;
    static constexpr int32_t STORED_PARTIALS = SLICES == 1 ? PARTIALS : (C - N) / C0;
    // One channel slice reduces every partial in the same VF call; no later batch reads it.
    static constexpr int32_t PARTIAL_SLOT = (INPUT_LOOKAHEAD ? BATCH : 64) * STORED_PARTIALS + VEC;
    static constexpr int32_t FINAL_PARTIALS = SLICES == 1 ? 0 : 3 * BATCH * PARTIALS;
    static constexpr int32_t META_BYTES = (64 * OFFSET_STRIDE + VEC + 3 * (64 * KERNEL_STRIDE + VEC)) * sizeof(T) +
        (128 + KERNEL_POINTS * 64) * sizeof(int32_t);
    static constexpr int32_t VECTOR_BYTES =
        ((4 * INPUT_SLOTS + 5 * OUTPUT_SLOTS) * BATCH * N + 3 * PARTIAL_SLOT + 3 * VEC + FINAL_PARTIALS) * sizeof(T);
    static constexpr int32_t WORK = META_BYTES + VECTOR_BYTES;
    static constexpr int32_t ARENA_BEGIN = sizeof(T) == 4 || INPUT_LOOKAHEAD ? 16 * 1024 : PREFIX;
    static constexpr int32_t RX_BASE = ARENA_BEGIN + WORK;
    // The FP16 256-to-256 lookahead layout uses 252,384 UB bytes, including a 1 KiB margin.
    static constexpr int32_t OUTPUT_BASE = RX_BASE + 2 * 64 * N * sizeof(T);
};

template <typename T, int32_t C, int32_t CO> class Cube {
    using P = Config<T, C, CO>;
    static constexpr int32_t N = P::N, C0 = P::C0, COL_BASE = P::COL_BASE;
    static constexpr int32_t COL_ELEMS = R * N, RX_ELEMS = 64 * N, RX_BASE = P::RX_BASE;

  public:
    __aicore__ inline void Init(TPipe &pipe, bool allowHf32, int32_t kernelStart) {
        pipe_ = &pipe;
        allowHf32_ = allowHf32;
        kernelStart_ = kernelStart;
        // TPipe owns and primes M_MTE1 ids 0..2; user L0 lifetimes must not consume them.
        for (int32_t s = 0; s < 2; ++s) {
            abFree_[s] = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
        }
        pipe.InitBuffer(l1_, P::L1_BYTES);
        pipe.InitBuffer(a0_, 2 * 128 * 32 * sizeof(T));
        pipe.InitBuffer(b0_, 2 * 32 * N * sizeof(T));
        pipe.InitBuffer(c0_, 2 * R * N * sizeof(float));
    }

    __aicore__ inline void Release() {
        for (int32_t s = 0; s < 2; ++s) {
            pipe_->ReleaseEventID<HardEvent::M_MTE1>(abFree_[s]);
        }
    }
    __aicore__ inline void Begin(
        const GlobalTensor<T> &dy, const GlobalTensor<T> &w, int32_t rows, int32_t totalRows = 0) {
        totalRows_ = totalRows > 0 ? totalRows : rows;
        tileCount_ = (totalRows_ + R - 1) / R;
        totalJobs_ = tileCount_ * P::JOBS;
        tile_ = 0;
        rows_ = rows;
        pitch_ = Pad(rows);
        outputs_ = 0;
        weight_ = w;
        dy_ = dy;
        if constexpr (sizeof(T) == sizeof(float)) {
            SetHF32Mode(allowHf32_);
            SetHF32TransMode(true);
        }
        SetMMLayoutTransform(1);
        LoadTranspose();
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        for (int32_t s = 0; s < P::WEIGHT_SLOTS; ++s) {
            LoadWeight(s);
        }
    }

    __aicore__ inline void MM0(int32_t q) {
        job_ = q;
        SelectTile(q);
        if constexpr (P::STREAM_TILES) {
            if (q % P::JOBS == 0 && tile_ > 0) {
                const int32_t slot = tile_ & 1;
                // MM1 owns dY until its last L0 load, including across tiles.
                if (tile_ >= P::DY_SLOTS) {
                    WaitFlag<HardEvent::MTE1_MTE2>(2 + slot);
                }
                LoadTranspose();
                SetFlag<HardEvent::MTE2_MTE1>(0);
                WaitFlag<HardEvent::MTE2_MTE1>(0);
            }
        }
        const int32_t s = q & 1;
        if (q >= 2) {
            CrossCoreWaitFlag<0x2>(RX_FREE + s);
        }
        auto c = Multiply<true>(Dy(), Weight(0), 0, CO, CO, pitch_, P::WEIGHT_K);
        const int32_t halfRows = (rows_ + 1) / 2;
        auto rx = LocalTensor<T>(TPosition::VECCALC, RX_BASE + s * RX_ELEMS * sizeof(T), RX_ELEMS);
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> p{};
        p.nSize = N;
        p.mSize = halfRows;
        p.srcStride = pitch_;
        p.dstStride = N;
        p.quantPre = sizeof(T) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
        p.dualDstCtl = 0;
        p.subBlockId = false;
        p.unitFlag = rows_ == R ? 3 : 0;
        p.params.ndNum = 1;
        Fixpipe<T, float, UB_OUTPUT>(rx, c, p);
        if (rows_ > halfRows) {
            p.mSize = rows_ - halfRows;
            p.subBlockId = true;
            Fixpipe<T, float, UB_OUTPUT>(rx, c[halfRows * 16], p);
        }
        FinishOutput();
        CrossCoreSetFlag<0x2, PIPE_FIX>(RX_READY + s);
    }

    __aicore__ inline void MM1(int32_t q, const GlobalTensor<T> &dw) {
        SelectTile(q);
        const int32_t s = q % P::COL_SLOTS;
        CrossCoreWaitFlag<0x2>(COL_READY + s);
        auto col = l1_.Get<T>()[COL_BASE / sizeof(T) + s * COL_ELEMS];
        const int32_t column = KernelIndex(q, P::SLICES, kernelStart_) * C + (q % P::SLICES) * N;
        for (int32_t m = 0; m < CO; m += R) {
            auto c = Multiply<false>(Dy(), col, m, CO, rows_, R, pitch_);
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> store{};
            store.nSize = N;
            store.mSize = R;
            store.srcStride = R;
            store.dstStride = P::WEIGHT_ROW_ELEMS;
            store.quantPre = sizeof(T) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
            store.dualDstCtl = 0;
            store.unitFlag = 3;
            store.params.ndNum = 1;
            store.params.srcNdStride = 0;
            store.params.dstNdStride = 0;
            SetAtomicAdd<T>();
            Fixpipe<T, float, GM_ROW_MAJOR_OUTPUT>(dw[m * P::WEIGHT_ROW_ELEMS + column], c, store);
            SetAtomicNone();
            FinishOutput();
        }
        // All Cout chunks have loaded their last K segment before returning Col.
        CrossCoreSetFlag<0x2, PIPE_MTE1>(COL_FREE + s);
        if constexpr (P::STREAM_TILES) {
            if (q % P::JOBS == P::JOBS - 1) {
                SetFlag<HardEvent::MTE1_MTE2>(2 + (tile_ & 1));
            }
        }
    }

    __aicore__ inline void End() {
        for (int32_t s = 0; s < 2; ++s) {
            CrossCoreWaitFlag<0x2>(RX_FREE + s);
            WaitFlag<HardEvent::FIX_M>(s);
            WaitFlag<HardEvent::M_MTE1>(abFree_[s]);
        }
        for (int32_t s = 0; s < P::WEIGHT_SLOTS; ++s) {
            WaitFlag<HardEvent::MTE1_MTE2>(s);
        }
        if constexpr (P::STREAM_TILES) {
            for (int32_t s = 0; s < min(P::DY_SLOTS, tileCount_); ++s) {
                WaitFlag<HardEvent::MTE1_MTE2>(2 + s);
            }
        }
        PipeBarrier<PIPE_ALL>();
        SetMMLayoutTransform(0);
    }

  private:
    __aicore__ inline void SelectTile(int32_t q) {
        if constexpr (P::STREAM_TILES) {
            tile_ = q / P::JOBS;
            rows_ = min(R, totalRows_ - tile_ * R);
            pitch_ = Pad(rows_);
        }
    }
    __aicore__ inline LocalTensor<T> Dy() { return l1_.Get<T>()[(tile_ % P::DY_SLOTS) * R * CO]; }
    __aicore__ inline void LoadTranspose() {
        Dn2NzParams p{};
        p.dnNum = 1;
        p.nValue = P::CO;
        p.dValue = rows_;
        p.srcDValue = CO;
        p.dstNzC0Stride = P::CO;
        p.dstNzNStride = 1;
        DataCopy(Dy(), dy_[static_cast<int64_t>(tile_) * R * CO], p);
    }
    __aicore__ inline LocalTensor<T> Weight(int32_t s) {
        return l1_.Get<T>()[P::DY_SLOTS * R * P::CO + s * P::WEIGHT_K * N];
    }
    __aicore__ inline void LoadWeight(int32_t part) {
        const int32_t job = part / P::WEIGHT_PARTS;
        const int32_t k = (part % P::WEIGHT_PARTS) * P::WEIGHT_K;
        const int32_t column = KernelIndex(job, P::SLICES, kernelStart_) * C + (job % P::SLICES) * N;
        Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = P::WEIGHT_K;
        p.dValue = N;
        p.srcDValue = P::WEIGHT_ROW_ELEMS;
        p.dstNzC0Stride = P::WEIGHT_K;
        p.dstNzNStride = 1;
        DataCopy(Weight(part & 1), weight_[k * P::WEIGHT_ROW_ELEMS + column], p);
        SetFlag<HardEvent::MTE2_MTE1>(1 + (part & 1));
    }
    template <bool MM0>
    __aicore__ inline void Load(const LocalTensor<T> &a, const LocalTensor<T> &b, int32_t m, int32_t fullM, int32_t k,
        int32_t kc, int32_t mp, int32_t kp, int32_t s) {
        const int32_t part = job_ * P::WEIGHT_PARTS + k / P::WEIGHT_K;
        const int32_t weightSlot = part & 1;
        if constexpr (MM0) {
            if (k % P::WEIGHT_K == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(1 + weightSlot);
            }
        }
        const int32_t bk = MM0 ? k % P::WEIGHT_K : k;
        const auto weights = MM0 ? Weight(weightSlot) : b;
        // dY is resident as [Cout, spatial] NZ for both matmuls. MM0
        // transposes each L0A load, while MM1 consumes the resident layout.
        const int32_t aOffset = MM0 ? k * C0 : k * fullM + m * C0;
        const int32_t kCurPad = Pad(kc);
        LoadData2DParamsV2 aLoad{};
        aLoad.mStep = static_cast<uint16_t>((MM0 ? kCurPad : mp) / 16);
        aLoad.kStep = static_cast<uint16_t>((MM0 ? mp : kCurPad) / C0);
        aLoad.srcStride = fullM / 16;
        aLoad.dstStride = static_cast<uint16_t>(mp / 16);
        aLoad.ifTranspose = MM0;
        LoadData(a0_.Get<T>()[s * R * 32], a[aOffset], aLoad);
        LoadData2DParamsV2 bLoad{};
        bLoad.mStep = static_cast<uint16_t>(kCurPad / 16);
        bLoad.kStep = static_cast<uint16_t>(N / C0);
        bLoad.srcStride = kp / 16;
        bLoad.dstStride = static_cast<uint16_t>(N / 16);
        bLoad.ifTranspose = true;
        LoadData(b0_.Get<T>()[s * 32 * N], weights[bk * C0], bLoad);
        if constexpr (MM0) {
            if ((k + kc) % P::WEIGHT_K == 0) {
                // The final L0 load releases this L1 part. Prefetch the next
                // occupant while the current part is still computing in L0.
                SetFlag<HardEvent::MTE1_MTE2>(weightSlot);
                if (part + P::WEIGHT_SLOTS < totalJobs_ * P::WEIGHT_PARTS) {
                    WaitFlag<HardEvent::MTE1_MTE2>(weightSlot);
                    LoadWeight(part + P::WEIGHT_SLOTS);
                }
            }
        }
        SetFlag<HardEvent::MTE1_M>(s);
    }
    template <bool MM0>
    __aicore__ inline LocalTensor<float> Multiply(
        const LocalTensor<T> &a, const LocalTensor<T> &b, int32_t m, int32_t fullM, int32_t k, int32_t mp, int32_t kp) {
        const int32_t cs = outputs_ & 1;
        auto c = c0_.Get<float>()[cs * R * N];
        const int32_t steps = (k + 31) / 32;
        // Keep each L0 slot live across output tiles and wait at its next load.
        if (outputs_ > 0) {
            WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
        }
        Load<MM0>(a, b, m, fullM, 0, min(32, k), mp, kp, 0);
        for (int32_t j = 0; j < steps; ++j) {
            const int32_t s = j & 1;
            if (j + 1 < steps) {
                const int32_t ns = (j + 1) & 1;
                if (outputs_ > 0 || j + 1 >= 2) {
                    WaitFlag<HardEvent::M_MTE1>(abFree_[ns]);
                }
                Load<MM0>(a, b, m, fullM, (j + 1) * 32, min(32, k - (j + 1) * 32), mp, kp, ns);
            }
            if (j == 0 && outputs_ >= 2) {
                WaitFlag<HardEvent::FIX_M>(cs);
            }
            WaitFlag<HardEvent::MTE1_M>(s);
            MmadParams params{};
            params.m = mp;
            params.n = N;
            params.k = min(32, k - j * 32);
            params.cmatrixInitVal = j == 0;
            params.cmatrixSource = false;
            params.disableGemv = true;
            params.unitFlag = MM0 && rows_ != R ? 0 : (j + 1 == steps ? 3 : 2);
            Mmad(c, a0_.Get<T>()[s * R * 32], b0_.Get<T>()[s * 32 * N], params);
            SetFlag<HardEvent::M_MTE1>(abFree_[s]);
        }
        if constexpr (MM0) {
            if (rows_ != R) {
                SetFlag<HardEvent::M_FIX>(cs);
                WaitFlag<HardEvent::M_FIX>(cs);
            }
        }
        return c;
    }
    __aicore__ inline void FinishOutput() {
        SetFlag<HardEvent::FIX_M>(outputs_ & 1);
        ++outputs_;
    }
    TPipe *pipe_;
    bool allowHf32_;
    event_t abFree_[2];
    int32_t rows_, pitch_, outputs_, job_, kernelStart_;
    int32_t totalRows_, tileCount_, totalJobs_, tile_;
    GlobalTensor<T> weight_, dy_;
    TBuf<TPosition::A1> l1_;
    TBuf<TPosition::A2> a0_;
    TBuf<TPosition::B2> b0_;
    TBuf<TPosition::CO1> c0_;
};

template <typename T, int32_t C, int32_t CO> class Kernel {
    using P = Config<T, C, CO>;
    static constexpr int32_t N = P::N, BATCH = P::BATCH;
    static constexpr int32_t INPUT_SLOTS = P::INPUT_SLOTS, OUTPUT_SLOTS = P::OUTPUT_SLOTS;

  public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w, GM_ADDR offset, GM_ADDR mask, GM_ADDR dy, GM_ADDR dx, GM_ADDR dw,
        GM_ADDR dOffset, GM_ADDR dMask, const DeformableConv2dGradV2TilingData &t, TPipe &pipe) {
        x_.SetGlobalBuffer((__gm__ T *)x);
        w_.SetGlobalBuffer((__gm__ T *)w);
        offset_.SetGlobalBuffer((__gm__ T *)offset);
        mask_.SetGlobalBuffer((__gm__ T *)mask);
        dy_.SetGlobalBuffer((__gm__ T *)dy);
        dx_.SetGlobalBuffer((__gm__ T *)dx);
        dw_.SetGlobalBuffer((__gm__ T *)dw);
        do_.SetGlobalBuffer((__gm__ T *)dOffset);
        dm_.SetGlobalBuffer((__gm__ T *)dMask);
        int32_t block = GetBlockIdx();
        if ASCEND_IS_AIV {
            block /= 2;
        }
        // Spread the first gradWeight atomic writes across the kernel positions.
        kernelStart_ = block % KERNEL_POINTS;
        count_ = t.coreTaskCount + (block < t.bigCoreCount);
        start_ = block * t.coreTaskCount + min(block, (int32_t)t.bigCoreCount);
        h_ = t.hOut;
        wsize_ = t.wOut;
        if ASCEND_IS_AIC {
            cube_.Init(pipe, t.allowHf32, kernelStart_);
        }
        if ASCEND_IS_AIV {
            offsets_ = LocalTensor<T>(TPosition::VECCALC, P::ARENA_BEGIN, P::WORK / sizeof(T));
            kw_ = offsets_[64 * P::OFFSET_STRIDE + P::VEC].template ReinterpretCast<int32_t>();
            kh_ = kw_[64];
            address_ = kh_[64];
            fh_ = address_[KERNEL_POINTS * 64].template ReinterpretCast<T>();
            fw_ = fh_[64 * P::KERNEL_STRIDE + P::VEC];
            maskLocal_ = fw_[64 * P::KERNEL_STRIDE + P::VEC];
            // Each point stores TL, TR, BL, and BR consecutively.
            top_ = maskLocal_[64 * P::KERNEL_STRIDE + P::VEC];
            bottom_ = top_[2 * N];
            gradTop_ = top_[4 * INPUT_SLOTS * BATCH * N];
            gradBottom_ = gradTop_[2 * N];
            colLocal_ = gradTop_[4 * OUTPUT_SLOTS * BATCH * N];
            partialX_ = colLocal_[OUTPUT_SLOTS * BATCH * N];
            partialY_ = partialX_[P::PARTIAL_SLOT];
            partialM_ = partialY_[P::PARTIAL_SLOT];
            compact_ = partialM_[P::PARTIAL_SLOT];
            outOffset_ = LocalTensor<T>(TPosition::VECCALC, P::OUTPUT_BASE, 64 * P::OFFSET_STRIDE);
            outMask_ = LocalTensor<T>(
                TPosition::VECCALC, P::OUTPUT_BASE + 64 * P::OFFSET_STRIDE * sizeof(T), 64 * P::KERNEL_STRIDE);
            InitConstLocalVf(kh_, kw_, KERNEL_W);
        }
    }

    __aicore__ inline void Process() {
        if constexpr (P::STREAM_TILES) {
            if ASCEND_IS_AIC {
                if (count_ > 0) {
                    cube_.Begin(dy_[static_cast<int64_t>(start_) * CO], w_, min(R, count_), count_);
                    const int32_t jobs = ((count_ + R - 1) / R) * P::JOBS;
                    int32_t produced = 0;
                    // Keep two dCol jobs ahead across the spatial tile boundary.
                    for (int32_t q = 0; q < jobs; ++q) {
                        while (produced < min(jobs, q + 2)) {
                            cube_.MM0(produced++);
                        }
                        cube_.MM1(q, dw_);
                    }
                    cube_.End();
                }
                cube_.Release();
                return;
            }
        }
        for (int32_t begin = 0; begin < count_; begin += R) {
            const int32_t rows = min(R, count_ - begin);
            const int64_t global = (int64_t)start_ + begin;
            if ASCEND_IS_AIC {
                cube_.Begin(dy_[global * CO], w_, rows);
                int32_t produced = 0;
                for (int32_t q = 0; q < P::JOBS; ++q) {
                    while (produced < min(P::JOBS, q + 2)) {
                        cube_.MM0(produced++);
                    }
                    cube_.MM1(q, dw_);
                }
                cube_.End();
            }
            if ASCEND_IS_AIV {
                Vector(global, rows);
            }
        }
        if ASCEND_IS_AIC {
            cube_.Release();
        }
    }

  private:
    template <bool LOAD>
    __aicore__ inline void CopyPoint(
        const LocalTensor<T> &top, const LocalTensor<T> &bottom, int32_t point, int32_t encoded, int32_t n) {
        const auto &global = LOAD ? x_ : dx_;
        CopyFeatureQuad<T, LOAD>(top[4 * point * N], bottom[4 * point * N], global[n], N, C, N, wsize_ * C,
            (uint32_t)((wsize_ - 2) * C * sizeof(T)), encoded);
    }
    template <bool LOAD>
    __aicore__ inline void CopyPoints(
        const LocalTensor<T> &top, const LocalTensor<T> &bottom, int32_t first, int32_t tasks, int32_t q) {
        const int32_t kernel = KernelIndex(q, P::SLICES, kernelStart_), n = (q % P::SLICES) * N;
        int32_t i = 0;
        for (; i + 3 < tasks; i += 4) {
            const int32_t a0 = address_.GetValue(kernel * 64 + first + i);
            const int32_t a1 = address_.GetValue(kernel * 64 + first + i + 1);
            const int32_t a2 = address_.GetValue(kernel * 64 + first + i + 2);
            const int32_t a3 = address_.GetValue(kernel * 64 + first + i + 3);
            CopyPoint<LOAD>(top, bottom, i, a0, n);
            CopyPoint<LOAD>(top, bottom, i + 1, a1, n);
            CopyPoint<LOAD>(top, bottom, i + 2, a2, n);
            CopyPoint<LOAD>(top, bottom, i + 3, a3, n);
        }
        for (; i < tasks; ++i) {
            CopyPoint<LOAD>(top, bottom, i, address_.GetValue(kernel * 64 + first + i), n);
        }
    }
    __aicore__ inline void LoadInput(int32_t slot, int32_t first, int32_t tasks, int32_t q) {
        WaitFlag<HardEvent::V_MTE2>(slot);
        CopyPoints<true>(top_[slot * 4 * BATCH * N], bottom_[slot * 4 * BATCH * N], first, tasks, q);
        SetFlag<HardEvent::MTE2_V>(slot);
    }
    __aicore__ inline void StoreOutput(
        int32_t batch, int32_t first, int32_t tasks, int32_t q, int32_t sub, int32_t pitch, bool publishCol = false) {
        const int32_t slot = batch % OUTPUT_SLOTS, columnSlot = q % P::COL_SLOTS;
        auto l1 = LocalTensor<T>(TPosition::TSCM, P::COL_BASE + columnSlot * R * N * sizeof(T), R * N);
        auto col = colLocal_[slot * BATCH * N];
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(l1[(sub + first) * P::C0], col,
            {(uint16_t)(N / P::C0), (uint16_t)tasks, (uint16_t)(BATCH - tasks), (uint16_t)(pitch - tasks)});
        // MM1 can consume the completed Col while the last dInput batch is stored.
        if (publishCol) {
            CrossCoreSetFlag<0x2, PIPE_MTE3>(COL_READY + columnSlot);
        }
        SetAtomicAdd<T>();
        CopyPoints<false>(gradTop_[slot * 4 * BATCH * N], gradBottom_[slot * 4 * BATCH * N], first, tasks, q);
        SetAtomicNone();
        SetFlag<HardEvent::MTE3_V>(slot);
    }
    __aicore__ inline void Vector(int64_t global, int32_t rows) {
        const int32_t halfRows = (rows + 1) / 2, sub = GetSubBlockIdx() * halfRows;
        const int32_t count = min(halfRows, rows - sub), pitch = Pad(rows);
        if (count > 0) {
            DataCopyPad(offsets_, offset_[(global + sub) * OFFSET_ELEMS],
                {(uint16_t)count, OFFSET_ELEMS * sizeof(T), 0, 0, 0}, {false, 0, 0, 0});
            DataCopyPad(maskLocal_, mask_[(global + sub) * MASK_ELEMS],
                {(uint16_t)count, MASK_ELEMS * sizeof(T), 0, 0, 0}, {false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            DeformableConv2dDetail::PackedPointOffsetOutput output{
                (__local_mem__ int32_t *)address_.GetPhyAddr(), C, 64, KERNEL_POINTS};
            if constexpr (sizeof(T) == 2 && C == 256 && CO == 256) {
                DeformableConv2dDetail::ComputeOffsetAndWeightFourPointsVf<T>(
                    output, fh_, fw_, offsets_, global + sub, h_ * wsize_, h_, wsize_, count);
            } else {
                DeformableConv2dDetail::ComputeOffsetAndWeightVfImpl<T, true>(output, fh_, fw_, offsets_, kh_, kw_,
                    global + sub, h_ * wsize_, h_, wsize_, KERNEL_H, KERNEL_W, count);
            }
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        }
        if (global != start_) {
            WaitFlag<HardEvent::MTE3_V>(2);
        }
        if (count > 0) {
            for (int32_t slot = 0; slot < INPUT_SLOTS; ++slot) {
                SetFlag<HardEvent::V_MTE2>(slot);
            }
        }
        // Nine jobs per tile is odd; RX/Col slot ownership uses global job parity.
        const int32_t firstJob = P::STREAM_TILES ? static_cast<int32_t>((global - start_) / R) * P::JOBS : 0;
        for (int32_t q = firstJob; q < firstJob + P::JOBS; ++q) {
            const int32_t s = q & 1, cs = q % P::COL_SLOTS;
            const int32_t kernel = KernelIndex(q, P::SLICES, kernelStart_), n = (q % P::SLICES) * N;
            if constexpr (P::INPUT_LOOKAHEAD) {
                for (int32_t batch = 0; batch < min(2, (count + BATCH - 1) / BATCH); ++batch) {
                    LoadInput(batch, batch * BATCH, min(BATCH, count - batch * BATCH), q);
                }
            } else if (count > 0) {
                LoadInput(0, 0, min(BATCH, count), q);
            }
            // Keep the previous tile's Col live until this slot is reused;
            // metadata preparation and the first input load do not overwrite it.
            if (global != start_ || q >= P::COL_SLOTS) {
                CrossCoreWaitFlag<0x2>(COL_FREE + cs);
            }
            CrossCoreWaitFlag<0x2>(RX_READY + s);
            auto rx = LocalTensor<T>(TPosition::VECCALC, P::RX_BASE + s * 64 * N * sizeof(T), 64 * N);
            auto l1 = LocalTensor<T>(TPosition::TSCM, P::COL_BASE + cs * R * N * sizeof(T), R * N);
            for (int32_t first = 0, batch = 0; first < count; first += BATCH, ++batch) {
                const int32_t tasks = min(BATCH, count - first);
                const int32_t inputSlot = batch % INPUT_SLOTS, outputSlot = batch % OUTPUT_SLOTS;
                WaitFlag<HardEvent::MTE2_V>(inputSlot);
                if (batch >= OUTPUT_SLOTS) {
                    WaitFlag<HardEvent::MTE3_V>(outputSlot);
                }
                auto top = top_[inputSlot * 4 * BATCH * N], bottom = bottom_[inputSlot * 4 * BATCH * N];
                auto gradTop = gradTop_[outputSlot * 4 * BATCH * N],
                     gradBottom = gradBottom_[outputSlot * 4 * BATCH * N];
                auto col = colLocal_[outputSlot * BATCH * N];
                const int32_t partial = P::INPUT_LOOKAHEAD ? 0 : first * P::STORED_PARTIALS;
                ComputeColumnAndGradients<P>(partialX_[partial], partialY_[partial], partialM_[partial], compact_, col,
                    rx[first * N], top, bottom, gradTop, gradBottom, fh_[first * P::KERNEL_STRIDE],
                    fw_[first * P::KERNEL_STRIDE], maskLocal_[first * P::KERNEL_STRIDE], tasks, kernel, n,
                    outOffset_[first * P::OFFSET_STRIDE], outMask_[first * P::KERNEL_STRIDE]);
                SetFlag<HardEvent::V_MTE2>(inputSlot);
                SetFlag<HardEvent::V_MTE3>(outputSlot);
                constexpr int32_t lookahead = P::INPUT_LOOKAHEAD ? 2 : 1;
                const int32_t nextFirst = first + lookahead * BATCH;
                if (nextFirst < count) {
                    LoadInput((batch + lookahead) % INPUT_SLOTS, nextFirst, min(BATCH, count - nextFirst), q);
                }
                if (batch > 0) {
                    StoreOutput(batch - 1, first - BATCH, BATCH, q, sub, pitch);
                }
            }
            CrossCoreSetFlag<0x2, PIPE_V>(RX_FREE + s);
            if (count > 0) {
                const int32_t lastBatch = (count - 1) / BATCH, lastFirst = lastBatch * BATCH;
                StoreOutput(lastBatch, lastFirst, count - lastFirst, q, sub, pitch, rows == pitch);
            }
            for (int32_t slot = 0; slot < min(OUTPUT_SLOTS, (count + BATCH - 1) / BATCH); ++slot) {
                WaitFlag<HardEvent::MTE3_V>(slot);
            }
            if (GetSubBlockIdx() == 1 && rows < pitch) {
                Duplicate(colLocal_, (T)0, N);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                for (int32_t row = rows; row < pitch; ++row) {
                    DataCopy(l1[row * P::C0], colLocal_, {(uint16_t)(N / P::C0), 1, 0, (uint16_t)(pitch - 1)});
                }
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
            }
            // A padded tile must publish only after its zero rows are visible.
            if (rows != pitch || count == 0) {
                CrossCoreSetFlag<0x2, PIPE_MTE3>(COL_READY + cs);
            }
        }
        // Intermediate tiles carry these tokens to the next reuse, allowing
        // preparation of the next tile to overlap the current tile's MM1.
        if (global + rows == static_cast<int64_t>(start_) + count_) {
            for (int32_t slot = 0; slot < P::COL_SLOTS; ++slot) {
                CrossCoreWaitFlag<0x2>(COL_FREE + slot);
            }
        }
        if (count > 0) {
            for (int32_t slot = 0; slot < INPUT_SLOTS; ++slot) {
                WaitFlag<HardEvent::V_MTE2>(slot);
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(
                do_[(global + sub) * OFFSET_ELEMS], outOffset_, {(uint16_t)count, OFFSET_ELEMS * sizeof(T), 0, 0, 0});
            DataCopyPad(dm_[(global + sub) * MASK_ELEMS], outMask_, {(uint16_t)count, MASK_ELEMS * sizeof(T), 0, 0, 0});
        }
        if (global + rows == static_cast<int64_t>(start_) + count_) {
            PipeBarrier<PIPE_ALL>();
        } else {
            SetFlag<HardEvent::MTE3_V>(2);
        }
    }
    Cube<T, C, CO> cube_;
    int32_t count_, start_, h_, wsize_, kernelStart_;
    GlobalTensor<T> x_, w_, offset_, mask_, dy_, dx_, dw_, do_, dm_;
    LocalTensor<int32_t> kh_, kw_, address_;
    LocalTensor<T> offsets_, fh_, fw_, maskLocal_, top_, bottom_, gradTop_, gradBottom_, colLocal_;
    LocalTensor<T> partialX_, partialY_, partialM_, compact_, outOffset_, outMask_;
};

template <typename KernelType>
__aicore__ inline void RunKernel(GM_ADDR inputFeatures, GM_ADDR weight, GM_ADDR offset, GM_ADDR mask,
    GM_ADDR gradOutputFeatures, GM_ADDR gradInputFeatures, GM_ADDR gradWeight, GM_ADDR gradOffset, GM_ADDR gradMask,
    const DeformableConv2dGradV2TilingData &tiling, TPipe &pipe) {
    KernelType kernel;
    kernel.Init(inputFeatures, weight, offset, mask, gradOutputFeatures, gradInputFeatures, gradWeight, gradOffset,
        gradMask, tiling, pipe);
    kernel.Process();
}
} // namespace MdcnCvStream

extern "C" __global__ __aicore__ void deformable_conv2d_grad_v2(GM_ADDR inputFeatures, GM_ADDR weight, GM_ADDR bias,
    GM_ADDR offset, GM_ADDR mask, GM_ADDR gradOutputFeatures, GM_ADDR gradInputFeatures, GM_ADDR gradWeight,
    GM_ADDR gradBias, GM_ADDR gradOffset, GM_ADDR gradMask, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    TPipe pipe;
    using T = DTYPE_INPUTFEATURES;
    using namespace MdcnCvStream;
    // Host tiling rejects channel counts outside these four compiled Cin/Cout combinations.
    if (tilingData.cIn == 256 && tilingData.cOut == 256) {
        RunKernel<Kernel<T, 256, 256>>(inputFeatures, weight, offset, mask, gradOutputFeatures, gradInputFeatures,
            gradWeight, gradOffset, gradMask, tilingData, pipe);
    } else if (tilingData.cIn == 256 && tilingData.cOut == 512) {
        RunKernel<Kernel<T, 256, 512>>(inputFeatures, weight, offset, mask, gradOutputFeatures, gradInputFeatures,
            gradWeight, gradOffset, gradMask, tilingData, pipe);
    } else if (tilingData.cIn == 512 && tilingData.cOut == 256) {
        RunKernel<Kernel<T, 512, 256>>(inputFeatures, weight, offset, mask, gradOutputFeatures, gradInputFeatures,
            gradWeight, gradOffset, gradMask, tilingData, pipe);
    } else if (tilingData.cIn == 512 && tilingData.cOut == 512) {
        RunKernel<Kernel<T, 512, 512>>(inputFeatures, weight, offset, mask, gradOutputFeatures, gradInputFeatures,
            gradWeight, gradOffset, gradMask, tilingData, pipe);
    }
}
