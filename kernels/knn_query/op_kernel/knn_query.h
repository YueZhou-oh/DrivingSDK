/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef _KNN_QUERY_H_
#define _KNN_QUERY_H_
#include <type_traits>
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

// Multi-version CANN compatibility: if CANN_VERSION_MAJOR is undefined or < 9, Compares is absent;
// map Compares to CompareScalar (identical 5-arg signature). Callers only use Compares.
#if !defined(CANN_VERSION_MAJOR) || (CANN_VERSION_MAJOR < 9)
#define Compares(dst, src, scalar, mode, count) CompareScalar(dst, src, scalar, mode, count)
#else
// CANN >= 9: native Compares, nothing to do.
#endif

// Standalone KnnQuery operator kernel: this file holds the main template
// KnnQueryKernel<T,U,TilingT,MODE> (MODE=1/2). It is independent from the dense knn op.
namespace AscendC {
// ===== MODE=1/2 query engine =====
// Semantics match the reference knnquery_cuda_kernel (v1: sentinel idx=-1/dist2=1e10).
// - v2 (MODE=2, pad_start) only changes the heap init constant: unfilled idx = batch start,
//   dist2 sentinel stays 1e10; n < 2^31 is checked by the host.
// - Per query point: linearly scan offset/new_offset for the batch boundary, compute chunked
//   vectorized distances, maintain a scalar max-heap top-k, then heap-sort ascending.
//   d2 = Sub -> Mul -> Add (no FMA) to match the reference bit-exactly.
// - Inputs xyz/new_xyz are transposed (3,n)/(3,m); GM access uses DataCopyPad; vector counts are
//   CHUNK(2048) or AlignUp8(nsample); tail padding lanes are sentinelized via Compare+Select.
// - Main data flow: double-buffered TQue<VECIN/VECOUT>; bounds loaded once (TBuf + MTE2_S); heap in UB.
// - Source reuse, index int32, and gating follow the original engine; results are bit-identical to
//   the per-point path (reuse only removes duplicate loads, never changes decisions).
// - UB usage is about 106KB/192KB.
template <typename T, typename U, typename TilingT, int MODE> class KnnQueryKernel {
    static_assert(MODE == 1 || MODE == 2, "KnnQueryKernel query engine requires MODE=1(v1) or MODE=2(v2 pad_start)");
    static_assert(std::is_same<T, float>::value && std::is_same<U, int32_t>::value,
        "KnnQueryKernel query engine only supports fp32 coords/int32 idx (sentinel 1e10 needs fp32)");

  public:
    static constexpr bool PAD_START = (MODE == 2); // v2: unfilled idx sentinel = batch start

    // Engine constants (independent class from the dense knn op).
    static constexpr uint32_t CHUNK = 2048; // chunk vector width (power of two, >=8)
    static constexpr uint32_t DOUBLE_BUFFER = 2;
    static constexpr uint32_t HEAP_FLOATS = 128; // heap capacity; host/tiling enforce nsample <= this
    static constexpr uint32_t HEAP_STRIDE = 2 * HEAP_FLOATS; // 256 floats: dist[128]+idx[128]
    static constexpr uint32_t OFF_SLOT_INTS = 512; // offBuf slot capacity (host enforces b <= 512)
    static constexpr uint64_t MAX_INDEXABLE_POINTS = 0x7FFFFFFFULL; // int32 indexable limit (host-enforced)
    static constexpr uint32_t QUERY_GROUP_MAX = 8; // max source-reuse group (8KB heap UB budget)
    static constexpr float SENTINEL_DIST = 1e10f; // unfilled distance sentinel (fp32-exact)
    static constexpr int32_t SENTINEL_IDX = -1; // unfilled index sentinel
    static constexpr uint32_t SCAN_BLOCK = 16; // gating sub-block width = ReduceMin count
    static constexpr float NO_CAND = 1.0e9f; // no-candidate marker (> max lane 2047)
    static constexpr uint32_t GATE_STRIDE = 8; // gating result stride (32B aligned)
    static constexpr uint32_t Q_SEG = 512; // query-coord segment width (qBuf 6KB)
    // MTE UB addresses must be 32B aligned: qBuf/heapBuf/outBuf slots step by 8 elements.
    static constexpr uint32_t HEAP_DIST_SLOT = 0; // bestDist float[128]
    static constexpr uint32_t HEAP_IDX_SLOT = 128; // bestIdx int32[128]
    static constexpr uint32_t OUT_IDX_SLOT = 0; // outBuf idx row int32 [0,128)
    static constexpr uint32_t OUT_D2_SLOT = 128; // outBuf dist2 row float [128,256)

    __aicore__ inline KnnQueryKernel() = delete;

    __aicore__ inline ~KnnQueryKernel() = default;

    // Ctor signature: dist/idx output order follows the KnnQuery OpDef (the facade swaps to (idx, dist2)).
    __aicore__ inline KnnQueryKernel(GM_ADDR xyz, GM_ADDR newXyz, GM_ADDR offset, GM_ADDR newOffset, GM_ADDR dist,
        GM_ADDR idx, const TilingT *tiling, TPipe *pipe)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        mTotal_ = tiling->mTotal;
        nTotal_ = tiling->nTotal;
        mPerCore_ = tiling->mPerCore;
        batchNum_ = tiling->batchNum;
        nsample_ = static_cast<uint32_t>(tiling->nsample);
        // Defensive check: host/csrc validate nsample in [1,128]; guard against out-of-range tiling
        // that would overflow the 128-slot heap in Reheap/HeapSort.
        ASSERT(nsample_ > 0 && nsample_ <= HEAP_FLOATS && "query engine requires 0 < nsample <= HEAP_FLOATS(128)");
        // Source-reuse group size from host; clamp to [1, QUERY_GROUP_MAX].
        uint64_t grp = tiling->queryGroupSize;
        queryGroupSize_ = static_cast<uint32_t>(grp < 1 ? 1 : (grp > QUERY_GROUP_MAX ? QUERY_GROUP_MAX : grp));
        xyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(xyz));
        newXyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(newXyz));
        offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(offset));
        newOffsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(newOffset));
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U *>(idx));
        dist2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(dist));
        InitBuffer();
        InitEvent();
    }

    __aicore__ inline void Process() {
        // Host-enforced contract (tiling + csrc): 0 < nsample_ <= HEAP_FLOATS and nTotal_ <= 2^31-1.
        // Re-check here because ASSERT can be compiled out in release builds; returning early
        // avoids OOB heap access (Reheap/HeapSort) and int32 index overflow.
        if ((nsample_ == 0) || (nsample_ > HEAP_FLOATS) || (nTotal_ > MAX_INDEXABLE_POINTS)) {
            return;
        }
        LoadBounds();
        InitLaneIdx();
        uint64_t coreStart = static_cast<uint64_t>(blkIdx_) * mPerCore_;
        if (coreStart > mTotal_) {
            coreStart = mTotal_;
        }
        uint64_t coreEnd = coreStart + mPerCore_;
        if (coreEnd > mTotal_) {
            coreEnd = mTotal_; // last core clamps naturally
        }
        // Batch-prefetch query coords per Q_SEG segment (one event per segment).
        // Within a segment, split into runs by batch: up to queryGroupSize_ consecutive queries share loads.
        auto offUb = offBuf_.Get<int32_t>();
        for (uint64_t segStart = coreStart; segStart < coreEnd; segStart += Q_SEG) {
            uint64_t segCnt = coreEnd - segStart;
            segCnt = segCnt > Q_SEG ? Q_SEG : segCnt;
            LoadQuerySegs(segStart, segCnt);
            uint64_t segEnd = segStart + segCnt;
            uint64_t pt = segStart;
            while (pt < segEnd) {
                uint32_t bt = 0;
                while (bt < batchNum_ && pt >= static_cast<uint64_t>(offUb.GetValue(OFF_SLOT_INTS + bt))) {
                    ++bt;
                }
                int32_t start = 0;
                int32_t end = 0;
                uint64_t runEnd = pt + 1; // always advance by at least 1 point
                if (bt < batchNum_) {
                    start = bt == 0 ? 0 : offUb.GetValue(bt - 1);
                    end = offUb.GetValue(bt);
                    // Clamp out-of-range offsets to [0, n]; start>=end becomes an all-sentinel row.
                    if (start < 0) {
                        start = 0;
                    }
                    if (end < 0 || static_cast<uint64_t>(end) > nTotal_) {
                        end = end < 0 ? 0 : static_cast<int32_t>(nTotal_);
                    }
                    uint64_t bEnd = static_cast<uint64_t>(offUb.GetValue(OFF_SLOT_INTS + bt));
                    if (bEnd > segEnd) {
                        bEnd = segEnd;
                    }
                    if (bEnd > pt + queryGroupSize_) {
                        bEnd = pt + queryGroupSize_;
                    }
                    if (bEnd > runEnd) {
                        runEnd = bEnd;
                    }
                }
                ProcessQueryGroup(pt, static_cast<uint32_t>(runEnd - pt), pt - segStart, start, end);
                pt = runEnd;
            }
        }
    }

  private:
    __aicore__ inline void InitBuffer() {
        pipe_->InitBuffer(offBuf_, OFF_SLOT_INTS * 2 * sizeof(int32_t)); // 4KB: offset/new_offset slots
        pipe_->InitBuffer(qBuf_, 3 * Q_SEG * sizeof(float)); // 6KB: query coord segment
        pipe_->InitBuffer(xyzQue_, DOUBLE_BUFFER, 3 * CHUNK * sizeof(float)); // 48KB: source chunk
        pipe_->InitBuffer(d2Buf_, CHUNK * sizeof(float)); // 8KB: distance vector
        pipe_->InitBuffer(wBuf_, CHUNK * sizeof(float)); // 8KB: component-square scratch
        pipe_->InitBuffer(laneBuf_, CHUNK * sizeof(float)); // 8KB: lane index
        pipe_->InitBuffer(maskBuf_, CHUNK * sizeof(uint8_t)); // 2KB: tail mask
        pipe_->InitBuffer(heapBuf_, QUERY_GROUP_MAX * HEAP_STRIDE * sizeof(float)); // 8KB: G_MAX heaps
        pipe_->InitBuffer(outQue_, DOUBLE_BUFFER, 2 * HEAP_FLOATS * sizeof(float)); // 2KB: idx/dist2 staging
        pipe_->InitBuffer(gateBuf_,
            (CHUNK / SCAN_BLOCK) * GATE_STRIDE * sizeof(float)); // 4KB: block-min/first-candidate slots
        pipe_->InitBuffer(redTmpBuf_, CHUNK * sizeof(float)); // 8KB: ReduceMin shared temp
    }

    __aicore__ inline void InitEvent() { mte2SEvtID_ = pipe_->FetchEventID(HardEvent::MTE2_S); }

    // Load batch bounds once (TBuf + MTE2_S; read-only afterwards).
    __aicore__ inline void LoadBounds() {
        auto offUb = offBuf_.Get<int32_t>();
        DataCopyPad(
            offUb[0], offsetGm_[0], {1, static_cast<uint32_t>(batchNum_ * sizeof(int32_t)), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(offUb[OFF_SLOT_INTS], newOffsetGm_[0],
            {1, static_cast<uint32_t>(batchNum_ * sizeof(int32_t)), 0, 0, 0}, {true, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
        WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
    }

    __aicore__ inline void InitLaneIdx() {
        auto lane = laneBuf_.Get<float>();
        // Lane indices 0..2047 are fp32-exact (<2^24); used as the tail mask reference.
        CreateVecIndex(lane, 0.0f, CHUNK);
    }

    // Load a query-coord segment: 3 DataCopyPad + 1 MTE2_S event per segment (fixed Q_SEG, qBuf 6KB).
    __aicore__ inline void LoadQuerySegs(uint64_t segStart, uint64_t cnt) {
        auto q = qBuf_.Get<float>();
        DataCopyPad(
            q[0], newXyzGm_[segStart], {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(q[Q_SEG], newXyzGm_[mTotal_ + segStart], {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0},
            {true, 0, 0, 0});
        DataCopyPad(q[Q_SEG * 2], newXyzGm_[mTotal_ * 2 + segStart],
            {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(mte2SEvtID_);
        WaitFlag<HardEvent::MTE2_S>(mte2SEvtID_);
    }

    // Process a group of up to queryGroupSize_ consecutive queries in the same batch: they share
    // chunk loads and keep independent heaps. Bit-identical to the per-point path; grpCount==1 is
    // the original per-point path.
    __aicore__ inline void ProcessQueryGroup(
        uint64_t grpStart, uint32_t grpCount, uint64_t local0, int32_t start, int32_t end) {
        // Read group query coords into the scalar cache (3 scalar reads per point).
        auto q = qBuf_.Get<float>();
        for (uint32_t g = 0; g < grpCount; ++g) {
            qXCache_[g] = q.GetValue(local0 + g);
            qYCache_[g] = q.GetValue(Q_SEG + local0 + g);
            qZCache_[g] = q.GetValue(Q_SEG * 2 + local0 + g);
        }
        auto heapF = heapBuf_.Get<float>();
        auto heapI = heapF.ReinterpretCast<int32_t>();
        // Heap reset: dist2 sentinel 1e10 in both modes; idx sentinel v1=-1 / v2=batch start.
        // v2 only changes this init constant, keeping the insertion/heap-sort sequence identical.
        for (uint32_t g = 0; g < grpCount; ++g) {
            LocalTensor<float> bestDistG = heapF[g * HEAP_STRIDE + HEAP_DIST_SLOT];
            LocalTensor<int32_t> bestIdxG = heapI[g * HEAP_STRIDE + HEAP_IDX_SLOT];
            Duplicate(bestDistG, SENTINEL_DIST, HEAP_FLOATS);
            if (PAD_START) {
                Duplicate(bestIdxG, start, HEAP_FLOATS);
            } else {
                Duplicate(bestIdxG, SENTINEL_IDX, HEAP_FLOATS);
            }
            heapMaxArr_[g] = SENTINEL_DIST; // register mirror of the heap root, refreshed on insert
        }
        for (int32_t chunkBase = start; chunkBase < end; chunkBase += static_cast<int32_t>(CHUNK)) {
            int32_t valid = end - chunkBase;
            valid = valid > static_cast<int32_t>(CHUNK) ? static_cast<int32_t>(CHUNK) : valid;
            ProcessQueryChunk(grpCount, chunkBase, valid);
        }
        // Per point: HeapSort ascending then write the row. A barrier orders the S-sort writes before V reads.
        for (uint32_t g = 0; g < grpCount; ++g) {
            LocalTensor<float> bestDistG = heapF[g * HEAP_STRIDE + HEAP_DIST_SLOT];
            LocalTensor<int32_t> bestIdxG = heapI[g * HEAP_STRIDE + HEAP_IDX_SLOT];
            HeapSort(bestDistG, bestIdxG);
            PipeBarrier<PIPE_ALL>(); // S->V: heap writes complete before the V output copy reads.
            uint64_t pt = grpStart + g;
            auto out = outQue_.AllocTensor<float>();
            // Indices are already int32: Adds(+0) is an identity copy; dist2 adds +0.0f bit-exactly.
            Adds(out[OUT_IDX_SLOT].ReinterpretCast<int32_t>(), bestIdxG, 0, AlignUp8(nsample_));
            Adds(out[OUT_D2_SLOT], bestDistG, 0.0f, AlignUp8(nsample_));
            outQue_.EnQue(out);
            out = outQue_.DeQue<float>(); // V->MTE3 ordering guard
            DataCopyPad(idxGm_[pt * nsample_], out[OUT_IDX_SLOT].ReinterpretCast<int32_t>(),
                {1, static_cast<uint32_t>(nsample_ * sizeof(int32_t)), 0, 0, 0});
            // dist2Gm_ stores SQUARED distance (d2 = dx^2+dy^2+dz^2, sentinel 1e10); the kernel does
            // NOT take sqrt. The Python facade (knn_query.py) applies sqrt -> Euclidean distance (1e5).
            DataCopyPad(dist2Gm_[pt * nsample_], out[OUT_D2_SLOT],
                {1, static_cast<uint32_t>(nsample_ * sizeof(float)), 0, 0, 0});
            outQue_.FreeTensor(out);
        }
    }

    // One chunk shared by the group: load 3 coord arrays, compute distances + tail sentinel + gating,
    // then the S pipeline scans and maintains each point's max-heap.
    __aicore__ inline void ProcessQueryChunk(uint32_t grpCount, int32_t chunkBase, int32_t valid) {
        auto dUb = d2Buf_.Get<float>();
        auto wUb = wBuf_.Get<float>();

        // MTE2: three 1D contiguous coord arrays ((3, n) transposed layout); the group shares this load.
        LocalTensor<float> xyzUb = xyzQue_.AllocTensor<float>();
        DataCopyPad(
            xyzUb[0], xyzGm_[chunkBase], {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(xyzUb[CHUNK], xyzGm_[nTotal_ + chunkBase],
            {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        DataCopyPad(xyzUb[CHUNK * 2], xyzGm_[nTotal_ * 2 + chunkBase],
            {1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
        xyzQue_.EnQue(xyzUb);
        xyzUb = xyzQue_.DeQue<float>(); // MTE2->V ordering guard

        LocalTensor<float> xSeg = xyzUb[0];
        LocalTensor<float> ySeg = xyzUb[CHUNK];
        LocalTensor<float> zSeg = xyzUb[CHUNK * 2];
        auto heapF = heapBuf_.Get<float>();
        auto heapI = heapF.ReinterpretCast<int32_t>();
        for (uint32_t g = 0; g < grpCount; ++g) {
            LocalTensor<float> bestDistG = heapF[g * HEAP_STRIDE + HEAP_DIST_SLOT];
            LocalTensor<int32_t> bestIdxG = heapI[g * HEAP_STRIDE + HEAP_IDX_SLOT];
            // V: d2 = dx*dx + dy*dy + dz*dz (same order/precision as the reference, no FMA).
            Duplicate(dUb, qXCache_[g], CHUNK);
            Sub(dUb, xSeg, dUb, CHUNK);
            Mul(dUb, dUb, dUb, CHUNK);
            Duplicate(wUb, qYCache_[g], CHUNK);
            Sub(wUb, ySeg, wUb, CHUNK);
            Mul(wUb, wUb, wUb, CHUNK);
            Add(dUb, dUb, wUb, CHUNK);
            Duplicate(wUb, qZCache_[g], CHUNK);
            Sub(wUb, zSeg, wUb, CHUNK);
            Mul(wUb, wUb, wUb, CHUNK);
            Add(dUb, dUb, wUb, CHUNK);

            // Sentinelize the tail: lanes >= valid are set to 1e10 so they never enter the heap.
            // A full chunk has no padding, so skip Compare+Select.
            if (valid < static_cast<int32_t>(CHUNK)) {
                auto lane = laneBuf_.Get<float>();
                auto maskUb = maskBuf_.Get<uint8_t>();
                Compares(maskUb, lane, static_cast<float>(valid), CMPMODE::LT, CHUNK);
                Select(dUb, maskUb, dUb, SENTINEL_DIST, SELMODE::VSEL_TENSOR_SCALAR_MODE, CHUNK);
            }

            // Gating using the heap root at chunk entry. If the heap is full, mark candidates
            // (d2 < root) and locate the first candidate per SCAN_BLOCK sub-block; wBuf is reused
            // as the flag buffer. If not full, skip V gating and scan all.
            float heapMax0 = heapMaxArr_[g]; // heap root at chunk entry
            bool gated = heapMax0 < SENTINEL_DIST; // heap full <=> root < 1e10
            if (gated) {
                auto lane = laneBuf_.Get<float>();
                auto maskUb = maskBuf_.Get<uint8_t>();
                Compares(maskUb, dUb, heapMax0, CMPMODE::LT, CHUNK); // mask = candidate (padding 1e10 is never one)
                Select(wUb, maskUb, lane, NO_CAND, SELMODE::VSEL_TENSOR_SCALAR_MODE, CHUNK);
                auto gate = gateBuf_.Get<float>();
                auto redTmp = redTmpBuf_.Get<float>();
                for (int32_t sub = 0; sub < valid; sub += static_cast<int32_t>(SCAN_BLOCK)) {
                    ReduceMin<float>(gate[sub / static_cast<int32_t>(SCAN_BLOCK) * GATE_STRIDE], wUb[sub], redTmp,
                        static_cast<int32_t>(SCAN_BLOCK));
                }
            } else {
                // Not-full heap: compute per-SCAN_BLOCK min of d2 into gateBuf for block-level skipping.
                // Tail lanes are sentinelized, so the block min stays conservative.
                auto gate = gateBuf_.Get<float>();
                auto redTmp = redTmpBuf_.Get<float>();
                for (int32_t sub = 0; sub < valid; sub += static_cast<int32_t>(SCAN_BLOCK)) {
                    ReduceMin<float>(gate[sub / static_cast<int32_t>(SCAN_BLOCK) * GATE_STRIDE], dUb[sub], redTmp,
                        static_cast<int32_t>(SCAN_BLOCK));
                }
            }

            // The last V read of the source chunk happens at the final point's d2 computation.
            // Free the queue slot after that so the next chunk's MTE2 can overlap.
            if (g + 1 == grpCount) {
                xyzQue_.FreeTensor(xyzUb);
            }

            PipeBarrier<PIPE_ALL>(); // V->S: distances (and gating) are ready before scalar reads.

            // S-pipeline scan: for sub-blocks with a candidate, scan from the first candidate lane,
            // inserting when d2 < current root. Skipping non-candidate blocks keeps the insertion
            // sequence identical to a full scan.
            if (gated) {
                auto gate = gateBuf_.Get<float>();
                for (int32_t sub = 0; sub < valid; sub += static_cast<int32_t>(SCAN_BLOCK)) {
                    float first = gate.GetValue(sub / static_cast<int32_t>(SCAN_BLOCK) * GATE_STRIDE);
                    if (first < NO_CAND) {
                        int32_t subEnd = sub + static_cast<int32_t>(SCAN_BLOCK);
                        if (subEnd > valid) {
                            subEnd = valid;
                        }
                        for (int32_t i = static_cast<int32_t>(first); i < subEnd; ++i) {
                            float d2 = dUb.GetValue(i);
                            if (d2 < heapMaxArr_[g]) {
                                heapMaxArr_[g] =
                                    Reheap(bestDistG, bestIdxG, static_cast<int32_t>(nsample_), d2, chunkBase + i);
                            }
                        }
                    }
                }
            } else {
                // Not-full heap: scan sub-blocks whose block min < current root, from the block start.
                // During fill (root=1e10) the gate degenerates to a full scan; once full, root only
                // decreases, so skipping blocks with d2 >= block min is safe and bit-identical.
                // NaN-safe: a NaN source point poisons the block min (ReduceMin propagates NaN), so a
                // poisoned min must never cause the block to be skipped. Scan whenever the block min
                // is NaN or a real value < root; the strict `d2 < root` test then drops NaN/Inf lanes,
                // matching the golden.
                auto gate = gateBuf_.Get<float>();
                for (int32_t sub = 0; sub < valid; sub += static_cast<int32_t>(SCAN_BLOCK)) {
                    float gateVal = gate.GetValue(sub / static_cast<int32_t>(SCAN_BLOCK) * GATE_STRIDE);
                    if ((gateVal != gateVal) || (gateVal < heapMaxArr_[g])) {
                        int32_t subEnd = sub + static_cast<int32_t>(SCAN_BLOCK);
                        if (subEnd > valid) {
                            subEnd = valid;
                        }
                        for (int32_t i = sub; i < subEnd; ++i) {
                            float d2 = dUb.GetValue(i);
                            if (d2 < heapMaxArr_[g]) {
                                heapMaxArr_[g] =
                                    Reheap(bestDistG, bestIdxG, static_cast<int32_t>(nsample_), d2, chunkBase + i);
                            }
                        }
                    }
                }
            }
            PipeBarrier<PIPE_ALL>(); // S->V: scalar read/write done before the next V reuses d2Buf.
        }
    }

    // Max-heap sift-down (hold-and-sink). The value to sink (holdD/holdI) is passed in registers;
    // returns the new root so the caller needs no GetValue(0). holdI/idx are int32; decisions
    // depend only on dist, so the final heap is bit-identical to the float version.
    // Slot 0 is never read before being overwritten.
    __aicore__ inline float Reheap(
        LocalTensor<float> &dist, LocalTensor<int32_t> &idx, int32_t k, float holdD, int32_t holdI) {
        int32_t root = 0;
        int32_t child = root * 2 + 1;
        float newRoot = holdD; // no sift-down <=> root stays holdD
        while (child < k) {
            float childD = dist.GetValue(child);
            if (child + 1 < k) {
                float childD1 = dist.GetValue(child + 1);
                if (childD1 > childD) {
                    ++child;
                    childD = childD1;
                }
            }
            if (holdD > childD) {
                break;
            }
            dist.SetValue(root, childD); // move the larger child up into the hole
            idx.SetValue(root, idx.GetValue(child));
            if (root == 0) {
                newRoot = childD; // first-level move value = new root (register mirror)
            }
            root = child;
            child = root * 2 + 1;
        }
        dist.SetValue(root, holdD);
        idx.SetValue(root, holdI);
        return newRoot;
    }

    // In-place ascending heap sort (matches reference heap_sort). The old root value is passed to
    // Reheap in registers; slot 0 is never pre-written.
    __aicore__ inline void HeapSort(LocalTensor<float> &dist, LocalTensor<int32_t> &idx) {
        for (int32_t i = static_cast<int32_t>(nsample_) - 1; i > 0; --i) {
            float rootD = dist.GetValue(0);
            int32_t rootI = idx.GetValue(0);
            float leafD = dist.GetValue(i);
            int32_t leafI = idx.GetValue(i);
            dist.SetValue(i, rootD);
            idx.SetValue(i, rootI);
            Reheap(dist, idx, i, leafD, leafI);
        }
    }

    __aicore__ inline uint32_t AlignUp8(uint32_t v) { return (v + 7) / 8 * 8; }

  private:
    TPipe *pipe_;
    uint32_t blkIdx_;
    uint64_t mTotal_;
    uint64_t nTotal_;
    uint64_t mPerCore_;
    uint64_t batchNum_;
    uint32_t nsample_;

    GlobalTensor<T> xyzGm_;
    GlobalTensor<T> newXyzGm_;
    GlobalTensor<int32_t> offsetGm_;
    GlobalTensor<int32_t> newOffsetGm_;
    GlobalTensor<U> idxGm_;
    GlobalTensor<T> dist2Gm_;

    TQue<TPosition::VECIN, DOUBLE_BUFFER> xyzQue_;
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> outQue_;
    TBuf<TPosition::VECCALC> offBuf_;
    TBuf<TPosition::VECCALC> qBuf_;
    TBuf<TPosition::VECCALC> d2Buf_;
    TBuf<TPosition::VECCALC> wBuf_;
    TBuf<TPosition::VECCALC> laneBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> heapBuf_;
    TBuf<TPosition::VECCALC> gateBuf_;
    TBuf<TPosition::VECCALC> redTmpBuf_;

    // Per-group scalar caches (grpCount <= QUERY_GROUP_MAX; always write [0,grpCount) before reading).
    float qXCache_[QUERY_GROUP_MAX];
    float qYCache_[QUERY_GROUP_MAX];
    float qZCache_[QUERY_GROUP_MAX];
    float heapMaxArr_[QUERY_GROUP_MAX]; // per-point register mirror of the heap root
    uint32_t queryGroupSize_; // group size from host, clamped to [1, QUERY_GROUP_MAX]

    TEventID mte2SEvtID_;
};
} // namespace AscendC

#endif // _KNN_QUERY_H_
