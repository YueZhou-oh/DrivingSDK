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

#define ENABLE_CV_COMM_VIA_SSBUF 1
#include "kernel_operator.h"
#include "deformable_conv2d_utils.h"

using namespace AscendC;

namespace DeformableConv2dForwardCv {
using DeformableConv2dDetail::KERNEL_POINTS;
using DeformableConv2dDetail::KERNEL_W;
using DeformableConv2dDetail::MASK_ELEMS;
using DeformableConv2dDetail::OFFSET_ELEMS;

constexpr int32_t L0_AB_CAPACITY_BYTES = 64 * 1024;
constexpr int32_t L0C_CAPACITY_BYTES = 256 * 1024;
constexpr int32_t L1_CAPACITY_BYTES = 512 * 1024;
constexpr int32_t META_STRIDE = 16;
constexpr uint16_t COL_READY = 8;
constexpr uint16_t COL_FREE = 11;
constexpr FixpipeConfig OUTPUT_CONFIG{CO2Layout::ROW_MAJOR, false};

template <typename T, int32_t ROWS, int32_t CHANNELS, int32_t WEIGHT_COLUMNS, int32_t COLUMN_SLOTS, int32_t BATCH>
class DeformableConv2dV2Kernel {
    static constexpr int32_t C0 = 32 / sizeof(T);
    static constexpr int32_t VECTOR_ELEMENTS = 256 / sizeof(T);
    static constexpr int32_t HALF_ROWS = ROWS / 2;
    static constexpr int32_t OFFSET_STRIDE = (OFFSET_ELEMS + C0 - 1) / C0 * C0;
    // Each ping-pong slot can use half of L0A and L0B.
    static constexpr int32_t K_STEP =
        L0_AB_CAPACITY_BYTES / (2 * sizeof(T) * (ROWS > WEIGHT_COLUMNS ? ROWS : WEIGHT_COLUMNS));

    static constexpr bool PREPACK_WEIGHTS = std::is_same<T, half>::value && WEIGHT_COLUMNS == 512;
    static constexpr int32_t PACK_ROWS = 32;
    static constexpr int32_t MAX_OUTPUTS = L0C_CAPACITY_BYTES / (ROWS * sizeof(float));
    static constexpr int32_t A_SLOT = ROWS * CHANNELS;
    static constexpr int32_t WEIGHT_BASE = COLUMN_SLOTS * A_SLOT;
    static constexpr int32_t L1_WEIGHT_ELEMENTS = L1_CAPACITY_BYTES / sizeof(T) - WEIGHT_BASE;
    // Direct ND2NZ copies use the largest channel block that leaves room for two B slots.
    static constexpr int32_t DIRECT_WEIGHT_CAPACITY = L1_WEIGHT_ELEMENTS / (2 * WEIGHT_COLUMNS);
    static constexpr int32_t WEIGHT_CHANNELS =
        PREPACK_WEIGHTS ? K_STEP : (CHANNELS < DIRECT_WEIGHT_CAPACITY ? CHANNELS : DIRECT_WEIGHT_CAPACITY);
    static constexpr int32_t WEIGHT_SLOTS = L1_WEIGHT_ELEMENTS / (WEIGHT_CHANNELS * WEIGHT_COLUMNS);
    static constexpr int32_t WEIGHT_BUFFERS = WEIGHT_SLOTS > 8 ? 8 : WEIGHT_SLOTS;
    static constexpr int32_t META_BYTES = HALF_ROWS * (OFFSET_STRIDE * sizeof(T) + 4 * META_STRIDE * sizeof(T)) +
        5 * 256 + KERNEL_POINTS * HALF_ROWS * sizeof(int32_t);
    static constexpr int32_t UB_BYTES = META_BYTES + 2 * (4 + 2) * BATCH * CHANNELS * sizeof(T);

  public:
    __aicore__ inline void Init(GM_ADDR inputFeatures, GM_ADDR offset, GM_ADDR mask, GM_ADDR weight,
        GM_ADDR outputFeatures, GM_ADDR offsetOutput, const DeformableConv2dV2TilingData &tiling, TPipe &pipe,
        GM_ADDR workspace = nullptr) {
        inputFeaturesGm_.SetGlobalBuffer((__gm__ T *)inputFeatures);
        offsetGm_.SetGlobalBuffer((__gm__ T *)offset);
        maskGm_.SetGlobalBuffer((__gm__ T *)mask);
        weightGm_.SetGlobalBuffer((__gm__ T *)weight);
        if constexpr (PREPACK_WEIGHTS) {
            packedWeightGm_.SetGlobalBuffer((__gm__ T *)workspace);
        }
        outputFeaturesGm_.SetGlobalBuffer((__gm__ T *)outputFeatures);
        outputFeaturesGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        img2colMatGm_.SetGlobalBuffer((__gm__ T *)offsetOutput);
        img2colMatGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

        int32_t core = GetBlockIdx();
        if ASCEND_IS_AIV {
            core /= 2;
        }
        coreTaskCount_ = tiling.coreTaskCount + (core < tiling.bigCoreCount ? 1 : 0);
        taskStartOffset_ = core * tiling.coreTaskCount + min(core, (int32_t)tiling.bigCoreCount);
        outHeight_ = tiling.hOut;
        outWidth_ = tiling.wOut;
        inverseOutWidth_ = 1.0f / outWidth_;
        outChannels_ = tiling.cOut;
        allowHf32_ = tiling.allowHf32;
        pipe_ = &pipe;

        if ASCEND_IS_AIC {
            pipe.InitBuffer(l1Buf_, (WEIGHT_BASE + WEIGHT_BUFFERS * WEIGHT_CHANNELS * WEIGHT_COLUMNS) * sizeof(T));
            pipe.InitBuffer(l0ABuf_, 2 * ROWS * K_STEP * sizeof(T));
            pipe.InitBuffer(l0BBuf_, 2 * K_STEP * WEIGHT_COLUMNS * sizeof(T));
            pipe.InitBuffer(l0CBuf_, ROWS * MAX_OUTPUTS * sizeof(float));
            for (int32_t slot = 0; slot < 2; ++slot) {
                l0FreeEventIds_[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
            }
        }
        if ASCEND_IS_AIV {
            pipe.InitBuffer(ubBuf_, UB_BYTES);
            inputOffsetLocal_ = ubBuf_.Get<T>();
            fracHeightLocal_ = inputOffsetLocal_[HALF_ROWS * OFFSET_STRIDE + VECTOR_ELEMENTS];
            fracWidthLocal_ = fracHeightLocal_[HALF_ROWS * META_STRIDE + VECTOR_ELEMENTS];
            maskBufferLocal_ = fracWidthLocal_[HALF_ROWS * META_STRIDE + VECTOR_ELEMENTS];
            maskLocal_ = maskBufferLocal_;
            inputFeaturesLocal_ = maskBufferLocal_[2 * (HALF_ROWS * META_STRIDE + VECTOR_ELEMENTS)];
            img2colNdLocal_ = inputFeaturesLocal_[2 * 4 * BATCH * CHANNELS];
            img2colNzLocal_ = img2colNdLocal_[2 * BATCH * CHANNELS];
            encodedOffsetsLocal_ = img2colNzLocal_[2 * BATCH * CHANNELS].template ReinterpretCast<int32_t>();
        }
    }

    __aicore__ inline void Process() {
        if constexpr (PREPACK_WEIGHTS) {
            if ASCEND_IS_AIV {
                PackWeights();
            }
            PipeBarrier<PIPE_ALL>();
            // Every AIC and AIV participates, including cores with no output rows.
            SyncAll<false>();
        }
        if ASCEND_IS_AIV {
            for (int32_t slot = 0; slot < 2; ++slot) {
                SetFlag<HardEvent::V_MTE2>(slot);
                SetFlag<HardEvent::MTE3_V>(slot);
            }
        }
        if ASCEND_IS_AIC {
            SetMMLayoutTransform(1);
            // Both L0 slots are initially free, including on cores with no output rows.
            for (int32_t slot = 0; slot < 2; ++slot) {
                SetFlag<HardEvent::M_MTE1>(l0FreeEventIds_[slot]);
            }
            if constexpr (sizeof(T) == sizeof(float)) {
                SetHF32Mode(allowHf32_);
                SetHF32TransMode(true);
            }
        }
        // Bound L0C usage independently of Cout. Each output tile reuses the same CV pipeline.
        for (outputChannelOffset_ = 0; outputChannelOffset_ < outChannels_;
             outputChannelOffset_ += outputTileChannels_) {
            outputTileChannels_ = min(MAX_OUTPUTS, outChannels_ - outputChannelOffset_);
            if ASCEND_IS_AIC {
                weightTileBase_ = 0;
                weightTilesPerRowTile_ = KERNEL_POINTS * GetWeightTileCount() * WEIGHT_CHUNKS;
                weightTileLimit_ = (coreTaskCount_ + ROWS - 1) / ROWS * weightTilesPerRowTile_;
                if (coreTaskCount_ > 0) {
                    for (int32_t slot = 0; slot < WEIGHT_BUFFERS; ++slot) {
                        LoadWeight(slot);
                    }
                }
            }
            for (int32_t begin = 0; begin < coreTaskCount_; begin += ROWS) {
                const int32_t rows = min(ROWS, coreTaskCount_ - begin);
                if ASCEND_IS_AIV {
                    ProcessVector(taskStartOffset_ + begin, rows);
                }
                if ASCEND_IS_AIC {
                    ProcessCube(taskStartOffset_ + begin, rows);
                }
            }
        }
        if ASCEND_IS_AIV {
            if (coreTaskCount_ > 0) {
                for (int32_t slot = 0; slot < COLUMN_SLOTS; ++slot) {
                    CrossCoreWaitFlag<0x2>(COL_FREE + slot);
                }
            }
            for (int32_t slot = 0; slot < 2; ++slot) {
                WaitFlag<HardEvent::V_MTE2>(slot);
                WaitFlag<HardEvent::MTE3_V>(slot);
            }
        }
        if ASCEND_IS_AIC {
            for (int32_t slot = 0; slot < 2; ++slot) {
                WaitFlag<HardEvent::M_MTE1>(l0FreeEventIds_[slot]);
                pipe_->ReleaseEventID<HardEvent::M_MTE1>(l0FreeEventIds_[slot]);
            }
            PipeBarrier<PIPE_ALL>();
            SetMMLayoutTransform(0);
            if constexpr (sizeof(T) == sizeof(float)) {
                SetHF32Mode(false);
                SetHF32TransMode(false);
            }
        }
    }

  private:
    // Store each output-channel tile as [Cin/C0, CoutTile, C0] for direct GM-to-L1 copies.
    // The feature and ND scratch buffers are reused before interpolation starts.
    __aicore__ inline void PackWeights() {
        const int32_t rowBlocks = outChannels_ / PACK_ROWS;
        auto input = (__local_mem__ T *)inputFeaturesLocal_.GetPhyAddr();
        auto output = (__local_mem__ T *)img2colNdLocal_.GetPhyAddr();
        for (int32_t task = GetBlockIdx(); task < KERNEL_POINTS * rowBlocks; task += GetBlockNum() * 2) {
            const int32_t kernel = task / rowBlocks;
            const int32_t row = task % rowBlocks * PACK_ROWS;
            const int32_t column = row / WEIGHT_COLUMNS * WEIGHT_COLUMNS;
            const int32_t columns = min(WEIGHT_COLUMNS, outChannels_ - column);
            DataCopyPad(inputFeaturesLocal_, weightGm_[((int64_t)row * KERNEL_POINTS + kernel) * CHANNELS],
                {(uint16_t)PACK_ROWS, CHANNELS * sizeof(T), (KERNEL_POINTS - 1) * CHANNELS * sizeof(T), 0, 0},
                {false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            __VEC_SCOPE__ {
                MicroAPI::RegTensor<T> values;
                auto active = MicroAPI::CreateMask<T, MicroAPI::MaskPattern::ALL>();
                for (uint16_t r = 0; r < PACK_ROWS; ++r) {
                    for (uint16_t c = 0; c < CHANNELS / VECTOR_ELEMENTS; ++c) {
                        MicroAPI::DataCopy(values, input + r * CHANNELS + c * VECTOR_ELEMENTS);
                        MicroAPI::StoreAlign<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                            output + c * VECTOR_ELEMENTS * PACK_ROWS + r * C0, values, PACK_ROWS, active);
                    }
                }
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(packedWeightGm_[((int64_t)kernel * outChannels_ + column) * CHANNELS + (row - column) * C0],
                img2colNdLocal_,
                {(uint16_t)(CHANNELS / C0), PACK_ROWS * C0 * sizeof(T), 0,
                    (uint32_t)((columns - PACK_ROWS) * C0 * sizeof(T)), 0});
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
    }

    __aicore__ inline void StageMetadata(int32_t global, int32_t count, int32_t slot) {
        DataCopyPad(inputOffsetLocal_, offsetGm_[(int64_t)global * OFFSET_ELEMS],
            {(uint16_t)count, OFFSET_ELEMS * sizeof(T), 0, 0, 0}, {false, 0, 0, 0});
        auto mask = maskBufferLocal_[slot * (HALF_ROWS * META_STRIDE + VECTOR_ELEMENTS)];
        DataCopyPad(mask, maskGm_[(int64_t)global * MASK_ELEMS], {(uint16_t)count, MASK_ELEMS * sizeof(T), 0, 0, 0},
            {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(2);
    }

    // A SIMD lane represents one output point for the current kernel position.
    __aicore__ inline void DecodeRows(int32_t first, int32_t global, uint16_t tasks) {
        const int32_t batchOffset = global / (outHeight_ * outWidth_) * (outHeight_ * outWidth_);
        const int32_t firstPixel = global - batchOffset;
        const int32_t channels = CHANNELS;
        auto input = (__local_mem__ T *)inputOffsetLocal_.GetPhyAddr() + first * OFFSET_STRIDE;
        auto fractionH = (__local_mem__ T *)fracHeightLocal_.GetPhyAddr() + first * META_STRIDE;
        auto fractionW = (__local_mem__ T *)fracWidthLocal_.GetPhyAddr() + first * META_STRIDE;
        auto addresses = (__local_mem__ int32_t *)encodedOffsetsLocal_.GetPhyAddr() + first;
        __VEC_SCOPE__ {
            MicroAPI::RegTensor<T> heightValues;
            MicroAPI::RegTensor<T> widthValues;
            MicroAPI::RegTensor<T> floorHeight;
            MicroAPI::RegTensor<T> floorWidth;
            MicroAPI::RegTensor<int32_t> baseH;
            MicroAPI::RegTensor<int32_t> baseW;
            MicroAPI::RegTensor<int32_t> hReg;
            MicroAPI::RegTensor<int32_t> wReg;
            MicroAPI::RegTensor<int32_t> topPosReg;
            MicroAPI::RegTensor<int32_t> leftPosReg;
            uint32_t elements = tasks;
            auto maskInt32 = MicroAPI::UpdateMask<int32_t>(elements);
            elements = tasks;
            auto maskValues = MicroAPI::UpdateMask<T>(elements);
            static constexpr MicroAPI::CastTrait integerToFloat = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr MicroAPI::CastTrait floorEven = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
            // Correct the reciprocal estimate in integers before forming pixel coordinates.
            MicroAPI::RegTensor<int32_t> pixels;
            MicroAPI::RegTensor<int32_t> rowStart;
            MicroAPI::RegTensor<int32_t> adjusted;
            MicroAPI::RegTensor<float> pixelFloat;
            MicroAPI::RegTensor<float> rowEstimate;
            MicroAPI::MaskReg belowZero;
            MicroAPI::MaskReg pastWidth;
            MicroAPI::Arange(pixels, firstPixel);
            MicroAPI::Cast<float, int32_t, integerToFloat>(pixelFloat, pixels, maskInt32);
            MicroAPI::Muls(rowEstimate, pixelFloat, inverseOutWidth_, maskInt32);
            MicroAPI::Cast<int32_t, float, floorEven>(baseH, rowEstimate, maskInt32);
            MicroAPI::Muls(rowStart, baseH, outWidth_, maskInt32);
            MicroAPI::Sub(baseW, pixels, rowStart, maskInt32);
            MicroAPI::CompareScalar<int32_t, CMPMODE::LT>(belowZero, baseW, 0, maskInt32);
            MicroAPI::Adds(adjusted, baseH, -1, maskInt32);
            MicroAPI::Select(baseH, adjusted, baseH, belowZero);
            MicroAPI::Adds(adjusted, baseW, outWidth_, maskInt32);
            MicroAPI::Select(baseW, adjusted, baseW, belowZero);
            MicroAPI::CompareScalar<int32_t, CMPMODE::GE>(pastWidth, baseW, outWidth_, maskInt32);
            MicroAPI::Adds(adjusted, baseH, 1, maskInt32);
            MicroAPI::Select(baseH, adjusted, baseH, pastWidth);
            MicroAPI::Adds(adjusted, baseW, -outWidth_, maskInt32);
            MicroAPI::Select(baseW, adjusted, baseW, pastWidth);
            MicroAPI::Adds(baseH, baseH, -1, maskInt32);
            MicroAPI::Adds(baseW, baseW, -1, maskInt32);
            // Row indices and masks are shared by all kernel points.
            using Index = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
            using SignedIndex = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;
            MicroAPI::RegTensor<Index> fractionIndex;
            MicroAPI::Arange((MicroAPI::RegTensor<SignedIndex> &)fractionIndex, 0);
            MicroAPI::Muls(fractionIndex, fractionIndex, (Index)META_STRIDE, maskValues);
            MicroAPI::RegTensor<uint16_t> packedIndex;
            MicroAPI::RegTensor<uint32_t> rowIndices;
            MicroAPI::RegTensor<half> unused;
            MicroAPI::MaskReg maskPacked;
            if constexpr (sizeof(T) == sizeof(half)) {
                MicroAPI::RegTensor<uint16_t> rows;
                MicroAPI::RegTensor<uint16_t> evenIndex;
                MicroAPI::RegTensor<uint16_t> oddIndex;
                MicroAPI::RegTensor<uint16_t> unusedIndex;
                elements = tasks * 2;
                maskPacked = MicroAPI::UpdateMask<half>(elements);
                auto allHalf = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
                MicroAPI::Duplicate(unused, (half)0, allHalf);
                MicroAPI::Arange((MicroAPI::RegTensor<int16_t> &)rows, 0);
                MicroAPI::Muls(evenIndex, rows, (uint16_t)OFFSET_STRIDE, allHalf);
                MicroAPI::Adds(oddIndex, evenIndex, (uint16_t)1, allHalf);
                MicroAPI::Interleave(packedIndex, unusedIndex, evenIndex, oddIndex);
            } else {
                MicroAPI::Arange((MicroAPI::RegTensor<int32_t> &)rowIndices, 0);
                MicroAPI::Muls(rowIndices, rowIndices, (uint32_t)OFFSET_STRIDE, maskInt32);
            }
            for (uint16_t kernel = 0; kernel < KERNEL_POINTS; ++kernel) {
                MicroAPI::Adds(hReg, baseH, (int32_t)(kernel / KERNEL_W), maskInt32);
                MicroAPI::Adds(wReg, baseW, (int32_t)(kernel % KERNEL_W), maskInt32);
                if constexpr (sizeof(T) == sizeof(half)) {
                    MicroAPI::RegTensor<half> packed;
                    MicroAPI::RegTensor<half> heightBaseHalf;
                    MicroAPI::RegTensor<half> widthBaseHalf;
                    MicroAPI::RegTensor<float> heightBaseFloat;
                    MicroAPI::RegTensor<float> widthBaseFloat;
                    MicroAPI::DataCopyGather(packed, input + 2 * kernel, packedIndex, maskPacked);
                    static constexpr MicroAPI::CastTrait evenHalf = {MicroAPI::RegLayout::ZERO,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    static constexpr MicroAPI::CastTrait oddHalf = {MicroAPI::RegLayout::ONE, MicroAPI::SatMode::NO_SAT,
                        MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    static constexpr MicroAPI::CastTrait floorOdd = {MicroAPI::RegLayout::ONE,
                        MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
                    MicroAPI::Cast<float, int32_t, integerToFloat>(heightBaseFloat, hReg, maskInt32);
                    MicroAPI::Cast<float, int32_t, integerToFloat>(widthBaseFloat, wReg, maskInt32);
                    MicroAPI::Cast<half, float, evenHalf>(heightBaseHalf, heightBaseFloat, maskPacked);
                    MicroAPI::Cast<half, float, oddHalf>(widthBaseHalf, widthBaseFloat, maskPacked);
                    MicroAPI::Add(packed, packed, heightBaseHalf, maskPacked);
                    MicroAPI::Add(packed, packed, widthBaseHalf, maskPacked);
                    MicroAPI::DeInterleave(heightValues, widthValues, packed, unused);
                    MicroAPI::Cast<int32_t, half, floorEven>(topPosReg, packed, maskPacked);
                    MicroAPI::Cast<int32_t, half, floorOdd>(leftPosReg, packed, maskPacked);
                } else {
                    MicroAPI::RegTensor<float> heightBaseFloat;
                    MicroAPI::RegTensor<float> widthBaseFloat;
                    MicroAPI::DataCopyGather(heightValues, input + 2 * kernel, rowIndices, maskInt32);
                    MicroAPI::DataCopyGather(widthValues, input + 2 * kernel + 1, rowIndices, maskInt32);
                    MicroAPI::Cast<float, int32_t, integerToFloat>(heightBaseFloat, hReg, maskInt32);
                    MicroAPI::Cast<float, int32_t, integerToFloat>(widthBaseFloat, wReg, maskInt32);
                    MicroAPI::Add(heightValues, heightValues, heightBaseFloat, maskInt32);
                    MicroAPI::Add(widthValues, widthValues, widthBaseFloat, maskInt32);
                    MicroAPI::Cast<int32_t, float, floorEven>(topPosReg, heightValues, maskInt32);
                    MicroAPI::Cast<int32_t, float, floorEven>(leftPosReg, widthValues, maskInt32);
                }
                MicroAPI::Truncate<T, RoundMode::CAST_FLOOR, MicroAPI::MaskMergeMode::ZEROING>(
                    floorHeight, heightValues, maskValues);
                MicroAPI::Truncate<T, RoundMode::CAST_FLOOR, MicroAPI::MaskMergeMode::ZEROING>(
                    floorWidth, widthValues, maskValues);
                MicroAPI::Sub(heightValues, heightValues, floorHeight, maskValues);
                MicroAPI::Sub(widthValues, widthValues, floorWidth, maskValues);
                MicroAPI::Scatter(fractionH + kernel, heightValues, fractionIndex, maskValues);
                MicroAPI::Scatter(fractionW + kernel, widthValues, fractionIndex, maskValues);
                DeformableConv2dDetail::PackedPointOffsetOutput offsetOutput{
                    addresses + kernel * HALF_ROWS, channels, 1, tasks};
                DeformableConv2dDetail::StoreOffsets<true>(
                    offsetOutput, topPosReg, leftPosReg, outHeight_, outWidth_, batchOffset, maskInt32);
            }
        }
    }

    __aicore__ inline void DecodeMetadata(int32_t global, int32_t count) {
        WaitFlag<HardEvent::MTE2_V>(2);
        for (int32_t row = 0; row < count;) {
            const int32_t globalRow = global + row;
            const int32_t tasks =
                min(64, min(count - row, outHeight_ * outWidth_ - globalRow % (outHeight_ * outWidth_)));
            DecodeRows(row, globalRow, static_cast<uint16_t>(tasks));
            row += tasks;
        }
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
    }

    __aicore__ inline void LoadFeatures(int32_t first, int32_t tasks, int32_t slot, int32_t kernel) {
        auto features = inputFeaturesLocal_[slot * 4 * BATCH * CHANNELS];
        WaitFlag<HardEvent::V_MTE2>(slot);
        for (int32_t row = 0; row < tasks; ++row) {
            const int32_t encoded = encodedOffsetsLocal_.GetValue(kernel * HALF_ROWS + first + row);
            auto top = features[4 * row * CHANNELS];
            CopyFeatureQuad<T, true, false>(top, top[2 * CHANNELS], inputFeaturesGm_, CHANNELS, CHANNELS, CHANNELS,
                outWidth_ * CHANNELS, (uint32_t)((outWidth_ - 2) * CHANNELS * sizeof(T)), encoded);
        }
        SetFlag<HardEvent::MTE2_V>(slot);
    }

    __aicore__ inline void ProcessVector(int32_t global, int32_t rows) {
        const int32_t halfRows = (rows + 1) / 2;
        const int32_t sub = GetSubBlockIdx() * halfRows;
        const int32_t count = min(halfRows, rows - sub);
        const int32_t paddedRows = (rows + 15) / 16 * 16;
        const int32_t metadataSlot = ((global - taskStartOffset_) / ROWS) & 1;
        maskLocal_ = maskBufferLocal_[metadataSlot * (HALF_ROWS * META_STRIDE + VECTOR_ELEMENTS)];
        if (count > 0) {
            if (global == taskStartOffset_) {
                StageMetadata(global + sub, count, metadataSlot);
            }
            DecodeMetadata(global + sub, count);
        }
        const int32_t nextRows = min(ROWS, taskStartOffset_ + coreTaskCount_ - global - ROWS);
        if (nextRows > 0) {
            const int32_t nextHalfRows = (nextRows + 1) / 2;
            const int32_t nextSub = GetSubBlockIdx() * nextHalfRows;
            const int32_t nextCount = min(nextHalfRows, nextRows - nextSub);
            if (nextCount > 0) {
                StageMetadata(global + ROWS + nextSub, nextCount, metadataSlot ^ 1);
            }
        }
        for (int32_t kernel = 0; kernel < KERNEL_POINTS; ++kernel) {
            const int32_t columnSlot = kernel % COLUMN_SLOTS;
            auto column = LocalTensor<T>(TPosition::TSCM, columnSlot * A_SLOT * sizeof(T), A_SLOT);
            if (count > 0) {
                LoadFeatures(0, min(BATCH, count), 0, kernel);
            }
            for (int32_t first = 0, batch = 0; first < count; first += BATCH, ++batch) {
                const int32_t tasks = min(BATCH, count - first);
                const int32_t slot = batch & 1;
                const int32_t slotOffset = slot * BATCH * CHANNELS;
                if (first + BATCH < count) {
                    LoadFeatures(first + BATCH, min(BATCH, count - first - BATCH), slot ^ 1, kernel);
                }
                WaitFlag<HardEvent::MTE2_V>(slot);
                WaitFlag<HardEvent::MTE3_V>(slot);
                const int32_t metadata = first * META_STRIDE + kernel;
                auto features = inputFeaturesLocal_[4 * slotOffset];
                interpolationVF<T, BATCH>(img2colNdLocal_[slotOffset], features, features[CHANNELS],
                    features[2 * CHANNELS], features[3 * CHANNELS], fracHeightLocal_[metadata],
                    fracWidthLocal_[metadata], maskLocal_[metadata], 1, 1, CHANNELS / VECTOR_ELEMENTS, VECTOR_ELEMENTS,
                    4, tasks, META_STRIDE, img2colNzLocal_[slotOffset],
                    encodedOffsetsLocal_[kernel * HALF_ROWS + first]);
                SetFlag<HardEvent::V_MTE2>(slot);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                if (first == 0 && (kernel >= COLUMN_SLOTS || global != taskStartOffset_ || outputChannelOffset_ != 0)) {
                    CrossCoreWaitFlag<0x2>(COL_FREE + columnSlot);
                }
                DataCopy(column[(sub + first) * C0], img2colNzLocal_[slotOffset],
                    {(uint16_t)(CHANNELS / C0), (uint16_t)tasks, (uint16_t)(BATCH - tasks), (uint16_t)(ROWS - tasks)});
                if (first + tasks == count && (GetSubBlockIdx() == 0 || rows == paddedRows)) {
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(COL_READY + columnSlot);
                }
                if (outputChannelOffset_ == 0) {
                    DataCopyPad(img2colMatGm_[(((int64_t)global + sub + first) * KERNEL_POINTS + kernel) * CHANNELS],
                        img2colNdLocal_[slotOffset],
                        {(uint16_t)tasks, (uint32_t)(CHANNELS * sizeof(T)), 0,
                            (uint32_t)((KERNEL_POINTS - 1) * CHANNELS * sizeof(T)), 0});
                }
                SetFlag<HardEvent::MTE3_V>(slot);
            }
            if (count == 0 && (kernel >= COLUMN_SLOTS || global != taskStartOffset_ || outputChannelOffset_ != 0)) {
                CrossCoreWaitFlag<0x2>(COL_FREE + columnSlot);
            }
            // Only AIV1 owns the padding after the complete tile's real rows.
            if (GetSubBlockIdx() == 1 && rows < paddedRows) {
                const int32_t padding = paddedRows - rows;
                WaitFlag<HardEvent::MTE3_V>(0);
                Duplicate(img2colNzLocal_, (T)0, BATCH * CHANNELS);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                for (int32_t first = 0; first < padding; first += BATCH) {
                    const int32_t tasks = min(BATCH, padding - first);
                    DataCopy(column[(rows + first) * C0], img2colNzLocal_,
                        {(uint16_t)(CHANNELS / C0), (uint16_t)tasks, (uint16_t)(BATCH - tasks),
                            (uint16_t)(ROWS - tasks)});
                }
                SetFlag<HardEvent::MTE3_V>(0);
            }
            if (count == 0 || (GetSubBlockIdx() == 1 && rows < paddedRows)) {
                CrossCoreSetFlag<0x2, PIPE_MTE3>(COL_READY + columnSlot);
            }
        }
    }

    __aicore__ inline int32_t GetWeightTileCount() const {
        if constexpr (MAX_OUTPUTS == WEIGHT_COLUMNS) {
            return 1;
        }
        return (outputTileChannels_ + WEIGHT_COLUMNS - 1) / WEIGHT_COLUMNS;
    }

    static constexpr int32_t WEIGHT_CHUNKS = CHANNELS / WEIGHT_CHANNELS;

    __aicore__ inline void LoadWeight(uint32_t tile) {
        const int32_t kernel = tile / static_cast<uint32_t>(GetWeightTileCount() * WEIGHT_CHUNKS) % KERNEL_POINTS;
        const int32_t channel = tile % WEIGHT_CHUNKS * WEIGHT_CHANNELS;
        const int32_t column = tile / WEIGHT_CHUNKS % static_cast<uint32_t>(GetWeightTileCount()) * WEIGHT_COLUMNS;
        const int32_t slot = tile % WEIGHT_BUFFERS;
        const int32_t columns = min(WEIGHT_COLUMNS, outputTileChannels_ - column);
        if constexpr (PREPACK_WEIGHTS) {
            DataCopy(l1Buf_.Get<T>()[WEIGHT_BASE + slot * WEIGHT_CHANNELS * WEIGHT_COLUMNS],
                packedWeightGm_[((int64_t)kernel * outChannels_ + outputChannelOffset_ + column) * CHANNELS +
                    channel * columns],
                columns * WEIGHT_CHANNELS);
        } else {
            Nd2NzParams params{};
            params.ndNum = 1;
            params.nValue = columns;
            params.dValue = WEIGHT_CHANNELS;
            params.srcDValue = KERNEL_POINTS * CHANNELS;
            params.dstNzC0Stride = columns;
            params.dstNzNStride = 1;
            DataCopy(l1Buf_.Get<T>()[WEIGHT_BASE + slot * WEIGHT_CHANNELS * WEIGHT_COLUMNS],
                weightGm_[((int64_t)(outputChannelOffset_ + column) * KERNEL_POINTS + kernel) * CHANNELS + channel],
                params);
        }
        SetFlag<HardEvent::MTE2_MTE1>(slot);
    }

    __aicore__ inline void LoadL0(
        int32_t kernel, int32_t k, int32_t column, int32_t pitch, int32_t slot, uint32_t weightTileBase) {
        const int32_t columns = min(WEIGHT_COLUMNS, outputTileChannels_ - column);
        auto a = l1Buf_.Get<T>()[(kernel % COLUMN_SLOTS) * A_SLOT + k * ROWS];
        const uint32_t weightTile = weightTileBase + k / WEIGHT_CHANNELS;
        const int32_t weightSlot = weightTile % WEIGHT_BUFFERS;
        if (k % WEIGHT_CHANNELS == 0) {
            WaitFlag<HardEvent::MTE2_MTE1>(weightSlot);
        }
        auto b = l1Buf_.Get<T>()[WEIGHT_BASE + weightSlot * WEIGHT_CHANNELS * WEIGHT_COLUMNS +
            (k % WEIGHT_CHANNELS) * columns];
        LoadData2DParamsV2 aLoad{};
        aLoad.mStep = pitch / 16;
        aLoad.kStep = K_STEP / C0;
        aLoad.srcStride = ROWS / 16;
        aLoad.dstStride = pitch / 16;
        aLoad.ifTranspose = false;
        LoadData(l0ABuf_.Get<T>()[slot * ROWS * K_STEP], a, aLoad);
        LoadData2DParamsV2 bLoad{};
        bLoad.mStep = columns / 16;
        bLoad.kStep = K_STEP / C0;
        bLoad.srcStride = columns / 16;
        bLoad.dstStride = columns / 16;
        bLoad.ifTranspose = false;
        LoadData(l0BBuf_.Get<T>()[slot * K_STEP * WEIGHT_COLUMNS], b, bLoad);
        SetFlag<HardEvent::MTE1_M>(slot);
        if ((k + K_STEP) % WEIGHT_CHANNELS == 0) {
            if (k + K_STEP == CHANNELS && column + columns == outputTileChannels_) {
                CrossCoreSetFlag<0x2, PIPE_MTE1>(COL_FREE + (kernel % COLUMN_SLOTS));
            }
            SetFlag<HardEvent::MTE1_MTE2>(weightSlot);
            WaitFlag<HardEvent::MTE1_MTE2>(weightSlot);
            if (weightTile + WEIGHT_BUFFERS < weightTileLimit_) {
                LoadWeight(weightTile + WEIGHT_BUFFERS);
            }
        }
    }

    __aicore__ inline void ProcessCube(int32_t global, int32_t rows) {
        const int32_t pitch = (rows + 15) / 16 * 16;
        for (int32_t kernel = 0; kernel < KERNEL_POINTS; ++kernel) {
            CrossCoreWaitFlag<0x2>(COL_READY + (kernel % COLUMN_SLOTS));
            for (int32_t column = 0; column < outputTileChannels_; column += WEIGHT_COLUMNS) {
                const int32_t columns = min(WEIGHT_COLUMNS, outputTileChannels_ - column);
                auto result = l0CBuf_.Get<float>()[column * pitch];
                const uint32_t weightTile =
                    weightTileBase_ + (kernel * GetWeightTileCount() + column / WEIGHT_COLUMNS) * WEIGHT_CHUNKS;
                WaitFlag<HardEvent::M_MTE1>(l0FreeEventIds_[0]);
                LoadL0(kernel, 0, column, pitch, 0, weightTile);
                for (int32_t step = 0; step < CHANNELS / K_STEP; ++step) {
                    const int32_t slot = step & 1;
                    if (step + 1 < CHANNELS / K_STEP) {
                        const int32_t next = (step + 1) & 1;
                        WaitFlag<HardEvent::M_MTE1>(l0FreeEventIds_[next]);
                        LoadL0(kernel, (step + 1) * K_STEP, column, pitch, next, weightTile);
                    }
                    WaitFlag<HardEvent::MTE1_M>(slot);
                    MmadParams params{};
                    params.m = pitch;
                    params.n = columns;
                    params.k = K_STEP;
                    params.cmatrixInitVal = kernel == 0 && step == 0;
                    params.cmatrixSource = false;
                    params.disableGemv = true;
                    params.unitFlag = 0;
                    Mmad(result, l0ABuf_.Get<T>()[slot * ROWS * K_STEP],
                        l0BBuf_.Get<T>()[slot * K_STEP * WEIGHT_COLUMNS], params);
                    SetFlag<HardEvent::M_MTE1>(l0FreeEventIds_[slot]);
                }
            }
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> store{};
        store.nSize = outputTileChannels_;
        store.mSize = rows;
        store.srcStride = pitch;
        store.dstStride = outChannels_;
        store.quantPre = sizeof(T) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
        store.params.ndNum = 1;
        Fixpipe<T, float, OUTPUT_CONFIG>(
            outputFeaturesGm_[(int64_t)global * outChannels_ + outputChannelOffset_], l0CBuf_.Get<float>(), store);
        SetFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        weightTileBase_ += weightTilesPerRowTile_;
    }

    TPipe *pipe_;
    int32_t taskStartOffset_;
    int32_t coreTaskCount_;
    int32_t outHeight_;
    int32_t outWidth_;
    int32_t outChannels_;
    int32_t outputChannelOffset_;
    int32_t outputTileChannels_;
    uint32_t weightTileBase_;
    uint32_t weightTilesPerRowTile_;
    uint32_t weightTileLimit_;
    float inverseOutWidth_;
    bool allowHf32_;
    event_t l0FreeEventIds_[2];

    GlobalTensor<T> inputFeaturesGm_;
    GlobalTensor<T> offsetGm_;
    GlobalTensor<T> maskGm_;
    GlobalTensor<T> weightGm_;
    GlobalTensor<T> packedWeightGm_;
    GlobalTensor<T> outputFeaturesGm_;
    GlobalTensor<T> img2colMatGm_;

    TBuf<TPosition::A1> l1Buf_;
    TBuf<TPosition::A2> l0ABuf_;
    TBuf<TPosition::B2> l0BBuf_;
    TBuf<TPosition::CO1> l0CBuf_;
    TBuf<TPosition::VECCALC> ubBuf_;

    LocalTensor<T> inputOffsetLocal_;
    LocalTensor<T> fracHeightLocal_;
    LocalTensor<T> fracWidthLocal_;
    LocalTensor<T> maskLocal_;
    LocalTensor<T> maskBufferLocal_;
    LocalTensor<T> inputFeaturesLocal_;
    LocalTensor<T> img2colNdLocal_;
    LocalTensor<T> img2colNzLocal_;
    LocalTensor<int32_t> encodedOffsetsLocal_;
};

template <typename KernelType>
__aicore__ inline void RunKernel(GM_ADDR inputFeatures, GM_ADDR offset, GM_ADDR mask, GM_ADDR weight,
    GM_ADDR outputFeatures, GM_ADDR offsetOutput, const DeformableConv2dV2TilingData &tiling, TPipe &pipe,
    GM_ADDR workspace = nullptr) {
    KernelType kernel;
    kernel.Init(inputFeatures, offset, mask, weight, outputFeatures, offsetOutput, tiling, pipe, workspace);
    kernel.Process();
}
} // namespace DeformableConv2dForwardCv

template <typename T>
__aicore__ inline void RunDeformableConv2d(GM_ADDR inputFeatures, GM_ADDR offset, GM_ADDR mask, GM_ADDR weight,
    GM_ADDR outputFeatures, GM_ADDR offsetOutput, const DeformableConv2dV2TilingData &tiling, TPipe &pipe,
    GM_ADDR workspace) {
    using namespace DeformableConv2dForwardCv;
    if constexpr (std::is_same<T, half>::value) {
        if (tiling.cOut <= 256) {
            if (tiling.cIn == 256) {
                RunKernel<DeformableConv2dV2Kernel<T, 256, 256, 256, 3, 16>>(
                    inputFeatures, offset, mask, weight, outputFeatures, offsetOutput, tiling, pipe, workspace);
            } else {
                RunKernel<DeformableConv2dV2Kernel<T, 128, 512, 128, 2, 16>>(
                    inputFeatures, offset, mask, weight, outputFeatures, offsetOutput, tiling, pipe, workspace);
            }
        } else if (tiling.cIn == 256) {
            RunKernel<DeformableConv2dV2Kernel<T, 128, 256, 128, 3, 16>>(
                inputFeatures, offset, mask, weight, outputFeatures, offsetOutput, tiling, pipe, workspace);
        } else {
            RunKernel<DeformableConv2dV2Kernel<T, 128, 512, 512, 2, 16>>(
                inputFeatures, offset, mask, weight, outputFeatures, offsetOutput, tiling, pipe, workspace);
        }
    } else if (tiling.cIn == 256) {
        RunKernel<DeformableConv2dV2Kernel<T, 128, 256, 128, 2, 16>>(
            inputFeatures, offset, mask, weight, outputFeatures, offsetOutput, tiling, pipe);
    } else {
        RunKernel<DeformableConv2dV2Kernel<T, 64, 512, 64, 2, 4>>(
            inputFeatures, offset, mask, weight, outputFeatures, offsetOutput, tiling, pipe);
    }
}

extern "C" __global__ __aicore__ void deformable_conv2d_v2(GM_ADDR inputFeatures, GM_ADDR offset, GM_ADDR mask,
    GM_ADDR weight, GM_ADDR bias, GM_ADDR outputFeatures, GM_ADDR offsetOutput, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    TPipe pipe;
    RunDeformableConv2d<DTYPE_INPUTFEATURES>(inputFeatures, offset, mask, weight, outputFeatures, offsetOutput,
        tilingData, pipe, GetUserWorkspace(workspace));
}
