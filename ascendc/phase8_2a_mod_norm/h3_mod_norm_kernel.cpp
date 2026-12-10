#include "kernel_operator.h"
using namespace AscendC;

constexpr uint32_t HIDDEN_D = 5376;
constexpr uint32_t MAX_SEGS = 12;

class KernelFusedGateAddRmsNormMod {
public:
    __aicore__ inline KernelFusedGateAddRmsNormMod() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR norm_w,
        GM_ADDR gate, GM_ADDR scale, GM_ADDR shift,
        GM_ADDR x_out, GM_ADDR h_out,
        uint32_t S, float eps, uint32_t mod_is_fp32, uint32_t num_segs,
        uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
        uint64_t s4, uint64_t s5, uint64_t s6, uint64_t s7,
        uint64_t s8, uint64_t s9, uint64_t s10, uint64_t s11) {

        this->S = S;
        this->eps = eps;
        this->modIsFp32 = mod_is_fp32;
        this->numSegs = num_segs > MAX_SEGS ? MAX_SEGS : num_segs;
        segs[0] = s0; segs[1] = s1; segs[2] = s2; segs[3] = s3;
        segs[4] = s4; segs[5] = s5; segs[6] = s6; segs[7] = s7;
        segs[8] = s8; segs[9] = s9; segs[10] = s10; segs[11] = s11;

        uint32_t numCores = GetBlockNum();
        uint32_t coreId = GetBlockIdx();
        uint32_t baseRows = S / numCores;
        uint32_t extraRows = S % numCores;
        this->coreStart = coreId * baseRows + (coreId < extraRows ? coreId : extraRows);
        this->coreRows = baseRows + (coreId < extraRows ? 1 : 0);
        this->coreEnd = this->coreStart + this->coreRows;
        if (this->coreRows == 0) return;

        uint64_t totalElems = static_cast<uint64_t>(S) * HIDDEN_D;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, totalElems);
        yGm.SetGlobalBuffer((__gm__ bfloat16_t*)y, totalElems);
        normWGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_w, HIDDEN_D);
        xOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_out, totalElems);
        hOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)h_out, totalElems);

        if (modIsFp32) {
            gateGmF.SetGlobalBuffer((__gm__ float*)gate);
            scaleGmF.SetGlobalBuffer((__gm__ float*)scale);
            shiftGmF.SetGlobalBuffer((__gm__ float*)shift);
        } else {
            gateGmB.SetGlobalBuffer((__gm__ bfloat16_t*)gate);
            scaleGmB.SetGlobalBuffer((__gm__ bfloat16_t*)scale);
            shiftGmB.SetGlobalBuffer((__gm__ bfloat16_t*)shift);
        }

        pipe.InitBuffer(inQueueX, 2, HIDDEN_D * sizeof(bfloat16_t));
        pipe.InitBuffer(inQueueY, 2, HIDDEN_D * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueue, 2, HIDDEN_D * sizeof(bfloat16_t));

        pipe.InitBuffer(bufNormWF, HIDDEN_D * sizeof(float));
        pipe.InitBuffer(bufGateF, HIDDEN_D * sizeof(float));
        pipe.InitBuffer(bufScaleP1B, HIDDEN_D * sizeof(bfloat16_t));
        pipe.InitBuffer(bufShiftB, HIDDEN_D * sizeof(bfloat16_t));

        pipe.InitBuffer(bufXF, HIDDEN_D * sizeof(float));
        pipe.InitBuffer(bufTmpF, HIDDEN_D * sizeof(float));
        pipe.InitBuffer(bufSum, 128 * sizeof(float));
        pipe.InitBuffer(bufBrc, 16 * sizeof(float));
    }

    __aicore__ inline void LoadF32ToBf16(GlobalTensor<float>& gm, uint64_t off, LocalTensor<bfloat16_t>& dstB) {
        for (uint32_t half = 0; half < 2; ++half) {
            uint32_t halfOff = half * (HIDDEN_D / 2);
            LocalTensor<float> inF = inQueueX.AllocTensor<float>();
            DataCopy(inF, gm[off + halfOff], HIDDEN_D / 2);
            inQueueX.EnQue(inF);
            LocalTensor<float> deqF = inQueueX.DeQue<float>();
            Cast(dstB[halfOff], deqF, RoundMode::CAST_RINT, HIDDEN_D / 2);
            PipeBarrier<PIPE_V>();
            inQueueX.FreeTensor(deqF);
        }
    }

    __aicore__ inline void LoadSegmentParams(uint32_t row,
                                             LocalTensor<float>& gateF,
                                             LocalTensor<bfloat16_t>& scaleP1B,
                                             LocalTensor<bfloat16_t>& shiftB,
                                             LocalTensor<float>& tmpF) {
        uint64_t off = static_cast<uint64_t>(row) * HIDDEN_D;
        if (modIsFp32) {
            LocalTensor<bfloat16_t> tmpB = outQueue.AllocTensor<bfloat16_t>();
            LoadF32ToBf16(gateGmF, off, tmpB);
            Cast(gateF, tmpB, RoundMode::CAST_NONE, HIDDEN_D);
            PipeBarrier<PIPE_V>();

            LoadF32ToBf16(scaleGmF, off, tmpB);
            Cast(tmpF, tmpB, RoundMode::CAST_NONE, HIDDEN_D);
            PipeBarrier<PIPE_V>();
            Adds(tmpF, tmpF, 1.0f, HIDDEN_D);
            PipeBarrier<PIPE_V>();
            Cast(scaleP1B, tmpF, RoundMode::CAST_RINT, HIDDEN_D);
            PipeBarrier<PIPE_V>();
            outQueue.FreeTensor(tmpB);

            LoadF32ToBf16(shiftGmF, off, shiftB);
        } else {
            LocalTensor<bfloat16_t> gIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(gIn, gateGmB[off], HIDDEN_D);
            inQueueX.EnQue(gIn);
            LocalTensor<bfloat16_t> gDeq = inQueueX.DeQue<bfloat16_t>();
            Cast(gateF, gDeq, RoundMode::CAST_NONE, HIDDEN_D);
            PipeBarrier<PIPE_V>();
            inQueueX.FreeTensor(gDeq);

            LocalTensor<bfloat16_t> sIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(sIn, scaleGmB[off], HIDDEN_D);
            inQueueX.EnQue(sIn);
            LocalTensor<bfloat16_t> sDeq = inQueueX.DeQue<bfloat16_t>();
            Cast(tmpF, sDeq, RoundMode::CAST_NONE, HIDDEN_D);
            PipeBarrier<PIPE_V>();
            inQueueX.FreeTensor(sDeq);
            Adds(tmpF, tmpF, 1.0f, HIDDEN_D);
            PipeBarrier<PIPE_V>();
            Cast(scaleP1B, tmpF, RoundMode::CAST_RINT, HIDDEN_D);
            PipeBarrier<PIPE_V>();

            LocalTensor<bfloat16_t> shIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(shIn, shiftGmB[off], HIDDEN_D);
            inQueueX.EnQue(shIn);
            LocalTensor<bfloat16_t> shDeq = inQueueX.DeQue<bfloat16_t>();
            DataCopy(shiftB, shDeq, HIDDEN_D);
            PipeBarrier<PIPE_V>();
            inQueueX.FreeTensor(shDeq);
        }
    }

    __aicore__ inline void Process() {
        if (this->coreRows == 0) return;

        LocalTensor<float> normWF = bufNormWF.Get<float>();
        LocalTensor<float> gateF = bufGateF.Get<float>();
        LocalTensor<bfloat16_t> scaleP1B = bufScaleP1B.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> shiftB = bufShiftB.Get<bfloat16_t>();
        LocalTensor<float> xF = bufXF.Get<float>();
        LocalTensor<float> tmpF = bufTmpF.Get<float>();
        LocalTensor<float> sumBuf = bufSum.Get<float>();
        LocalTensor<float> brcBuf = bufBrc.Get<float>();

        LocalTensor<bfloat16_t> nwIn = inQueueX.AllocTensor<bfloat16_t>();
        DataCopy(nwIn, normWGm, HIDDEN_D);
        inQueueX.EnQue(nwIn);
        LocalTensor<bfloat16_t> nwDeq = inQueueX.DeQue<bfloat16_t>();
        Cast(normWF, nwDeq, RoundMode::CAST_NONE, HIDDEN_D);
        PipeBarrier<PIPE_V>();
        inQueueX.FreeTensor(nwDeq);

        BinaryRepeatParams pSum(1, 1, 1, 8, 8, 8);

        for (uint32_t idx = 0; idx < numSegs; ++idx) {
            uint64_t packed = segs[idx];
            uint32_t a = static_cast<uint32_t>(packed & 0xFFFFFULL);
            uint32_t b = static_cast<uint32_t>((packed >> 20) & 0xFFFFFULL);
            uint32_t modRow = static_cast<uint32_t>((packed >> 40) & 0xFFFFULL);
            uint32_t s0 = a > coreStart ? a : coreStart;
            uint32_t s1 = b < coreEnd ? b : coreEnd;
            if (s0 >= s1) continue;

            LoadSegmentParams(modRow, gateF, scaleP1B, shiftB, tmpF);

            for (uint32_t r = s0; r < s1; ++r) {
                uint64_t rowOff = static_cast<uint64_t>(r) * HIDDEN_D;
                LocalTensor<bfloat16_t> xIn = inQueueX.AllocTensor<bfloat16_t>();
                LocalTensor<bfloat16_t> yIn = inQueueY.AllocTensor<bfloat16_t>();
                DataCopy(xIn, xGm[rowOff], HIDDEN_D);
                DataCopy(yIn, yGm[rowOff], HIDDEN_D);
                inQueueX.EnQue(xIn);
                inQueueY.EnQue(yIn);

                LocalTensor<bfloat16_t> xDeq = inQueueX.DeQue<bfloat16_t>();
                LocalTensor<bfloat16_t> yDeq = inQueueY.DeQue<bfloat16_t>();
                Cast(xF, xDeq, RoundMode::CAST_NONE, HIDDEN_D);
                Cast(tmpF, yDeq, RoundMode::CAST_NONE, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                inQueueX.FreeTensor(xDeq);
                inQueueY.FreeTensor(yDeq);

                Mul(tmpF, tmpF, gateF, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                Add(xF, xF, tmpF, HIDDEN_D);
                PipeBarrier<PIPE_V>();

                LocalTensor<bfloat16_t> xOutLocal = outQueue.AllocTensor<bfloat16_t>();
                Cast(xOutLocal, xF, RoundMode::CAST_RINT, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                Cast(xF, xOutLocal, RoundMode::CAST_NONE, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                outQueue.EnQue(xOutLocal);
                LocalTensor<bfloat16_t> xOutDeq = outQueue.DeQue<bfloat16_t>();
                DataCopy(xOutGm[rowOff], xOutDeq, HIDDEN_D);
                outQueue.FreeTensor(xOutDeq);

                Mul(tmpF, xF, xF, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                Add(tmpF, tmpF, tmpF[4096], 1280);
                PipeBarrier<PIPE_V>();
                Add(tmpF, tmpF, tmpF[2048], 2048);
                PipeBarrier<PIPE_V>();
                Add(tmpF, tmpF, tmpF[1024], 1024);
                PipeBarrier<PIPE_V>();
                Add(tmpF, tmpF, tmpF[512], 512);
                PipeBarrier<PIPE_V>();
                Add(tmpF, tmpF, tmpF[256], 256);
                PipeBarrier<PIPE_V>();
                Add(tmpF, tmpF, tmpF[128], 128);
                PipeBarrier<PIPE_V>();
                Add(tmpF, tmpF, tmpF[64], 64);
                PipeBarrier<PIPE_V>();
                AscendCUtils::SetMask<float>(64);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
                if (g_coreType == AIV) { vcadd((__ubuf__ float*)tmpF.GetPhyAddr(), (__ubuf__ float*)tmpF.GetPhyAddr(), 1, 0, 1, 0, false); }
#else
                vcadd((__ubuf__ float*)tmpF.GetPhyAddr(), (__ubuf__ float*)tmpF.GetPhyAddr(), 1, 1, 1, DEFAULT_REPEAT_STRIDE);
#endif
                event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
                event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
                set_flag(PIPE_V, PIPE_S, eventVS);
                wait_flag(PIPE_V, PIPE_S, eventVS);
                float reduceOut = tmpF.GetValue(0);
                float avgFactor = (float)1.0 / HIDDEN_D;
                float invRms = 1 / sqrt(reduceOut * avgFactor + eps);
                set_flag(PIPE_S, PIPE_V, eventSV);
                wait_flag(PIPE_S, PIPE_V, eventSV);
                GetTPipePtr()->ReleaseEventID<HardEvent::V_S>(eventVS);
                GetTPipePtr()->ReleaseEventID<HardEvent::S_V>(eventSV);
                Muls(xF, xF, invRms, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                Mul(xF, xF, normWF, HIDDEN_D);
                PipeBarrier<PIPE_V>();

                LocalTensor<bfloat16_t> hOutLocal = outQueue.AllocTensor<bfloat16_t>();
                Cast(hOutLocal, xF, RoundMode::CAST_RINT, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                Cast(xF, hOutLocal, RoundMode::CAST_NONE, HIDDEN_D);
                Cast(tmpF, scaleP1B, RoundMode::CAST_NONE, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                Mul(xF, xF, tmpF, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                Cast(hOutLocal, xF, RoundMode::CAST_RINT, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                Cast(xF, hOutLocal, RoundMode::CAST_NONE, HIDDEN_D);
                Cast(tmpF, shiftB, RoundMode::CAST_NONE, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                Add(xF, xF, tmpF, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                Cast(hOutLocal, xF, RoundMode::CAST_RINT, HIDDEN_D);
                PipeBarrier<PIPE_V>();
                outQueue.EnQue(hOutLocal);
                LocalTensor<bfloat16_t> hOutDeq = outQueue.DeQue<bfloat16_t>();
                DataCopy(hOutGm[rowOff], hOutDeq, HIDDEN_D);
                outQueue.FreeTensor(hOutDeq);
            }
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, 2> outQueue;
    TBuf<QuePosition::VECCALC> bufNormWF, bufGateF, bufScaleP1B, bufShiftB, bufXF, bufTmpF, bufSum, bufBrc;
    GlobalTensor<bfloat16_t> xGm, yGm, normWGm, xOutGm, hOutGm;
    GlobalTensor<float> gateGmF, scaleGmF, shiftGmF;
    GlobalTensor<bfloat16_t> gateGmB, scaleGmB, shiftGmB;
    uint32_t S, coreStart, coreRows, coreEnd, modIsFp32, numSegs;
    float eps;
    uint64_t segs[MAX_SEGS];
};

extern "C" __global__ __aicore__ void h3_mod_norm(
    GM_ADDR x, GM_ADDR y, GM_ADDR norm_w,
    GM_ADDR gate, GM_ADDR scale, GM_ADDR shift,
    GM_ADDR x_out, GM_ADDR h_out,
    uint32_t S, float eps, uint32_t mod_is_fp32, uint32_t num_segs,
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
    uint64_t s4, uint64_t s5, uint64_t s6, uint64_t s7,
    uint64_t s8, uint64_t s9, uint64_t s10, uint64_t s11) {
    KernelFusedGateAddRmsNormMod op;
    op.Init(x, y, norm_w, gate, scale, shift, x_out, h_out, S, eps, mod_is_fp32, num_segs,
            s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11);
    op.Process();
}
