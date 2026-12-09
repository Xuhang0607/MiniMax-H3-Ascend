#include "kernel_operator.h"
using namespace AscendC;

constexpr uint32_t HEADS = 56;
constexpr uint32_t HDIM = 128;
constexpr uint32_t QKV_STRIDE = 21504;
constexpr uint32_t S_TILE = 32;

class KernelQkvNormRopeBnsd {
public:
    __aicore__ inline KernelQkvNormRopeBnsd() {}

    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR qw, GM_ADDR kw, GM_ADDR cos, GM_ADDR sin,
                                GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, uint32_t S, float eps) {
        this->S = S;
        this->eps = eps;
        uint32_t numCores = GetBlockNum();
        uint32_t coreId = GetBlockIdx();
        uint32_t totalTiles = (S + S_TILE - 1) / S_TILE;
        uint32_t baseTiles = totalTiles / numCores;
        uint32_t extraTiles = totalTiles % numCores;
        this->tileStart = coreId * baseTiles + (coreId < extraTiles ? coreId : extraTiles);
        this->tileCnt = baseTiles + (coreId < extraTiles ? 1 : 0);
        if (this->tileCnt == 0) return;

        qkvGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkv, static_cast<uint64_t>(S) * QKV_STRIDE);
        qwGm.SetGlobalBuffer((__gm__ bfloat16_t*)qw, HDIM);
        kwGm.SetGlobalBuffer((__gm__ bfloat16_t*)kw, HDIM);
        cosGm.SetGlobalBuffer((__gm__ bfloat16_t*)cos, static_cast<uint64_t>(S) * HDIM);
        sinGm.SetGlobalBuffer((__gm__ bfloat16_t*)sin, static_cast<uint64_t>(S) * HDIM);
        qOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_out, static_cast<uint64_t>(HEADS) * S * HDIM);
        kOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_out, static_cast<uint64_t>(HEADS) * S * HDIM);
        vOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_out, static_cast<uint64_t>(HEADS) * S * HDIM);

        pipe.InitBuffer(inQueueX, 2, S_TILE * HDIM * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueY, 2, S_TILE * HDIM * sizeof(bfloat16_t));
        pipe.InitBuffer(bufCosF, S_TILE * HDIM * sizeof(float));
        pipe.InitBuffer(bufSinF, S_TILE * HDIM * sizeof(float));
        pipe.InitBuffer(bufWorkF, S_TILE * HDIM * sizeof(float));
        pipe.InitBuffer(bufTmpF, S_TILE * HDIM * sizeof(float));
        pipe.InitBuffer(bufQwF, HDIM * sizeof(float));
        pipe.InitBuffer(bufKwF, HDIM * sizeof(float));
        pipe.InitBuffer(bufSum, S_TILE * 8 * sizeof(float));
        pipe.InitBuffer(bufBrc, S_TILE * 8 * sizeof(float));
    }

    __aicore__ inline void ProcessHeadQK(GlobalTensor<bfloat16_t>& dstGm, uint32_t s0, uint32_t curS,
                                         uint64_t srcColOff, LocalTensor<float>& wF,
                                         LocalTensor<float>& cosF, LocalTensor<float>& sinF,
                                         LocalTensor<float>& workF, LocalTensor<float>& tmpF,
                                         LocalTensor<float>& sumBuf, LocalTensor<float>& brcBuf) {
        uint32_t elems = curS * HDIM;
        LocalTensor<bfloat16_t> xLocal = inQueueX.AllocTensor<bfloat16_t>();
        DataCopyParams dcParams(static_cast<uint16_t>(curS), 8, static_cast<uint16_t>((QKV_STRIDE - HDIM) * 2 / 32), 0);
        DataCopy(xLocal, qkvGm[static_cast<uint64_t>(s0) * QKV_STRIDE + srcColOff], dcParams);
        inQueueX.EnQue(xLocal);
        LocalTensor<bfloat16_t> xIn = inQueueX.DeQue<bfloat16_t>();
        Cast(workF, xIn, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        inQueueX.FreeTensor(xIn);

        uint8_t repS = static_cast<uint8_t>(curS);
        BinaryRepeatParams p16(1, 1, 1, 16, 16, 16);
        Mul(tmpF, workF, workF, elems);
        PipeBarrier<PIPE_V>();
        Add(tmpF[0], tmpF[0], tmpF[64], 64, repS, p16);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sumBuf, tmpF, 64, repS, 1, 1, 16);
        PipeBarrier<PIPE_V>();
        Muls(sumBuf, sumBuf, 1.0f / 128.0f, curS);
        PipeBarrier<PIPE_V>();
        Adds(sumBuf, sumBuf, eps, curS);
        PipeBarrier<PIPE_V>();
        Sqrt(sumBuf, sumBuf, curS);
        PipeBarrier<PIPE_V>();
        Duplicate(brcBuf, 1.0f, curS);
        PipeBarrier<PIPE_V>();
        Div(sumBuf, brcBuf, sumBuf, curS);
        PipeBarrier<PIPE_V>();
        Brcb(brcBuf, sumBuf, static_cast<uint8_t>((curS + 7) / 8), BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();

        BinaryRepeatParams pBrc(1, 1, 0, 16, 16, 1);
        Mul(workF[0],  workF[0],  brcBuf, 64, repS, pBrc);
        Mul(workF[64], workF[64], brcBuf, 64, repS, pBrc);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams pW(1, 1, 1, 16, 16, 0);
        Mul(workF[0],  workF[0],  wF[0],  64, repS, pW);
        Mul(workF[64], workF[64], wF[64], 64, repS, pW);
        PipeBarrier<PIPE_V>();
        LocalTensor<bfloat16_t> yMid = outQueueY.AllocTensor<bfloat16_t>();
        Cast(yMid, workF, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        Cast(workF, yMid, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        outQueueY.FreeTensor(yMid);

        Mul(tmpF[0],  workF[0],  cosF[0],  64, repS, p16);
        Mul(tmpF[64], workF[64], cosF[64], 64, repS, p16);
        PipeBarrier<PIPE_V>();
        Mul(workF[0],  workF[0],  sinF[64], 64, repS, p16);
        Mul(workF[64], workF[64], sinF[0],  64, repS, p16);
        PipeBarrier<PIPE_V>();
        Sub(tmpF[0],  tmpF[0],  workF[64], 64, repS, p16);
        Add(tmpF[64], tmpF[64], workF[0],  64, repS, p16);
        PipeBarrier<PIPE_V>();

        LocalTensor<bfloat16_t> yLocal = outQueueY.AllocTensor<bfloat16_t>();
        Cast(yLocal, tmpF, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        outQueueY.EnQue(yLocal);
        LocalTensor<bfloat16_t> yOut = outQueueY.DeQue<bfloat16_t>();
        DataCopy(dstGm, yOut, elems);
        outQueueY.FreeTensor(yOut);
    }

    __aicore__ inline void Process() {
        if (this->tileCnt == 0) return;
        LocalTensor<float> cosF = bufCosF.Get<float>();
        LocalTensor<float> sinF = bufSinF.Get<float>();
        LocalTensor<float> workF = bufWorkF.Get<float>();
        LocalTensor<float> tmpF = bufTmpF.Get<float>();
        LocalTensor<float> qwF = bufQwF.Get<float>();
        LocalTensor<float> kwF = bufKwF.Get<float>();
        LocalTensor<float> sumBuf = bufSum.Get<float>();
        LocalTensor<float> brcBuf = bufBrc.Get<float>();

        // Load qw, kw once
        LocalTensor<bfloat16_t> wLocal = inQueueX.AllocTensor<bfloat16_t>();
        DataCopy(wLocal[0], qwGm, HDIM);
        DataCopy(wLocal[HDIM], kwGm, HDIM);
        inQueueX.EnQue(wLocal);
        LocalTensor<bfloat16_t> wIn = inQueueX.DeQue<bfloat16_t>();
        Cast(qwF, wIn[0], RoundMode::CAST_NONE, HDIM);
        Cast(kwF, wIn[HDIM], RoundMode::CAST_NONE, HDIM);
        PipeBarrier<PIPE_V>();
        inQueueX.FreeTensor(wIn);

        for (uint32_t t = 0; t < tileCnt; t++) {
            uint32_t s0 = (tileStart + t) * S_TILE;
            uint32_t curS = (S - s0 >= S_TILE) ? S_TILE : (S - s0);
            uint32_t elems = curS * HDIM;

            // Load cos, sin for this S_tile
            LocalTensor<bfloat16_t> cLocal = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(cLocal, cosGm[static_cast<uint64_t>(s0) * HDIM], elems);
            inQueueX.EnQue(cLocal);
            LocalTensor<bfloat16_t> cIn = inQueueX.DeQue<bfloat16_t>();
            Cast(cosF, cIn, RoundMode::CAST_NONE, elems);
            PipeBarrier<PIPE_V>();
            inQueueX.FreeTensor(cIn);

            LocalTensor<bfloat16_t> sLocal = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(sLocal, sinGm[static_cast<uint64_t>(s0) * HDIM], elems);
            inQueueX.EnQue(sLocal);
            LocalTensor<bfloat16_t> sIn = inQueueX.DeQue<bfloat16_t>();
            Cast(sinF, sIn, RoundMode::CAST_NONE, elems);
            PipeBarrier<PIPE_V>();
            inQueueX.FreeTensor(sIn);

            for (uint32_t h = 0; h < HEADS; h++) {
                uint64_t dstOff = (static_cast<uint64_t>(h) * S + s0) * HDIM;
                GlobalTensor<bfloat16_t> qDst = qOutGm[dstOff];
                ProcessHeadQK(qDst, s0, curS, h * HDIM, qwF, cosF, sinF, workF, tmpF, sumBuf, brcBuf);
                GlobalTensor<bfloat16_t> kDst = kOutGm[dstOff];
                ProcessHeadQK(kDst, s0, curS, 7168 + h * HDIM, kwF, cosF, sinF, workF, tmpF, sumBuf, brcBuf);
            }

            // V: zero-compute MTE2 -> MTE3
            for (uint32_t h = 0; h < HEADS; h++) {
                uint64_t dstOff = (static_cast<uint64_t>(h) * S + s0) * HDIM;
                LocalTensor<bfloat16_t> vLocal = inQueueX.AllocTensor<bfloat16_t>();
                DataCopyParams dcParams(static_cast<uint16_t>(curS), 8, static_cast<uint16_t>((QKV_STRIDE - HDIM) * 2 / 32), 0);
                DataCopy(vLocal, qkvGm[static_cast<uint64_t>(s0) * QKV_STRIDE + 14336 + h * HDIM], dcParams);
                inQueueX.EnQue(vLocal);
                LocalTensor<bfloat16_t> vIn = inQueueX.DeQue<bfloat16_t>();
                LocalTensor<bfloat16_t> vOutLocal = outQueueY.AllocTensor<bfloat16_t>();
                DataCopy(vOutLocal, vIn, elems);
                inQueueX.FreeTensor(vIn);
                outQueueY.EnQue(vOutLocal);
                LocalTensor<bfloat16_t> vOut = outQueueY.DeQue<bfloat16_t>();
                DataCopy(vOutGm[dstOff], vOut, elems);
                outQueueY.FreeTensor(vOut);
            }
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;
    TQue<QuePosition::VECOUT, 2> outQueueY;
    TBuf<QuePosition::VECCALC> bufCosF, bufSinF, bufWorkF, bufTmpF, bufQwF, bufKwF, bufSum, bufBrc;
    GlobalTensor<bfloat16_t> qkvGm, qwGm, kwGm, cosGm, sinGm, qOutGm, kOutGm, vOutGm;
    uint32_t S, tileStart, tileCnt;
    float eps;
};

extern "C" __global__ __aicore__ void h3_qkv_norm_rope(GM_ADDR qkv, GM_ADDR qw, GM_ADDR kw, GM_ADDR cos, GM_ADDR sin,
                                                       GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, uint32_t S, float eps) {
    KernelQkvNormRopeBnsd op;
    op.Init(qkv, qw, kw, cos, sin, q_out, k_out, v_out, S, eps);
    op.Process();
}
