// Modified from the original Bathysphere (2026-12), see CHANGES.md.
// Bathysphere – C interface of the GPU simulator.
// Two kernel layouts, both bit-identical:
//   mono  : one thread per sim runs all tick_skip ticks (faster for many sims)
//   graph : per tick one thread per car (car pre-tick) + one thread per sim (rest), captured as a CUDA graph
//           (faster for few sims). Default: graph up to 3072 sims, mono above. Override: BSIM_KERNEL=mono|graph.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cstddef>
#include <cuda_runtime.h>
#include "../core/sim.cuh"
#include "../host/arena_host.h"
#include "bathysphere_sim.h"

using namespace bsim;

static thread_local std::string g_err;
#define CKR(x, ret) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { g_err = std::string(#x) + ": " + cudaGetErrorString(e_); return ret; } } while (0)

BSIM_API const char* bsim_last_error() { return g_err.c_str(); }
BSIM_API int bsim_version() { return 1; }

__constant__ CarConst cK;

// ---------------------------------------------------------------- state layout in VRAM
// Word w of sim i lives at g[w * nSims + i] (coalesced). Only occupied car slots are touched.
constexpr int SW = (int)(sizeof(SimState1) / 4);
static_assert(sizeof(SimState1) % 4 == 0, "SimState1 not word-sized");
constexpr int CAR_W0 = (int)(offsetof(SimState1, cars) / 4), CAR_WN = (int)(sizeof(CarState) / 4);
constexpr int PAD_W0 = (int)(offsetof(SimState1, pads) / 4);
constexpr int TICK_W = (int)(offsetof(SimState1, tick) / 4);
static_assert(PAD_W0 == CAR_W0 + MAX_CARS_SIM * CAR_WN, "layout: pads directly after cars");

__device__ __forceinline__ void ldState(SimState1& st, const uint32_t* g, int i, int n, int nCars)
{
    uint32_t* d = reinterpret_cast<uint32_t*>(&st);
    const int e = CAR_W0 + nCars * CAR_WN;
#pragma unroll 8
    for (int w = 0; w < e; w++) d[w] = g[(size_t)w * n + i];
#pragma unroll 8
    for (int w = PAD_W0; w < SW; w++) d[w] = g[(size_t)w * n + i];
}
__device__ __forceinline__ void stState(const SimState1& st, uint32_t* g, int i, int n, int nCars)
{
    const uint32_t* d = reinterpret_cast<const uint32_t*>(&st);
    const int e = CAR_W0 + nCars * CAR_WN;
#pragma unroll 8
    for (int w = 0; w < e; w++) g[(size_t)w * n + i] = d[w];
#pragma unroll 8
    for (int w = PAD_W0; w < SW; w++) g[(size_t)w * n + i] = d[w];
}
__device__ __forceinline__ void ldWords(void* dst, int w0, int nw, const uint32_t* g, int i, int n)
{
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
#pragma unroll 8
    for (int w = 0; w < nw; w++) d[w] = g[(size_t)(w0 + w) * n + i];
}
__device__ __forceinline__ void stWords(const void* src, int w0, int nw, uint32_t* g, int i, int n)
{
    const uint32_t* d = reinterpret_cast<const uint32_t*>(src);
#pragma unroll 8
    for (int w = 0; w < nw; w++) g[(size_t)(w0 + w) * n + i] = d[w];
}

__device__ __forceinline__ Controls loadCtl(const float* ctl, int i, int c, int nCars)
{
    const float* p = ctl + ((size_t)i * nCars + c) * BSIM_CTL_W;
    Controls k;
    k.throttle = fminf(fmaxf(p[0], -1.f), 1.f);
    k.steer = fminf(fmaxf(p[1], -1.f), 1.f);
    k.pitch = fminf(fmaxf(p[2], -1.f), 1.f);
    k.yaw = fminf(fmaxf(p[3], -1.f), 1.f);
    k.roll = fminf(fmaxf(p[4], -1.f), 1.f);
    k.jump = p[5] > 0.5f;
    k.boost = p[6] > 0.5f;
    k.handbrake = p[7] > 0.5f;
    return k;
}


// Dodge landings (wavedashes) of the last step, seen at 120 Hz: how many, on which tick, and what the last one was worth: its speed
// gain over the best energy of the second before the dodge (0 to 1 at 500 uu/s), up to 1.4 times that when moving at the ball.
struct WdProbe {
    int init, ground, flipping, armed;
    float prevEnergy, reference, preSpeed, pvx, pvy;
    int ticks, head, count;
    int landings, landTick;
    float value, aim;
    int ringTick[128];
    float ringEnergy[128];
};
__device__ __forceinline__ float wdEnergy(V3 vel, float z) { return dot(vel, vel) + 2.f * 650.f * z; }
__device__ void wdBegin(WdProbe& p, const CarState& k)
{
    if (!p.init) {
        p.init = 1; p.armed = 0; p.reference = 0.f; p.ticks = 0; p.head = 0; p.count = 0;
        const V3 pos = k.pos * BT_TO_UU, vel = k.vel * BT_TO_UU;
        p.ground = k.onGround != 0; p.flipping = k.isFlipping != 0;
        p.pvx = vel.x; p.pvy = vel.y; p.prevEnergy = wdEnergy(vel, pos.z);
        p.preSpeed = sqrtf(vel.x * vel.x + vel.y * vel.y);
    }
    p.landings = 0; p.landTick = -1; p.value = 0.f; p.aim = 0.f;
}
__device__ void wdTick(WdProbe& p, const CarState& k, V3 ballBT, int tickInStep)
{
    if (k.isDemoed) {
        const int keep = p.ticks;
        p.init = 1; p.ground = 1; p.flipping = 0; p.armed = 0; p.prevEnergy = 0.f; p.reference = 0.f; p.preSpeed = 0.f;
        p.pvx = 0.f; p.pvy = 0.f; p.head = 0; p.count = 0; p.landings = 0; p.landTick = -1; p.value = 0.f; p.aim = 0.f;
        p.ticks = keep;
        return;
    }
    const V3 pos = k.pos * BT_TO_UU, vel = k.vel * BT_TO_UU;
    const bool wasDodging = p.flipping && !p.ground;
    if (!wasDodging) {
        p.ringTick[p.head] = p.ticks; p.ringEnergy[p.head] = p.prevEnergy; p.head = (p.head + 1) & 127; if (p.count < 128) p.count++;
        if (k.isFlipping) {
            float ref = 0.f;
            for (int i = 0; i < p.count; i++)
                if (p.ticks - p.ringTick[i] <= 120) ref = fmaxf(ref, p.ringEnergy[i]);
            p.reference = ref; p.armed = 1;
            p.preSpeed = sqrtf(p.pvx * p.pvx + p.pvy * p.pvy);
        }
    }
    const bool landed = k.onGround && wasDodging && p.armed;
    if (landed) p.armed = 0;
    p.ground = k.onGround != 0; p.flipping = k.isFlipping != 0; p.pvx = vel.x; p.pvy = vel.y; p.prevEnergy = wdEnergy(vel, pos.z);
    p.ticks++;
    if (landed) {
        p.landings++; p.landTick = tickInStep;
        const V3 toBall = ballBT * BT_TO_UU - pos;
        const float d = sqrtf(dot(toBall, toBall)), speed = sqrtf(dot(vel, vel));
        const float cosb = (d > 1e-3f && speed > 1e-3f) ? fmaxf(0.f, dot(vel, toBall) / (d * speed)) : 0.f;
        p.aim = cosb;
        const float expected = sqrtf(fmaxf(0.f, p.reference - 2.f * 650.f * pos.z));
        const float gain = fminf(fmaxf((speed - expected) / 500.f, 0.f), 1.f);
        p.value = gain <= 0.f ? 0.f : gain * (1.f + 0.40f * cosb);
    }
}

// Per-sim bookkeeping next to the physics state: touch bits of this step, goal of this step.
struct Aux {
    int32_t* touched;   // [nSims] bit c = car c touched the ball during the current step
    unsigned* counter;  // [1] step counter (kickoff seeds)
    uint32_t seed;
    WdProbe* probe;     // [nSims * MAX_CARS_SIM]
    void* work;         // [nSims] PhysScratch<2> with two cars, else PhysScratch<6>
    int nBlue;          // cars [0, nBlue) are blue, the rest orange
};

__device__ __forceinline__ void noteTouches(const SimState1& st, int& bits)
{
    for (int c = 0; c < st.nCars; c++)
        if (st.cars[c].ballTouchTick == st.tick - 1) bits |= 1 << c;
}

// ---------------------------------------------------------------- kernels
__global__ void kReset(uint32_t* g, int nSims, int nCars, const uint8_t* mask, Aux aux, int fresh)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (mask && !mask[i]) return;
    const unsigned key = hmix(aux.seed, (unsigned)i, 0xA5A5u + *aux.counter);
    SimState1 st;
    if (fresh) {
        kickoff(st, nCars, aux.nBlue, key);
        stState(st, g, i, nSims, MAX_CARS_SIM);   // whole state, free slots zeroed
    } else {
        ldState(st, g, i, nSims, nCars);
        kickoffKeepBroadphase(st, aux.nBlue, key);
        stState(st, g, i, nSims, nCars);
    }
    aux.touched[i] = 0;
    for (int c = 0; c < nCars; c++) { WdProbe& p = aux.probe[i * MAX_CARS_SIM + c]; p.init = 0; p.landings = 0; p.landTick = -1; p.value = 0.f; p.aim = 0.f; }
}

// Puts the sims with mask[i] != 0 into the given states (layout: simSetState in core/sim.cuh).
__global__ void kSetState(uint32_t* g, int nSims, int nCars, const uint8_t* mask, const float* in, Aux aux)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims || !mask[i]) return;
    SimState1 st;
    ldState(st, g, i, nSims, nCars);
    simSetState(st, in + (size_t)i * (9 + 21 * nCars), nCars, aux.nBlue, hmix(aux.seed, (unsigned)i, *aux.counter));
    stState(st, g, i, nSims, nCars);
    aux.touched[i] = 0;
    for (int c = 0; c < nCars; c++) { WdProbe& w = aux.probe[i * MAX_CARS_SIM + c]; w.init = 0; w.landings = 0; w.landTick = -1; w.value = 0.f; w.aim = 0.f; }
}

// Whole states: sim i gets the SimState1 words in[src[i] * SW ...], as kGetWords wrote them (or the CPU build, same layout).
__global__ void kSetWords(uint32_t* g, int nSims, const uint32_t* in, const int64_t* src)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    const uint32_t* from = in + (size_t)src[i] * SW;
#pragma unroll 8
    for (int w = 0; w < SW; w++) g[(size_t)w * nSims + i] = from[w];
}

// the reverse of kSetWords: out [n, SW], row by row
__global__ void kGetWords(const uint32_t* g, int nSims, uint32_t* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    uint32_t* to = out + (size_t)i * SW;
#pragma unroll 8
    for (int w = 0; w < SW; w++) to[w] = g[(size_t)w * nSims + i];
}

template <int MAXC>
__global__ void kStepMono(ArenaView A, uint32_t* g, int nSims, int nCars, int tickSkip, const float* ctlIn, const float* ctlLate, int switchTick, int32_t* goal, Aux aux)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    SimState1 st;
    ldState(st, g, i, nSims, nCars);
    Controls ctl[MAX_CARS_SIM];
    for (int c = 0; c < nCars; c++) ctl[c] = loadCtl(ctlIn, i, c, nCars);
    int bits = 0, gl = 0;
    WdProbe* pr = aux.probe + i * MAX_CARS_SIM;
    for (int c = 0; c < nCars; c++) wdBegin(pr[c], st.cars[c]);
    for (int t = 0; t < tickSkip; t++) {
        if (t == switchTick)
            for (int c = 0; c < nCars; c++) ctl[c] = loadCtl(ctlLate, i, c, nCars);
        simTick1K(A, st, ctl, cK, ((PhysScratch<MAXC>*)aux.work)[i]);
        noteTouches(st, bits);
        for (int c = 0; c < nCars; c++) wdTick(pr[c], st.cars[c], st.ball.pos, t);
        if (!gl && ballScored(st.ball)) gl = st.ball.pos.y > 0.f ? 1 : 2;   // ball in +y = blue scored
    }
    stState(st, g, i, nSims, nCars);
    aux.touched[i] = bits;
    goal[i] = gl;
}

// graph layout
__global__ void kBegin(const uint32_t* g, int32_t* goal, int nSims, int nCars, Aux aux)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    goal[i] = 0;
    aux.touched[i] = 0;
    for (int c = 0; c < nCars; c++) {
        CarState car;
        ldWords(&car, CAR_W0 + c * CAR_WN, CAR_WN, g, i, nSims);
        wdBegin(aux.probe[i * MAX_CARS_SIM + c], car);
    }
}

__global__ void kCarPre(ArenaView A, uint32_t* g, int nSims, int nCars, const float* ctlIn)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nSims * nCars) return;
    const int c = t / nSims, i = t - c * nSims;
    CarState car;
    ldWords(&car, CAR_W0 + c * CAR_WN, CAR_WN, g, i, nSims);
    const int tick = (int)g[(size_t)TICK_W * nSims + i];
#ifdef BSIM_V3_WHEELS
    return;   // the car pre-tick can push the ball and other cars: kSimRest does the whole tick
#elif defined(BSIM_V3_CAR)
    carTickStartV3(car);
    carPreTickV3(A, car, loadCtl(ctlIn, i, c, nCars), cK, simErpDt(tick));
#else
    carPreTick(A, car, loadCtl(ctlIn, i, c, nCars), cK, simErpDt(tick));
#endif
    stWords(&car, CAR_W0 + c * CAR_WN, CAR_WN, g, i, nSims);
}

template <int MAXC>
__global__ void kSimRest(ArenaView A, uint32_t* g, int nSims, int nCars, const float* ctlIn, int32_t* goal, Aux aux, int t)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    SimState1 st;
    ldState(st, g, i, nSims, nCars);
    Controls ctl[MAX_CARS_SIM];
    for (int c = 0; c < nCars; c++) ctl[c] = loadCtl(ctlIn, i, c, nCars);
#ifdef BSIM_V3_WHEELS
    simTick1K(A, st, ctl, cK, ((PhysScratch<MAXC>*)aux.work)[i]);
#else
#ifdef BSIM_V3_CAR
    ballTickStartV3(st.ball);   // kCarPre does not read the ball, so this is the same order as simTick1K
#endif
    simTickRest(A, st, ctl, cK, ((PhysScratch<MAXC>*)aux.work)[i]);
#endif
    int bits = aux.touched[i];
    noteTouches(st, bits);
    aux.touched[i] = bits;
    for (int c = 0; c < nCars; c++) wdTick(aux.probe[i * MAX_CARS_SIM + c], st.cars[c], st.ball.pos, t);
    if (!goal[i] && ballScored(st.ball)) goal[i] = st.ball.pos.y > 0.f ? 1 : 2;
    stState(st, g, i, nSims, nCars);
}

__global__ void kCount(Aux aux) { (*aux.counter)++; }

__global__ void kExport(const uint32_t* g, int nSims, int nCars, const Aux aux, float* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    SimState1 st;
    ldState(st, g, i, nSims, nCars);
    const int W = BSIM_BALL_W + nCars * BSIM_CAR_W + BSIM_PADS_W;
    float* o = out + (size_t)i * W;
    auto put3 = [&](V3 v, float s) { o[0] = v.x * s; o[1] = v.y * s; o[2] = v.z * s; o += 3; };
    put3(st.ball.pos, BT_TO_UU); put3(st.ball.vel, BT_TO_UU); put3(st.ball.ang, 1.f);
    const int bits = aux.touched[i];
    for (int c = 0; c < nCars; c++) {
        const CarState& k = st.cars[c];
        put3(k.pos, BT_TO_UU); put3(k.vel, BT_TO_UU); put3(k.ang, 1.f);
        put3(col0(k.rot), 1.f); put3(col2(k.rot), 1.f);
        const bool hasFlip = k.onGround || (!k.hasFlipped && !k.hasDoubleJumped && k.airTimeSinceJump < DOUBLEJUMP_MAX_DELAY);
        o[0] = k.boost; o[1] = (float)(k.onGround != 0); o[2] = hasFlip ? 1.f : 0.f; o[3] = (float)(k.isDemoed != 0);
        o[4] = (float)k.team; o[5] = (bits >> c) & 1 ? 1.f : 0.f; o[6] = (float)(k.isSupersonic != 0);
        const WdProbe& p = aux.probe[i * MAX_CARS_SIM + c];
        o[7] = k.airTime; o[8] = (float)k.demoCount; o[9] = k.ballTouchTick >= 0 ? (float)(st.tick - k.ballTouchTick) : -1.f;
        o[10] = (float)(k.isFlipping != 0); o[11] = (float)p.landings; o[12] = (float)p.landTick; o[13] = p.value; o[14] = p.aim;
        o[15] = k.worldContact && k.worldContactNormal.z > 0.9f ? 1.f : 0.f;   // on its roof
        o[16] = (float)(k.hasJumped != 0);
        o += 17;
    }
    for (int p = 0; p < N_PADS; p++) o[p] = st.pads.cooldown[p] > 0.f ? 1.f / (1.f + st.pads.cooldown[p]) : 1.f;   // 1 = there, rises to 1 as it comes back
}

// ---------------------------------------------------------------- ball prediction
// Per sim a ring of the predicted ball (pos, vel in BT units) for every tick up to PRED_HORIZON ahead. While the real ball is
// where the ring said it would be, a step only extends the ring by tickSkip ticks; otherwise (touch, reset) it is recomputed.
constexpr int BP_RING = 256, BP_HORIZON = 240, BP_SLICES = 8, BP_SLICE_TICKS = 30;
struct PredBufs {
    float* ring;      // [BP_RING * 6 * nSims]: ((slot * 6 + k) * nSims + i)
    float* tail;      // [9 * nSims]: full ball state at head + BP_HORIZON
    int* head;        // [nSims], -1 = empty
    int* list;        // [nSims] sims to recompute
    int* count;       // [1]
};
__device__ __forceinline__ void bpStore(const PredBufs& P, int n, int i, int slot, const BallState& b)
{
    float* r = P.ring + (size_t)(slot & (BP_RING - 1)) * 6 * n + i;
    r[0] = b.pos.x; r[n] = b.pos.y; r[2 * n] = b.pos.z; r[3 * n] = b.vel.x; r[4 * n] = b.vel.y; r[5 * n] = b.vel.z;
}
__device__ __forceinline__ void bpRun(const ArenaView& A, const PredBufs& P, int n, int i, BallState b, int slot, int ticks)
{
    for (int t = 1; t <= ticks; t++) {
#ifdef BSIM_V3_CAR
        ballTickStartV3(b);
#endif
        ballTickAlone(A, b);
        ballFinish(b);
        bpStore(P, n, i, slot + t, b);
    }
    float* q = P.tail + i;
    q[0] = b.pos.x; q[n] = b.pos.y; q[2 * n] = b.pos.z; q[3 * n] = b.vel.x; q[4 * n] = b.vel.y; q[5 * n] = b.vel.z;
    q[6 * n] = b.ang.x; q[7 * n] = b.ang.y; q[8 * n] = b.ang.z;
}
__global__ void kPredAdvance(ArenaView A, const uint32_t* g, int nSims, int nCars, int tickSkip, PredBufs P)   // tickSkip 0: same moment again (after resets)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    SimState1 st;
    ldState(st, g, i, nSims, 0);
    const int head = P.head[i];
    if (head >= 0) {
        const float* r = P.ring + (size_t)((head + tickSkip) & (BP_RING - 1)) * 6 * nSims + i;
        const V3 dp = st.ball.pos - v3(r[0], r[nSims], r[2 * nSims]), dv = st.ball.vel - v3(r[3 * nSims], r[4 * nSims], r[5 * nSims]);
        const float pt = 1.f * UU_TO_BT, vt = 2.f * UU_TO_BT;
        if (len2(dp) < pt * pt && len2(dv) < vt * vt) {
            const float* q = P.tail + i;
            BallState b{};
            b.pos = v3(q[0], q[nSims], q[2 * nSims]); b.vel = v3(q[3 * nSims], q[4 * nSims], q[5 * nSims]); b.ang = v3(q[6 * nSims], q[7 * nSims], q[8 * nSims]);
            if (tickSkip) bpRun(A, P, nSims, i, b, head + BP_HORIZON, tickSkip);
            P.head[i] = (head + tickSkip) & (BP_RING - 1);
            return;
        }
    }
    P.list[atomicAdd(P.count, 1)] = i;
}
__global__ void kPredFull(ArenaView A, const uint32_t* g, int nSims, PredBufs P)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *P.count) return;
    const int i = P.list[j];
    SimState1 st;
    ldState(st, g, i, nSims, 0);
    BallState b{};
    b.pos = st.ball.pos; b.vel = st.ball.vel; b.ang = st.ball.ang;
    P.head[i] = 0;
    bpStore(P, nSims, i, 0, b);
    bpRun(A, P, nSims, i, b, 0, BP_HORIZON);
}
__global__ void kPredGather(int nSims, PredBufs P, float* out)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nSims * BP_SLICES) return;
    const int i = j / BP_SLICES, k = j - i * BP_SLICES;
    const float* r = P.ring + (size_t)((P.head[i] + (k + 1) * BP_SLICE_TICKS) & (BP_RING - 1)) * 6 * nSims + i;
    for (int c = 0; c < 6; c++) out[(size_t)j * 6 + c] = r[(size_t)c * nSims] * BT_TO_UU;
}

// ---------------------------------------------------------------- host side
struct Arena {
    ArenaView dv;
    std::vector<void*> allocs;
};

struct Env {
    Arena* arena;
    int nSims, nCars, tickSkip;
    bool mono;
    uint32_t* state = nullptr;
    Aux aux{};
    PredBufs pred{};
    cudaGraphExec_t graph = nullptr;
    const float* gCtl = nullptr;
    const float* gLate = nullptr;
    int gSwitch = -1;
    int32_t* gGoal = nullptr;
};

template <class T> static T* upload(const std::vector<T>& v, std::vector<void*>& allocs)
{
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T) + 16) != cudaSuccess) return nullptr;
    allocs.push_back(d);
    if (cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    return d;
}

BSIM_API void* bsim_arena_load(const char* meshDir)
{
    ArenaHost ah;
    if (!ah.load(meshDir)) { g_err = std::string("could not load collision meshes from ") + meshDir; return nullptr; }
    Arena* a = new Arena;
    ArenaView dv = ah.view();
    auto& al = a->allocs;
    dv.tris = upload(ah.tris, al);
    dv.triInfo = upload(ah.edgeInfo, al);
    dv.triMesh = upload(ah.meshOf, al);
    dv.ballGrid.cellStart = upload(ah.ballGrid.cellStart, al);
    dv.ballGrid.cellTris = upload(ah.ballGrid.cellTris, al);
    dv.carGrid.cellStart = dv.ballGrid.cellStart;   // car grid == ball grid (same cell size and radius)
    dv.carGrid.cellTris = dv.ballGrid.cellTris;
    dv.wheelGrid.cellStart = upload(ah.wheelGrid.cellStart, al);
    dv.wheelGrid.cellTris = upload(ah.wheelGrid.cellTris, al);
    dv.bpCellStart = upload(ah.bpCellStart, al);
    dv.bpCellStatics = upload(ah.bpCellStatics, al);
    dv.staticAabb = upload(ah.staticAabb, al);
    for (void* p : al) if (!p) { g_err = "cudaMalloc/cudaMemcpy failed while uploading the arena"; return nullptr; }
    a->dv = dv;
    CarConst K;
    carConstInit(K);
    CKR(cudaMemcpyToSymbol(cK, &K, sizeof(K)), nullptr);
    return a;
}

BSIM_API void bsim_arena_free(void* arena)
{
    Arena* a = (Arena*)arena;
    if (!a) return;
    for (void* p : a->allocs) cudaFree(p);
    delete a;
}

BSIM_API int bsim_state_width(int nCars) { return BSIM_BALL_W + nCars * BSIM_CAR_W + BSIM_PADS_W; }

static void* createEnv(void* arena, int nSims, int nCars, int nBlue, int tickSkip, uint32_t seed)
{
    if (!arena) { g_err = "arena is NULL"; return nullptr; }
    if (nSims < 1 || tickSkip < 1) { g_err = "n_sims and tick_skip must be >= 1"; return nullptr; }
    Env* e = new Env;
    e->arena = (Arena*)arena;
    e->nSims = nSims; e->nCars = nCars; e->tickSkip = tickSkip;
    const char* k = std::getenv("BSIM_KERNEL");
    e->mono = k ? std::string(k) == "mono" : nSims > 3072;
    CKR(cudaMalloc(&e->state, (size_t)SW * 4 * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.touched, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.counter, sizeof(unsigned)), nullptr);
    CKR(cudaMalloc(&e->aux.work, (nCars == 2 ? sizeof(PhysScratch<2>) : sizeof(PhysScratch<6>)) * nSims), nullptr);
    CKR(cudaMemset(e->aux.counter, 0, sizeof(unsigned)), nullptr);
    CKR(cudaMalloc(&e->aux.probe, sizeof(WdProbe) * nSims * MAX_CARS_SIM), nullptr);
    CKR(cudaMemset(e->aux.probe, 0, sizeof(WdProbe) * nSims * MAX_CARS_SIM), nullptr);
    e->aux.seed = seed;
    e->aux.nBlue = nBlue;
    const int bs = 64, nb = (nSims + bs - 1) / bs;
    kReset<<<nb, bs>>>(e->state, nSims, nCars, nullptr, e->aux, 1);
    CKR(cudaDeviceSynchronize(), nullptr);
    return e;
}

BSIM_API void* bsim_create(void* arena, int nSims, int nCars, int tickSkip, uint32_t seed)
{
    if (nCars < 2 || nCars > MAX_CARS_SIM || nCars % 2) { g_err = "n_cars must be 2, 4 or 6"; return nullptr; }
    return createEnv(arena, nSims, nCars, nCars / 2, tickSkip, seed);
}

// Uneven teams: cars [0, nBlue) are blue, the next nOrange orange.
BSIM_API void* bsim_create_teams(void* arena, int nSims, int nBlue, int nOrange, int tickSkip, uint32_t seed)
{
    if (nBlue < 1 || nOrange < 1 || nBlue > MAX_CARS_SIM / 2 || nOrange > MAX_CARS_SIM / 2) { g_err = "team sizes must be 1, 2 or 3"; return nullptr; }
    return createEnv(arena, nSims, nBlue + nOrange, nBlue, tickSkip, seed);
}

BSIM_API void bsim_free(void* env)
{
    Env* e = (Env*)env;
    if (!e) return;
    if (e->graph) cudaGraphExecDestroy(e->graph);
    cudaFree(e->pred.ring); cudaFree(e->pred.tail); cudaFree(e->pred.head); cudaFree(e->pred.list); cudaFree(e->pred.count);
    cudaFree(e->state); cudaFree(e->aux.touched); cudaFree(e->aux.counter); cudaFree(e->aux.probe); cudaFree(e->aux.work);
    delete e;
}

BSIM_API int bsim_reset(void* env, const uint8_t* mask, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 64, nb = (e->nSims + bs - 1) / bs;
    kReset<<<nb, bs, 0, s>>>(e->state, e->nSims, e->nCars, mask, e->aux, 0);
    kCount<<<1, 1, 0, s>>>(e->aux);
    CKR(cudaGetLastError(), 1);
    return 0;
}

BSIM_API int bsim_set_state(void* env, const uint8_t* mask, const float* states, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 64, nb = (e->nSims + bs - 1) / bs;
    kSetState<<<nb, bs, 0, s>>>(e->state, e->nSims, e->nCars, mask, states, e->aux);
    kCount<<<1, 1, 0, s>>>(e->aux);
    CKR(cudaGetLastError(), 1);
    return 0;
}

BSIM_API int bsim_state_words() { return SW; }

// words [m, SW], src [nSims] int64 indices into words; the ball prediction is recomputed at the next call
BSIM_API int bsim_set_words(void* env, const uint32_t* words, const int64_t* src, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 64, nb = (e->nSims + bs - 1) / bs;
    kSetWords<<<nb, bs, 0, s>>>(e->state, e->nSims, words, src);
    CKR(cudaMemsetAsync(e->aux.touched, 0, sizeof(int32_t) * e->nSims, s), 1);
    CKR(cudaMemsetAsync(e->aux.probe, 0, sizeof(WdProbe) * e->nSims * MAX_CARS_SIM, s), 1);
    if (e->pred.head) CKR(cudaMemsetAsync(e->pred.head, 0xFF, sizeof(int) * e->nSims, s), 1);
    CKR(cudaGetLastError(), 1);
    return 0;
}

BSIM_API int bsim_get_words(void* env, uint32_t* out, void* stream)
{
    Env* e = (Env*)env;
    const int bs = 64, nb = (e->nSims + bs - 1) / bs;
    kGetWords<<<nb, bs, 0, (cudaStream_t)stream>>>(e->state, e->nSims, out);
    CKR(cudaGetLastError(), 1);
    return 0;
}

static int buildGraph(Env* e, const float* ctl, const float* late, int switchTick, int32_t* goal)
{
    if (e->graph) { cudaGraphExecDestroy(e->graph); e->graph = nullptr; }
    cudaStream_t cs;
    CKR(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), 1);
    const ArenaView& A = e->arena->dv;
    const int n = e->nSims, bs = 64, nb = (n + bs - 1) / bs;
    cudaGraph_t gr;
    CKR(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), 1);
    kBegin<<<nb, bs, 0, cs>>>(e->state, goal, n, e->nCars, e->aux);
    for (int t = 0; t < e->tickSkip; t++) {
        const float* cur = t >= switchTick ? late : ctl;
#ifndef BSIM_V3_WHEELS
        kCarPre<<<(n * e->nCars + bs - 1) / bs, bs, 0, cs>>>(A, e->state, n, e->nCars, cur);
#endif
        if (e->nCars == 2) kSimRest<2><<<nb, bs, 0, cs>>>(A, e->state, n, e->nCars, cur, goal, e->aux, t);
        else kSimRest<6><<<nb, bs, 0, cs>>>(A, e->state, n, e->nCars, cur, goal, e->aux, t);
    }
    kCount<<<1, 1, 0, cs>>>(e->aux);
    CKR(cudaStreamEndCapture(cs, &gr), 1);
    CKR(cudaGraphInstantiate(&e->graph, gr, 0), 1);
    cudaGraphDestroy(gr);
    cudaStreamDestroy(cs);
    e->gCtl = ctl; e->gLate = late; e->gSwitch = switchTick; e->gGoal = goal;
    return 0;
}

BSIM_API int bsim_step(void* env, const float* ctl, const float* late, int switchTick, int32_t* goal, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    if (e->mono) {
        const int bs = 64, nb = (e->nSims + bs - 1) / bs;
        if (e->nCars == 2) kStepMono<2><<<nb, bs, 0, s>>>(e->arena->dv, e->state, e->nSims, e->nCars, e->tickSkip, ctl, late, switchTick, goal, e->aux);
        else kStepMono<6><<<nb, bs, 0, s>>>(e->arena->dv, e->state, e->nSims, e->nCars, e->tickSkip, ctl, late, switchTick, goal, e->aux);
        kCount<<<1, 1, 0, s>>>(e->aux);
    } else {
        // the graph bakes in the buffer addresses; it is rebuilt when the caller passes different buffers
        if (!e->graph || e->gCtl != ctl || e->gLate != late || e->gSwitch != switchTick || e->gGoal != goal)
            if (buildGraph(e, ctl, late, switchTick, goal)) return 1;
        CKR(cudaGraphLaunch(e->graph, s), 1);
    }
    CKR(cudaGetLastError(), 1);
    return 0;
}

// out: [nSims, 8, 6] predicted ball pos and vel (UU) 30, 60, ... 240 ticks ahead. Call once after every step / reset.
BSIM_API int bsim_ball_pred(void* env, float* out, int advance, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int n = e->nSims;
    PredBufs& P = e->pred;
    if (!P.ring) {
        CKR(cudaMalloc(&P.ring, sizeof(float) * BP_RING * 6 * n), 1);
        CKR(cudaMalloc(&P.tail, sizeof(float) * 9 * n), 1);
        CKR(cudaMalloc(&P.head, sizeof(int) * n), 1);
        CKR(cudaMalloc(&P.list, sizeof(int) * n), 1);
        CKR(cudaMalloc(&P.count, sizeof(int)), 1);
        CKR(cudaMemset(P.head, 0xFF, sizeof(int) * n), 1);
    }
    const int bs = 64, nb = (n + bs - 1) / bs;
    CKR(cudaMemsetAsync(P.count, 0, sizeof(int), s), 1);
    kPredAdvance<<<nb, bs, 0, s>>>(e->arena->dv, e->state, n, e->nCars, advance ? e->tickSkip : 0, P);
    kPredFull<<<nb, bs, 0, s>>>(e->arena->dv, e->state, n, P);
    kPredGather<<<(n * BP_SLICES + 127) / 128, 128, 0, s>>>(n, P, out);
    CKR(cudaGetLastError(), 1);
    return 0;
}

BSIM_API int bsim_export(void* env, float* out, void* stream)
{
    Env* e = (Env*)env;
    const int bs = 64, nb = (e->nSims + bs - 1) / bs;
    kExport<<<nb, bs, 0, (cudaStream_t)stream>>>(e->state, e->nSims, e->nCars, e->aux, out);
    CKR(cudaGetLastError(), 1);
    return 0;
}
