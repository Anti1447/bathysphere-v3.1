// Bathysphere sim – the same simulation code (core/*.cuh) on the CPU, for tests and for machines without an NVIDIA card.
// One sim = SW words (a SimState1), the layout of bsim_get_words / bsim_set_words. Loaded by bathysphere/cpu.py.
#include <cstdint>
#include <cstring>
#include "arena_host.h"
#include "../core/sim.cuh"

using namespace bsim;
static ArenaHost g_arena;
static ArenaView g_view;
static CarConst g_k;
constexpr int SW = sizeof(SimState1) / 4;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

static SimState1 get(const uint32_t* w, int i) { SimState1 s; std::memcpy(&s, w + (size_t)i * SW, sizeof s); return s; }
static void put(const SimState1& s, uint32_t* w, int i) { std::memcpy(w + (size_t)i * SW, &s, sizeof s); }

API int cpu_words() { return SW; }

API int cpu_init(const char* meshDir)
{
    if (!g_arena.load(meshDir)) return 1;
    g_view = g_arena.view();
    carConstInit(g_k);
    return 0;
}

// fresh: words hold nothing yet
API void cpu_kickoff(uint32_t* words, int n, int nCars, int nBlue, const uint8_t* mask, unsigned seed, int fresh)
{
    for (int i = 0; i < n; i++) {
        if (mask && !mask[i]) continue;
        const unsigned key = hmix(seed, (unsigned)i, 0xA5A5u);
        SimState1 s{};
        if (fresh) kickoff(s, nCars, nBlue, key);
        else { s = get(words, i); kickoffKeepBroadphase(s, nBlue, key); }
        put(s, words, i);
    }
}

API void cpu_set_state(uint32_t* words, int n, int nCars, int nBlue, const uint8_t* mask, const float* in, unsigned seed)
{
    for (int i = 0; i < n; i++) {
        if (!mask[i]) continue;
        SimState1 s = get(words, i);
        simSetState(s, in + (size_t)i * (9 + 21 * nCars), nCars, nBlue, hmix(seed, (unsigned)i, 0u));
        put(s, words, i);
    }
}

// touched[i]: bit c = car c touched the ball during these ticks; goal[i]: 0, 1 blue scored, 2 orange scored
API void cpu_step(uint32_t* words, int n, const float* ctl, const float* late, int switchTick, int ticks, int32_t* goal, int32_t* touched)
{
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n; i++) {
        SimState1 s = get(words, i);
        Controls k[MAX_CARS_SIM];
        auto load = [&](const float* from) {
            for (int c = 0; c < s.nCars; c++) {
                const float* p = from + ((size_t)i * s.nCars + c) * 8;
                auto axis = [](float x) { return fminf(fmaxf(x, -1.f), 1.f); };
                k[c].throttle = axis(p[0]); k[c].steer = axis(p[1]); k[c].pitch = axis(p[2]); k[c].yaw = axis(p[3]); k[c].roll = axis(p[4]);
                k[c].jump = p[5] > 0.5f; k[c].boost = p[6] > 0.5f; k[c].handbrake = p[7] > 0.5f;
            }
        };
        load(ctl);
        goal[i] = touched[i] = 0;
        for (int t = 0; t < ticks; t++) {
            if (t == switchTick) load(late);
            simTick1K(g_view, s, k, g_k);
            for (int c = 0; c < s.nCars; c++) if (s.cars[c].ballTouchTick == s.tick - 1) touched[i] |= 1 << c;
            if (!goal[i] && ballScored(s.ball)) goal[i] = s.ball.pos.y > 0.f ? 1 : 2;
        }
        put(s, words, i);
    }
}

// as kExport in capi/bathysphere_sim.cu; the four wd_ columns stay 0
API void cpu_export(const uint32_t* words, int n, const int32_t* touched, float* out)
{
    for (int i = 0; i < n; i++) {
        const SimState1 s = get(words, i);
        float* o = out + (size_t)i * (9 + s.nCars * 32 + N_PADS);
        auto put3 = [&](V3 v, float f) { o[0] = v.x * f; o[1] = v.y * f; o[2] = v.z * f; o += 3; };
        put3(s.ball.pos, BT_TO_UU); put3(s.ball.vel, BT_TO_UU); put3(s.ball.ang, 1.f);
        for (int c = 0; c < s.nCars; c++) {
            const CarState& k = s.cars[c];
            put3(k.pos, BT_TO_UU); put3(k.vel, BT_TO_UU); put3(k.ang, 1.f); put3(col0(k.rot), 1.f); put3(col2(k.rot), 1.f);
            std::memset(o, 0, 17 * 4);
            o[0] = k.boost; o[1] = (float)(k.onGround != 0);
            o[2] = k.onGround || (!k.hasFlipped && !k.hasDoubleJumped && k.airTimeSinceJump < DOUBLEJUMP_MAX_DELAY);
            o[3] = (float)(k.isDemoed != 0); o[4] = (float)k.team; o[5] = (float)((touched[i] >> c) & 1); o[6] = (float)(k.isSupersonic != 0);
            o[7] = k.airTime; o[8] = (float)k.demoCount; o[9] = k.ballTouchTick >= 0 ? (float)(s.tick - k.ballTouchTick) : -1.f;
            o[10] = (float)(k.isFlipping != 0); o[15] = k.worldContact && k.worldContactNormal.z > 0.9f ? 1.f : 0.f; o[16] = (float)(k.hasJumped != 0);
            o += 17;
        }
        for (int p = 0; p < N_PADS; p++) o[p] = s.pads.cooldown[p] > 0.f ? 1.f / (1.f + s.pads.cooldown[p]) : 1.f;
    }
}

// the ball alone, 30, 60, ... 240 ticks ahead: out [n, 8, 6] pos, vel (computed anew each time; the GPU extends its last one)
API void cpu_ball_pred(const uint32_t* words, int n, float* out)
{
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n; i++) {
        const SimState1 s = get(words, i);
        BallState b{};
        b.pos = s.ball.pos; b.vel = s.ball.vel; b.ang = s.ball.ang;
        for (int t = 1; t <= 240; t++) {
#ifdef BSIM_V3_CAR
            ballTickStartV3(b);
#endif
            ballTickAlone(g_view, b);
            ballFinish(b);
            if (t % 30) continue;
            float* o = out + ((size_t)i * 8 + t / 30 - 1) * 6;
            o[0] = b.pos.x * BT_TO_UU; o[1] = b.pos.y * BT_TO_UU; o[2] = b.pos.z * BT_TO_UU;
            o[3] = b.vel.x * BT_TO_UU; o[4] = b.vel.y * BT_TO_UU; o[5] = b.vel.z * BT_TO_UU;
        }
    }
}
