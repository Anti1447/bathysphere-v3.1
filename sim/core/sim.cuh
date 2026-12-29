// Modified from the original Bathysphere (2026-12), see CHANGES.md.
// Bathysphere sim – one sim (host reference path). The GPU kernel calls the same object functions per lane.
#pragma once
#include "ball.cuh"
#include "physics.cuh"
#include "boostpads.cuh"

namespace bsim {

constexpr int MAX_CARS_SIM = 6;

struct SimState1 {
    BallState ball;
    CarState cars[MAX_CARS_SIM];
    PadState pads;
    int nCars;
    int tick;
};

BSIM_HD void simInit1(SimState1& s, V3 ballPos, V3 ballVel, V3 ballAng, const CarInit1* cars, int nCars)
{
    s = {};
    s.ball.pos = ballPos; s.ball.vel = ballVel; s.ball.ang = ballAng;
    s.nCars = nCars;
    padsInit(s.pads);
    for (int c = 0; c < nCars; c++) {
        CarState& k = s.cars[c];
        k = {};
        k.team = cars[c].team;
        k.pos = cars[c].pos; k.vel = cars[c].vel; k.ang = cars[c].ang; k.rot = cars[c].rot;
        k.boost = cars[c].boost;
        k.onGround = cars[c].onGround;
        k.bumpOther = -1; k.ballTouchTick = -1; k.extraImpulseTick = -1000000;
    }
    bpInitProxies(s.ball, s.cars, nCars);
}

#ifdef BSIM_V3_CAR
// After a state setter wrote the jump / flip flags (sim/car/base.rs set_state): the v3 jump block and flip clock follow from them.
// The wheel contacts themselves are read from the pose on the first tick (v3Init = 0).
BSIM_HD void carSetFlagsV3(CarState& k)
{
    k.v3JumpBlocked = k.hasJumped;
    k.v3JumpCachedGround = k.onGround;
    k.v3FlipClockStarted = k.hasFlipped;
}
#endif

BSIM_HD unsigned hmix(unsigned a, unsigned b, unsigned c)
{
    unsigned h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return h;
}

// Random kickoff (RocketSim Arena::ResetToRandomKickoff): shuffled kickoff spots, ball at rest in the centre.
BSIM_HD void kickoff(SimState1& st, int nCars, int nBlue, unsigned key)
{
    CarInit1 ci[MAX_CARS_SIM];
    for (int c = 0; c < nCars; c++) {
        ci[c].team = c < nBlue ? 0 : 1;
        ci[c].pos = zero3(); ci[c].vel = zero3(); ci[c].ang = zero3(); ci[c].rot = identity3();
        ci[c].boost = 100.f / 3.f; ci[c].onGround = 1;
    }
    simInit1(st, v3(0.f, 0.f, BALL_REST_Z * UU_TO_BT), zero3(), zero3(), ci, nCars);
    int order[5] = {0, 1, 2, 3, 4};
    for (int i = 4; i > 0; i--) {
        const int j = (int)(hmix(key, (unsigned)i, 3u) % (unsigned)(i + 1));
        const int t = order[i]; order[i] = order[j]; order[j] = t;
    }
    kickoffCars(st.cars, nCars, order);
    for (int c = 0; c < nCars; c++) st.cars[c].rngState = (int)hmix(key, (unsigned)c, 11u);
}

// A new kickoff. Like a RocketSim arena that is reset (not recreated), the broadphase
// keeps its state and the tick counter keeps running (the first-tick solver time step of 1/60 applies only once).
BSIM_HD void kickoffKeepBroadphase(SimState1& st, int nBlue, unsigned key)
{
    const int n = st.nCars, tick = st.tick;
    BpSave bs;
    bpSave(bs, st.ball, st.cars, n);
    kickoff(st, n, nBlue, key);
    bpRestore(bs, st.ball, st.cars, n);
    st.tick = tick;
}

// State setter: p = ball pos3 vel3 ang3, per car pos3 vel3 ang3 forward3 up3 boost onGround hasJumped hasFlipped airTime
// airTimeSinceJump (Unreal units, radians, seconds). Broadphase and tick counter keep running, as after a kickoff.
BSIM_HD void simSetState(SimState1& st, const float* p, int nCars, int nBlue, unsigned key)
{
    const int tick = st.tick;
    BpSave bs;
    bpSave(bs, st.ball, st.cars, nCars);
    CarInit1 ci[MAX_CARS_SIM];
    for (int c = 0; c < nCars; c++) {
        const float* q = p + 9 + 21 * c;
        ci[c].team = c < nBlue ? 0 : 1;
        ci[c].pos = v3(q[0], q[1], q[2]) * UU_TO_BT; ci[c].vel = v3(q[3], q[4], q[5]) * UU_TO_BT; ci[c].ang = v3(q[6], q[7], q[8]);
        const V3 f = v3(q[9], q[10], q[11]), u = v3(q[12], q[13], q[14]), r = cross(u, f);
        ci[c].rot.r0 = v3(f.x, r.x, u.x); ci[c].rot.r1 = v3(f.y, r.y, u.y); ci[c].rot.r2 = v3(f.z, r.z, u.z);
        ci[c].boost = q[15]; ci[c].onGround = q[16] > 0.5f;
    }
    simInit1(st, v3(p[0], p[1], p[2]) * UU_TO_BT, v3(p[3], p[4], p[5]) * UU_TO_BT, v3(p[6], p[7], p[8]), ci, nCars);
    for (int c = 0; c < nCars; c++) {
        const float* q = p + 9 + 21 * c;
        CarState& k = st.cars[c];
        k.hasJumped = q[17] > 0.5f; k.hasFlipped = q[18] > 0.5f; k.airTime = q[19]; k.airTimeSinceJump = q[20];
        k.rngState = (int)hmix(key, (unsigned)c, 17u);
#ifdef BSIM_V3_CAR
        carSetFlagsV3(k);
#endif
    }
    bpRestore(bs, st.ball, st.cars, nCars);
    st.tick = tick;
}

// btContactSolverInfo::m_timeStep is 1/60 before the first step of a RocketSim arena
BSIM_HD float simErpDt(int tick) { return tick == 0 ? 1.f / 60.f : TICK_DT; }

// Rest of a tick after carPreTick of all cars: pads, physics (serial, in Bullet's order), PostTick per car,
// pad pickup, ball finish. Kept separate so the GPU can compute carPreTick with one thread per car.
template <int MAXC>
BSIM_HD void simTickRest(const ArenaView& A, SimState1& s, const Controls* ctl, const CarConst& K, PhysScratch<MAXC>& W)
{
    PadTick pt;
    if (s.nCars > 0) padsPreTick(s.pads, pt);
    BSIM_PMARK(2);   // padsPreTick
    physicsStep(A, s.ball, s.cars, s.nCars, K, s.tick, W);
    BSIM_PMARK(-1);
    for (int c = 0; c < s.nCars; c++) { carPostTick(s.cars[c], ctl[c]); carFinish(s.cars[c]); 
#ifdef BSIM_V3_CAR
        padsCheckCarV3(s.pads, pt, s.cars[c], c, K);
#else
        padsCheckCar(s.pads, pt, s.cars[c], c, K);
#endif
    }
    BSIM_PMARK(11);   // PostTick, Finish, pad check
    if (s.nCars > 0) padsPostTick(s.pads, pt, s.cars, s.nCars);
    ballFinish(s.ball);
    BSIM_PMARK(12);   // padsPostTick, ballFinish
    s.tick++;
}

// One tick as in RocketSim Arena::Step: carPreTick per car (depends only on that car), then the rest.
template <int MAXC>
BSIM_HD void simTick1K(const ArenaView& A, SimState1& s, const Controls* ctl, const CarConst& K, PhysScratch<MAXC>& W)
{
    const float erpDt = simErpDt(s.tick);
    BSIM_PMARK(-1);
    #ifdef BSIM_V3_CAR
    for (int c = 0; c < s.nCars; c++) carTickStartV3(s.cars[c]);
    ballTickStartV3(s.ball);
#ifdef BSIM_V3_WHEELS
    // sim/arena/base.rs step_tick: ball drag and every car's flip z-damp first, then car after car; each car's wheels may
    // push the ball and other cars, so this part cannot run one car per thread
    if (s.ball.activation != 3) s.ball.vel *= powf(1.f - BALL_DRAG, TICK_DT);   // not while asleep
    for (int c = 0; c < s.nCars; c++) carFlipZDampV3(s.cars[c]);
    for (int c = 0; c < s.nCars; c++) {
        const WheelScene scene = {&s.ball, s.cars, s.nCars, c};
        carPreTickV3(A, s.cars[c], ctl[c], K, erpDt, scene);
    }
#else
    for (int c = 0; c < s.nCars; c++) carPreTickV3(A, s.cars[c], ctl[c], K, erpDt);
#endif
#else
    for (int c = 0; c < s.nCars; c++) carPreTick(A, s.cars[c], ctl[c], K, erpDt);
#endif
    BSIM_PMARK(1);   // carPreTick: remainder (boost, free integration, etc.)
    simTickRest(A, s, ctl, K, W);
}

// for the CPU: the working room is filled with junk, so a read before a write shows
#ifndef __CUDACC__
template <int MAXC>
inline void simTick1KJunk(const ArenaView& A, SimState1& s, const Controls* ctl, const CarConst& K)
{
    static thread_local PhysScratch<MAXC> W;
    unsigned char* b = reinterpret_cast<unsigned char*>(&W);
    for (size_t i = 0; i < sizeof W; i++) b[i] = (unsigned char)(0x5b + 37 * i);
    simTick1K(A, s, ctl, K, W);
}
inline void simTick1K(const ArenaView& A, SimState1& s, const Controls* ctl, const CarConst& K)
{
    if (s.nCars == 2) simTick1KJunk<2>(A, s, ctl, K);
    else simTick1KJunk<6>(A, s, ctl, K);
}
#endif

#ifndef __CUDACC__
BSIM_HD void simTick1(const ArenaView& A, SimState1& s, const Controls* ctl)
{
    CarConst K;
    carConstInit(K);
    simTick1K(A, s, ctl, K);
}
#endif

} // namespace bsim
