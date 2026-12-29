// Modified from the original Bathysphere (2026-12), see CHANGES.md.
// Bathysphere sim – boost pads (original code, written by Claude). Reproduces: RocketSim v2.2.1 BoostPad/BoostPadGrid (MIT, (c) Zealan),
// constants from RLConst::BoostPads (locations per RocketSim, which took them from a "Rocket Science" video).
#pragma once
#include "car.cuh"

namespace bsim {

constexpr int N_PADS = 34;           // 6 big + 28 small (Soccar)
// State of all pads of one sim. RocketSim keeps isActive, curLockedCar, prevLockedCar per pad; equivalent here:
//  - isActive == (cooldown == 0): both are only ever set together (init 0/active, PreTick, PostTick 10 s / 4 s / inactive).
//  - prevLocked[c]: bit i if pad i was locked by car c in the previous tick (prevLockedCar == c; at most one car per pad).
//  - curLocked: only within one tick, as masks per car (PadTick, not persistent).
struct PadState {
    float cooldown[N_PADS];
    uint64_t prevLocked[6];
};
struct PadTick {
    uint64_t cur[6];   // bit i: car c collides with pad i in this tick (curLockedCar = highest such c)
};

// Locations (uu): 6 big (x, y, z = 73), 28 small (x, y, z = 70). Fixed table instead of a stack array per call
// (GPU: __constant__ memory; same literals, same values).
#define BSIM_PAD_TABLE {-3584.f, 0.f, 73.f}, {3584.f, 0.f, 73.f}, {-3072.f, 4096.f, 73.f}, {3072.f, 4096.f, 73.f}, \
    {-3072.f, -4096.f, 73.f}, {3072.f, -4096.f, 73.f}, \
    {0.f, -4240.f, 70.f}, {-1792.f, -4184.f, 70.f}, {1792.f, -4184.f, 70.f}, {-940.f, -3308.f, 70.f}, {940.f, -3308.f, 70.f}, \
    {0.f, -2816.f, 70.f}, {-3584.f, -2484.f, 70.f}, {3584.f, -2484.f, 70.f}, {-1788.f, -2300.f, 70.f}, {1788.f, -2300.f, 70.f}, \
    {-2048.f, -1036.f, 70.f}, {0.f, -1024.f, 70.f}, {2048.f, -1036.f, 70.f}, {-1024.f, 0.f, 70.f}, {1024.f, 0.f, 70.f}, \
    {-2048.f, 1036.f, 70.f}, {0.f, 1024.f, 70.f}, {2048.f, 1036.f, 70.f}, {-1788.f, 2300.f, 70.f}, {1788.f, 2300.f, 70.f}, \
    {-3584.f, 2484.f, 70.f}, {3584.f, 2484.f, 70.f}, {0.f, 2816.f, 70.f}, {-940.f, 3308.f, 70.f}, {940.f, 3308.f, 70.f}, \
    {-1792.f, 4184.f, 70.f}, {1792.f, 4184.f, 70.f}, {0.f, 4240.f, 70.f}
#ifdef __CUDACC__
__constant__ float c_padPos[34][3] = {BSIM_PAD_TABLE};
#endif
static const float h_padPos[34][3] = {BSIM_PAD_TABLE};

BSIM_HD V3 padPosUU(int i)
{
#ifdef __CUDA_ARCH__
    return v3(c_padPos[i][0], c_padPos[i][1], c_padPos[i][2]);
#else
    return v3(h_padPos[i][0], h_padPos[i][1], h_padPos[i][2]);
#endif
}

// BoostPadGrid cells of the pads: px = (int)(x / 1024 + 4), py = (int)(y / 1024 + 5) (exact, power-of-two division).
// Masks of all pads per column px (0..7) and row py (0..9), built at compile time from the same table.
struct PadCellMasks { uint64_t col[8], row[10]; };
constexpr PadCellMasks padCellMasks()
{
    constexpr float t[34][3] = {BSIM_PAD_TABLE};
    PadCellMasks m{};
    for (int i = 0; i < N_PADS; i++) {
        m.col[(int)(t[i][0] / 1024 + 4)] |= 1ull << i;
        m.row[(int)(t[i][1] / 1024 + 5)] |= 1ull << i;
    }
    return m;
}
#ifdef __CUDACC__
__constant__ PadCellMasks c_padCells = padCellMasks();
#endif
static constexpr PadCellMasks h_padCells = padCellMasks();
BSIM_HD const PadCellMasks& padCells()
{
#ifdef __CUDA_ARCH__
    return c_padCells;
#else
    return h_padCells;
#endif
}
BSIM_HD int lowBit(uint64_t m)
{
#ifdef __CUDA_ARCH__
    return __ffsll((long long)m) - 1;
#else
    int i = 0;
    while (!(m & 1ull)) { m >>= 1; i++; }
    return i;
#endif
}

BSIM_HD void padsInit(PadState& p)
{
    for (int i = 0; i < N_PADS; i++) p.cooldown[i] = 0.f;
    for (int c = 0; c < 6; c++) p.prevLocked[c] = 0;
}

// BoostPad::_PreTickUpdate (curLocked = none: PadTick is cleared)
BSIM_HD void padsPreTick(PadState& p, PadTick& t)
{
    for (int i = 0; i < N_PADS; i++)
        if (p.cooldown[i] > 0.f) p.cooldown[i] = fmaxf(p.cooldown[i] - TICK_DT, 0.f);
    for (int c = 0; c < 6; c++) t.cur[c] = 0;
}

// BoostPadGrid::CheckCollision + BoostPad::_CheckCollide for one car (after this car's _FinishPhysicsTick).
// Candidates = pads of cells ix-1..ix+1 / iy-1..iy+1 (clamped), ascending; per-pad test unchanged.
BSIM_HD void padsCheckCar(const PadState& p, PadTick& t, const CarState& c, int ci, const CarConst& K)
{
    if (c.isDemoed || c.boost >= 100.f) return;
    const V3 cp = c.pos * BT_TO_UU;
    if (cp.z > 95.f + 250.f) return;
    const int ix = (int)(cp.x / 1024 + 4), iy = (int)(cp.y / 1024 + 5);
    const PadCellMasks& M = padCells();
    const int x0 = ix - 1 > 0 ? ix - 1 : 0, x1 = ix + 1 < 7 ? ix + 1 : 7;
    const int y0 = iy - 1 > 0 ? iy - 1 : 0, y1 = iy + 1 < 9 ? iy + 1 : 9;
    uint64_t cx = 0, cy = 0;
    for (int x = x0; x <= x1; x++) cx |= M.col[x];
    for (int y = y0; y <= y1; y++) cy |= M.row[y];
    uint64_t cand = cx & cy;
    const uint64_t prev = p.prevLocked[ci];
    uint64_t hit = 0;
    while (cand) {
        const int i = lowBit(cand);
        cand &= cand - 1;
        const V3 pu = padPosUU(i);
        const bool big = i < 6;
        const V3 pb = pu * UU_TO_BT;
        bool col = false;
        if ((prev >> i) & 1ull) {
            const float br = (big ? 160.f : 120.f) * UU_TO_BT;
            const V3 bmin = pb - v3(br, br, 0.f), bmax = pb + v3(br, br, 64.f * UU_TO_BT);
            // btRigidBody::getAabb: compound shape at the current pose, without contact threshold
            const V3 mn0 = K.hitboxOfs - K.halfExt, mx0 = K.hitboxOfs + K.halfExt;
            const V3 he = (mx0 - mn0) * 0.5f, lc = (mx0 + mn0) * 0.5f;
            const M3& r = c.rot;
            const M3 aR = {v3(fabsf(r.r0.x), fabsf(r.r0.y), fabsf(r.r0.z)), v3(fabsf(r.r1.x), fabsf(r.r1.y), fabsf(r.r1.z)),
                           v3(fabsf(r.r2.x), fabsf(r.r2.y), fabsf(r.r2.z))};
            const V3 ctr = mul(r, lc) + c.pos, e = mul(aR, he);
            const V3 cmin = ctr - e, cmax = ctr + e;
            col = (bmax.x > cmin.x && bmax.y > cmin.y && bmax.z > cmin.z) && (bmin.x < cmax.x && bmin.y < cmax.y && bmin.z < cmax.z);
        } else {
            const float rad = (big ? 208.f : 144.f) * UU_TO_BT;
            const float dx = c.pos.x - pb.x, dy = c.pos.y - pb.y;
            if (dx * dx + dy * dy < rad * rad) col = fabsf(c.pos.z - pb.z) < 95.f * UU_TO_BT;
        }
        if (col) hit |= 1ull << i;
    }
    t.cur[ci] = hit;
}

#ifdef BSIM_V3_CAR
// ---- G9: boost pads as in RocketSim 0.4.0 (sim/boost_pad/boost_pad_grid.rs, base.rs; consts boost_pads::*) ----
// A car is sampled once per tick at the midpoint of its tick start and end position. A pad is touched when the swept frame path enters the
// pickup cylinder (radius 208 big / 176 small, v2.2.1 used 144 for small pads), or, for a car that already touched it, while the frame sample is
// inside the cylinder or the oriented hitbox overlaps the pad box. Cooldown ends one extra tick later (elapsed <= cooldown + half a tick).
BSIM_HD bool v3PadCyl(V3 padUU, bool big, V3 posUU)
{
    const float R = big ? 208.f : 176.f;
    const float dx = padUU.x - posUU.x, dy = padUU.y - posUU.y;
    return dx * dx + dy * dy < R * R && fabsf(posUU.z - padUU.z) <= 95.f;
}
BSIM_HD bool v3PadSweep(V3 padUU, bool big, V3 fromBt, V3 toBt)
{
    const float rBt = (big ? 208.f : 176.f) * UU_TO_BT, halfZ = 96.f * UU_TO_BT;
    const V3 ctr = v3(padUU.x * UU_TO_BT, padUU.y * UU_TO_BT, (padUU.z - (big ? 1.f : 5.92f)) * UU_TO_BT);
    float s0 = 0.f, s1 = 1.f;
    const float z0 = fromBt.z - ctr.z, dz = toBt.z - fromBt.z;
    if (fabsf(dz) < 1e-7f) { if (fabsf(z0) >= halfZ) return false; }
    else {
        const float ta = (-halfZ - z0) / dz, tb = (halfZ - z0) / dz;
        s0 = fmaxf(s0, fminf(ta, tb)); s1 = fminf(s1, fmaxf(ta, tb));
    }
    const float ax = fromBt.x - ctr.x, ay = fromBt.y - ctr.y, dx = toBt.x - fromBt.x, dy = toBt.y - fromBt.y;
    const float a = dx * dx + dy * dy, b = ax * dx + ay * dy, cc = ax * ax + ay * ay - rBt * rBt;
    if (a < 1e-12f) return false;
    const float disc = b * b - a * cc;
    if (disc <= 0.f) return false;
    const float root = sqrtf(disc);
    const float enter = fmaxf(s0, (-b - root) / a);
    return enter < fminf(s1, (-b + root) / a);
}
// hitbox_overlaps_pad_box: SAT over 3 world axes, 3 car axes, 9 cross products
BSIM_HD bool v3PadObb(V3 padUU, bool big, V3 carCenterUU, const CarState& c, const CarConst& K)
{
    const float br = big ? 160.f : 96.f;
    const V3 padHalf = v3(br, br, 64.f);
    const V3 carHalf = K.halfExt * BT_TO_UU;
    const V3 ctr = carCenterUU + mul(c.rot, K.hitboxOfs * BT_TO_UU);
    const V3 ca[3] = {col0(c.rot), col1(c.rot), col2(c.rot)};
    const V3 wa[3] = {v3(1, 0, 0), v3(0, 1, 0), v3(0, 0, 1)};
    const V3 delta = ctr - padUU;
    V3 axes[15];
    int n = 0;
    for (int i = 0; i < 3; i++) axes[n++] = wa[i];
    for (int i = 0; i < 3; i++) axes[n++] = ca[i];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) axes[n++] = cross(ca[i], wa[j]);
    for (int i = 0; i < n; i++) {
        const V3 ax = axes[i];
        if (len2(ax) <= 1.1920929e-7f) continue;
        const float pr = padHalf.x * fabsf(dot(wa[0], ax)) + padHalf.y * fabsf(dot(wa[1], ax)) + padHalf.z * fabsf(dot(wa[2], ax));
        const float cr = carHalf.x * fabsf(dot(ca[0], ax)) + carHalf.y * fabsf(dot(ca[1], ax)) + carHalf.z * fabsf(dot(ca[2], ax));
        if (fabsf(dot(delta, ax)) > pr + cr) return false;
    }
    return true;
}
BSIM_HD void padsCheckCarV3(const PadState& p, PadTick& t, CarState& c, int ci, const CarConst& K)
{
    if (c.isDemoed) { c.v3PadValid = 0; t.cur[ci] = 0; return; }
    const V3 startUU = v3QPosV(c.v3TickStartPos, 100.f), endUU = v3QPosV(c.pos * BT_TO_UU, 100.f);   // position_uu: network grid 0.01 uu
    const V3 delta = endUU - startUU;
    const V3 frameUU = startUU + delta * 0.5f;
    const V3 frameBt = frameUU * UU_TO_BT;
    V3 fromBt;
    if (c.v3PadValid) {
        const V3 mv = frameBt - c.v3PadFrameBt;
        fromBt = len2(mv) <= (240.f * UU_TO_BT) * (240.f * UU_TO_BT) ? c.v3PadFrameBt : frameBt - delta * UU_TO_BT;
    } else fromBt = frameBt - delta * UU_TO_BT;
    c.v3PadFrameBt = frameBt; c.v3PadValid = 1;
    uint64_t hit = 0;
    const uint64_t prev = p.prevLocked[ci];
    // one car touches one pad. A retained membership is checked first (it keeps its place in the pad's member order);
    // otherwise a swept entry joins at the end of the list (age 0)
    if (prev) {
        const int i = lowBit(prev);
        const V3 pu = padPosUU(i);
        const bool big = i < 6;
        if (v3PadCyl(pu, big, frameUU) || v3PadObb(pu, big, frameUU, c, K)) hit = 1ull << i;
    }
    if (hit) c.v3PadAge++;
    else {
        c.v3PadAge = 0;
        if (frameUU.z <= 95.f + 250.f)
            for (int i = 0; i < N_PADS && !hit; i++)
                if (v3PadSweep(padPosUU(i), i < 6, fromBt, frameBt)) hit = 1ull << i;
    }
    t.cur[ci] = hit;
}
#endif

#ifdef BSIM_V3_CAR
// boost_pad_grid.rs refresh_winners + maybe_give_car_boost: the winner of a pad is its earliest member (the longest
// membership; cars entering on the same tick in car order) that can still take boost. Cars with no boost room are skipped.
BSIM_HD void padsPostTick(PadState& p, const PadTick& t, CarState* cars, int nCars)
{
    uint64_t m = 0;
    for (int c = 0; c < 6; c++) { const uint64_t own = c < nCars ? t.cur[c] : 0ull; p.prevLocked[c] = own; m |= own; }
    while (m) {
        const int i = lowBit(m);
        m &= m - 1;
        if (p.cooldown[i] != 0.f) continue;
        int owner = -1;
        for (int c = 0; c < nCars; c++)
            if (((p.prevLocked[c] >> i) & 1ull) && cars[c].boost < 100.f && (owner < 0 || cars[c].v3PadAge > cars[owner].v3PadAge)) owner = c;
        if (owner < 0) continue;
        cars[owner].boost = fminf(cars[owner].boost + (i < 6 ? 100.f : 12.f), 100.f);
        p.cooldown[i] = (i < 6 ? 10.f : 4.f) + TICK_DT;   // elapsed <= cooldown + half a tick keeps the pad retired one more tick
    }
}
#else
// BoostPad::_PostTickUpdate (cooldowns 10 s / 4 s, boost 100 / 12). curLockedCar of a pad = highest car index
// with the bit set (cars are processed in ascending order, the last one overwrites). Pads in ascending order.
BSIM_HD void padsPostTick(PadState& p, const PadTick& t, CarState* cars, int nCars)
{
    uint64_t taken = 0;   // pads owned by a higher-indexed car
    for (int c = 5; c >= 0; c--) {
        const uint64_t own = c < nCars ? t.cur[c] & ~taken : 0ull;
        p.prevLocked[c] = own;
        taken |= own;
    }
    uint64_t m = taken;
    while (m) {
        const int i = lowBit(m);
        m &= m - 1;
        if (p.cooldown[i] == 0.f) {
            int owner = 0;
            for (int c = 0; c < 6; c++) if ((p.prevLocked[c] >> i) & 1ull) owner = c;
            CarState& c = cars[owner];
            c.boost = fminf(c.boost + (i < 6 ? 100.f : 12.f), 100.f);
            p.cooldown[i] = i < 6 ? 10.f : 4.f;
        }
    }
}
#endif

} // namespace bsim
