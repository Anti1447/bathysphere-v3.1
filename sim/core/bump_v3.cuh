// Bathysphere sim – car-car bumps and demolitions as in RocketSim 0.4.0 (Rust "v3"). Used only with BSIM_V3_CAR.
// Behavioural port of sim/arena/bump_demo.rs with cone.rs and sweep.rs (the Rust crate is MIT (VirxEC), a Rust port of
// RocketSim, MIT (ZealanL)). Differences: the cone uses the basis columns directly (v3 rounds them to rotator units), and the
// time-of-impact sweep takes the box distance from an exact closest-feature search instead of GJK.
#pragma once
#include "car.cuh"
#ifdef BSIM_V3_CAR

namespace bsim {

constexpr float V3_DEMO_YAW_DEG = 45.572994f, V3_DEMO_PITCH_DEG = 36.869896f;   // consts.rs car::demo
constexpr float V3_BUMP_YAW_DEG = 70.f, V3_BUMP_PITCH_DEG = 36.869896f;         // car::bump
constexpr float V3_BUMP_COOLDOWN = 0.25f, V3_RESPAWN_TIME = 3.f;
constexpr float V3_BUMP_MAX_SPEED = 2200.f;

// curves BUMP_IMPULSE_GROUND / AIR / UP: points (0, a), (1400, b), (2200, c)
BSIM_HD float v3Curve3(float x, float a, float b, float c)
{
    if (x <= 0.f) return a;
    if (x < 1400.f) return a + (b - a) * (x / 1400.f);
    if (x < 2200.f) return b + (c - b) * ((x - 1400.f) / 800.f);
    return c;
}

struct V3Pose { V3 pos; M3 rot; };   // body origin (BT) and basis

// cone.rs normalize_for_cone
BSIM_HD V3 v3ConeNorm(V3 v)
{
    const float l2 = len2(v);
    if (l2 == 1.f) return v;
    if (l2 < 1e-8f) return zero3();
    return v * (1.f / sqrtf(l2));
}
// cone.rs is_within_forward_cone. The hitbox origin adds (fwd.ofs, right.ofs, up.ofs) as world components, as v3 does.
BSIM_HD bool v3InCone(const V3Pose& a, const V3Pose& v, V3 ofsUU, bool reverse, float maxYaw, float maxPitch)
{
    const V3 af = col0(a.rot), ar = col1(a.rot), au = col2(a.rot), vf = col0(v.rot), vr = col1(v.rot), vu = col2(v.rot);
    const V3 ao = a.pos * BT_TO_UU + v3(dot(af, ofsUU), dot(ar, ofsUU), dot(au, ofsUU));
    const V3 vo = v.pos * BT_TO_UU + v3(dot(vf, ofsUU), dot(vr, ofsUU), dot(vu, ofsUU));
    const V3 delta = v3ConeNorm(vo - ao);
    const V3 fwd = reverse ? -af : af;
    for (int k = 0; k < 2; k++) {   // pitch first (remove the right component), then yaw (remove the up component)
        const V3 axis = k == 0 ? ar : au;
        float rem = dot(delta, axis);
        rem = rem >= 0.f ? rem / 1.01f : rem * 1.01f;
        const V3 proj = v3ConeNorm(delta - axis * rem);
        const float deg = acosf(fminf(fmaxf(dot(fwd, proj), -1.f), 1.f)) * 57.29578f;
        if (deg > (k == 0 ? maxPitch : maxYaw)) return false;
    }
    return true;
}

// Oriented box core (hitbox shrunk by the collision margin), BT
struct V3Obb { V3 c, ax[3], h; };
BSIM_HD float v3Comp(V3 v, int i) { return i == 0 ? v.x : i == 1 ? v.y : v.z; }
BSIM_HD V3 v3ObbCorner(const V3Obb& b, int m)
{
    return b.c + b.ax[0] * (m & 1 ? b.h.x : -b.h.x) + b.ax[1] * (m & 2 ? b.h.y : -b.h.y) + b.ax[2] * (m & 4 ? b.h.z : -b.h.z);
}
BSIM_HD V3 v3ObbClosest(const V3Obb& b, V3 p)
{
    const V3 d = p - b.c;
    V3 q = b.c;
    for (int i = 0; i < 3; i++) q += b.ax[i] * fminf(fmaxf(dot(d, b.ax[i]), -v3Comp(b.h, i)), v3Comp(b.h, i));
    return q;
}
BSIM_HD bool v3ObbOverlap(const V3Obb& a, const V3Obb& b)
{
    V3 axes[15];
    int n = 0;
    for (int i = 0; i < 3; i++) { axes[n++] = a.ax[i]; axes[n++] = b.ax[i]; }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) axes[n++] = cross(a.ax[i], b.ax[j]);
    for (int k = 0; k < n; k++) {
        const V3 x = axes[k];
        if (len2(x) < 1e-10f) continue;
        float ra = 0.f, rb = 0.f;
        for (int i = 0; i < 3; i++) { ra += v3Comp(a.h, i) * fabsf(dot(a.ax[i], x)); rb += v3Comp(b.h, i) * fabsf(dot(b.ax[i], x)); }
        if (fabsf(dot(a.c - b.c, x)) > ra + rb) return false;
    }
    return true;
}
// Closest points of two segments p + d*s, q + e*t with s, t in [0, 1]
BSIM_HD void v3SegSeg(V3 p, V3 d, V3 q, V3 e, V3& pa, V3& pb)
{
    const V3 r = p - q;
    const float a = dot(d, d), ee = dot(e, e), f = dot(e, r), c = dot(d, r), b = dot(d, e), den = a * ee - b * b;
    float s = den > 1e-12f ? fminf(fmaxf((b * f - c * ee) / den, 0.f), 1.f) : 0.f;
    float t = (b * s + f) / ee;
    if (t < 0.f) { t = 0.f; s = fminf(fmaxf(-c / a, 0.f), 1.f); }
    else if (t > 1.f) { t = 1.f; s = fminf(fmaxf((b - c) / a, 0.f), 1.f); }
    pa = p + d * s; pb = q + e * t;
}
// Distance between two boxes (negative: they overlap, depth not computed) and the unit normal from b to a
BSIM_HD float v3ObbDistance(const V3Obb& a, const V3Obb& b, V3& nBA)
{
    nBA = safeNormalized(a.c - b.c);
    if (v3ObbOverlap(a, b)) return -1.f;
    float best = 1e30f;
    V3 delta = zero3();
    for (int m = 0; m < 8; m++) {
        const V3 pa = v3ObbCorner(a, m), d1 = pa - v3ObbClosest(b, pa);
        if (len2(d1) < best) { best = len2(d1); delta = d1; }
        const V3 pb = v3ObbCorner(b, m), d2 = v3ObbClosest(a, pb) - pb;
        if (len2(d2) < best) { best = len2(d2); delta = d2; }
    }
    for (int i = 0; i < 12; i++) {   // edge i: axis i / 4, the two other signs from i % 4
        const int k = i / 4, u = (k + 1) % 3, w = (k + 2) % 3;
        const V3 p = a.c + a.ax[u] * (i & 1 ? v3Comp(a.h, u) : -v3Comp(a.h, u)) + a.ax[w] * (i & 2 ? v3Comp(a.h, w) : -v3Comp(a.h, w))
                     - a.ax[k] * v3Comp(a.h, k);
        const V3 d = a.ax[k] * (2.f * v3Comp(a.h, k));
        for (int j = 0; j < 12; j++) {
            const int l = j / 4, x = (l + 1) % 3, y = (l + 2) % 3;
            const V3 q = b.c + b.ax[x] * (j & 1 ? v3Comp(b.h, x) : -v3Comp(b.h, x)) + b.ax[y] * (j & 2 ? v3Comp(b.h, y) : -v3Comp(b.h, y))
                         - b.ax[l] * v3Comp(b.h, l);
            V3 pa, pb;
            v3SegSeg(p, d, q, b.ax[l] * (2.f * v3Comp(b.h, l)), pa, pb);
            if (len2(pa - pb) < best) { best = len2(pa - pb); delta = pa - pb; }
        }
    }
    const float dist = sqrtf(best);
    if (dist > 1e-9f) nBA = delta * (1.f / dist);
    return dist;
}

BSIM_HD V3Quat4 v3QuatOf(const M3& m) { return v3QuatFromCols(col0(m), col1(m), col2(m)); }
BSIM_HD M3 v3MatOf(V3Quat4 q) { V3 f, r, u; v3ColsFromQuat(q, f, r, u); return fromCols(f, r, u); }
// sweep/scalar angular_velocity: rotation vector taking basis m0 to basis m1
BSIM_HD V3 v3RotationVector(const M3& m0, const M3& m1)
{
    const V3 f0 = col0(m0), r0 = col1(m0), u0 = col2(m0), f1 = col0(m1), r1 = col1(m1), u1 = col2(m1);
    // columns of m1 * transpose(m0)
    const V3 c0 = f1 * f0.x + r1 * r0.x + u1 * u0.x, c1 = f1 * f0.y + r1 * r0.y + u1 * u0.y, c2 = f1 * f0.z + r1 * r0.z + u1 * u0.z;
    const V3Quat4 q = v3NormalizeQuat(v3QuatFromCols(c0, c1, c2), -1.f);
    const float angle = 2.f * acosf(fminf(fmaxf(q.w, -1.f), 1.f));
    const float l2 = q.x * q.x + q.y * q.y + q.z * q.z;
    if (l2 < 1.4210855e-14f) return v3(angle, 0.f, 0.f);
    return v3(q.x, q.y, q.z) * (angle / sqrtf(l2));
}
BSIM_HD V3Quat4 v3Slerp(V3Quat4 a, V3Quat4 b, float t)
{
    const float raw = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w, cosom = fabsf(raw);
    float s0 = 1.f - t, s1 = t;
    if (cosom < 0.9999f) {
        const float om = acosf(fminf(cosom, 1.f)), inv = 1.f / sinf(om);
        s0 = sinf((1.f - t) * om) * inv;
        s1 = sinf(t * om) * inv;
    }
    if (raw < 0.f) s1 = -s1;
    return {a.x * s0 + b.x * s1, a.y * s0 + b.y * s1, a.z * s0 + b.z * s1, a.w * s0 + b.w * s1};
}

// sweep.rs get_time_of_impact_poses: both hitboxes move from one tick before to one tick after their tick-start pose
// (tick-start velocities); conservative advancement to an overlap of 0.04 BT. No hit: the poses stay as they are.
BSIM_HD void v3ImpactPoses(V3Pose& a, V3 aVel, V3 aAng, V3Pose& b, V3 bVel, V3 bAng, const CarConst& K)
{
    const float dt = TICK_DT;
    const float minHalf = fminf(K.halfExt.x, fminf(K.halfExt.y, K.halfExt.z));
    const float margin = fminf(0.1f * minHalf, 0.04f);
    const V3 core = K.halfExt - v3(margin, margin, margin);
    const float disc = len(K.halfExt);

    V3Pose from[2], to[2];
    const V3Pose start[2] = {a, b};
    const V3 lin[2] = {aVel, bVel}, ang[2] = {aAng, bAng};
    for (int i = 0; i < 2; i++) {
        const M3 s = v3MatOf(v3QuatOf(start[i].rot));
        from[i] = {start[i].pos, s}; to[i] = {start[i].pos, s};
        integrateTransformBt(from[i].pos, from[i].rot, -lin[i], -ang[i], dt, ANGULAR_MOTION_THRESHOLD);
        integrateTransformBt(to[i].pos, to[i].rot, lin[i], ang[i], dt, ANGULAR_MOTION_THRESHOLD);
    }
    V3 c0[2], move[2], w[2];   // hitbox centre at the start of the sweep, its displacement and rotation over the sweep
    for (int i = 0; i < 2; i++) {
        c0[i] = from[i].pos + mul(from[i].rot, K.hitboxOfs);
        move[i] = (to[i].pos + mul(to[i].rot, K.hitboxOfs)) - c0[i];
        w[i] = v3RotationVector(from[i].rot, to[i].rot);
    }
    const float maxAng = len(w[0]) * disc + len(w[1]) * disc;
    const V3 rel = move[1] - move[0];
    if (len(rel) + maxAng == 0.f) return;

    float lambda = 0.f, fraction = 0.f;
    V3 n;
    V3Obb bx[2];
    auto boxesAt = [&](float t) {
        for (int i = 0; i < 2; i++) {
            V3 p = c0[i];
            M3 r = from[i].rot;
            if (t != 0.f) integrateTransformBt(p, r, move[i], w[i], t, ANGULAR_MOTION_THRESHOLD);
            bx[i] = {p, {col0(r), col1(r), col2(r)}, core};
        }
    };
    boxesAt(0.f);
    float distance = v3ObbDistance(bx[0], bx[1], n) - 2.f * margin + 0.04f;
    float projection = dot(rel, n) + maxAng;
    if (projection <= 1.1920929e-7f) return;
    for (int iter = 0; distance > 0.001f;) {
        fraction = lambda + distance / projection;
        if (fraction > 1.f || fraction < 0.f || fraction <= lambda) return;
        boxesAt(fraction);
        distance = v3ObbDistance(bx[0], bx[1], n) - 2.f * margin + 0.04f;
        if (++iter > 64) return;
        if (distance > 0.001f) {
            projection = dot(rel, n) + maxAng;
            if (projection <= 1.1920929e-7f) return;
        }
        lambda = fraction;
    }
    if (!(fraction < 1.f)) return;
    for (int i = 0; i < 2; i++) {
        V3Pose& o = i == 0 ? a : b;
        o.pos = from[i].pos + (to[i].pos - from[i].pos) * fraction;
        o.rot = v3MatOf(v3NormalizeQuat(v3Slerp(v3QuatOf(from[i].rot), v3QuatOf(to[i].rot), fraction), 1e-8f));
    }
}

// bump_demo.rs on_car_car_collision: one contact of car1 and car2, tested both ways (car1 as attacker first). Runs with the
// states of this tick before integration: tick-start pose and velocity, this tick's ground contact, last tick's supersonic flag.
BSIM_HD void carCarCallbackV3(CarState* cars, int car1, int car2, const CarConst& K, int tick)
{
    for (int swapped = 0; swapped < 2; swapped++) {
        const int ai = swapped ? car2 : car1, vi = swapped ? car1 : car2;
        CarState& a = cars[ai];
        CarState& v = cars[vi];
        const bool demoedByVictim = a.v3DemoTick == tick && a.v3Demoer == vi;
        if ((a.isDemoed || v.isDemoed) && (v.isDemoed || !demoedByVictim)) continue;
        const bool mayBump = !a.isDemoed && !v.isDemoed;

        const V3 av = a.v3TickStartVelUU, vv = v.v3TickStartVelUU;
        const V3 delta = (v.pos - a.pos) * BT_TO_UU;
        if (dot(av, delta) < 0.f) continue;
        const V3 velDir = safeNormalized(av), toVictim = safeNormalized(delta);
        if (dot(av, toVictim) <= dot(vv, velDir)) continue;   // going towards it no faster than it moves away

        const V3 ofsUU = K.hitboxOfs * BT_TO_UU;
        const float fwdSpeed = dot(av, col0(a.rot));
        if (a.team != v.team && a.isSupersonic && fabsf(fwdSpeed) >= SUPERSONIC_MAINTAIN_MIN_SPEED) {   // before the cooldown
            V3Pose pa = {a.pos, a.rot}, pv = {v.pos, v.rot};
            v3ImpactPoses(pa, av * UU_TO_BT, a.v3TickStartAng, pv, vv * UU_TO_BT, v.v3TickStartAng, K);
            if (v3InCone(pa, pv, ofsUU, fwdSpeed < 0.f, V3_DEMO_YAW_DEG, V3_DEMO_PITCH_DEG)) {
                v.isDemoed = 1;
                v.demoRespawnTimer = V3_RESPAWN_TIME + TICK_DT;   // includes this tick: respawn 361 ticks later
                v.v3DemoTick = tick; v.v3Demoer = ai;
                a.demoCount++;
                continue;
            }
        }
        if (!mayBump) continue;
        if (a.bumpCooldown > 0.f && (a.bumpOther < 0 || a.bumpOther == vi)) continue;

        const V3Pose pa = {a.pos, a.rot}, pv = {v.pos, v.rot};
        if (v3InCone(pa, pv, ofsUU, false, V3_BUMP_YAW_DEG, V3_BUMP_PITCH_DEG)) {
            const float speed = fminf(len(av), V3_BUMP_MAX_SPEED);
            const V3 impulse = v.onGround
                ? velDir * v3Curve3(speed, 150.f, 200000.f, 275000.f) + col2(v.rot) * v3Curve3(speed, 50.f, 50000.f, 75000.f)
                : velDir * v3Curve3(speed, 150.f, 250000.f, 350000.f);
            v.velCache += (impulse * UU_TO_BT) * K.invMass;
            a.v3BumpCount++;
        }
        // set also when there was no bump (the contact was outside the bumper's cone)
        a.bumpCooldown = V3_BUMP_COOLDOWN + TICK_DT * 0.5f;
        a.bumpOther = vi;
    }
}

} // namespace bsim
#endif
