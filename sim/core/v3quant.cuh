// Bathysphere sim – network-grid quantization of RocketSim 0.4.0 (Rust "v3"), sim/quantize.rs. Used only with BSIM_V3_CAR (BSIM_V3_MODE).
// Position 0.01 uu (round), velocity 0.01 uu/s and angular velocity 1e-4 rad/s (truncate, then a 10% offset away from zero),
// orientation: smallest-three quaternion with 18 bit per component. Port of the arithmetic and its evaluation order.
#pragma once
#include "vmath.cuh"

namespace bsim {

BSIM_HD float v3QPos(float x, float scale) { return floorf(x * scale + 0.5f) * (1.f / scale); }
BSIM_HD float v3QVel(float x, float scale)
{
    const float inv = 1.f / scale;
    const float r = (float)(int)(x * scale) * inv;
    return r == 0.f ? r : r + copysignf(0.1f * inv, r);
}
BSIM_HD V3 v3QPosV(V3 v, float scale) { return v3(v3QPos(v.x, scale), v3QPos(v.y, scale), v3QPos(v.z, scale)); }
BSIM_HD V3 v3QVelV(V3 v, float scale) { return v3(v3QVel(v.x, scale), v3QVel(v.y, scale), v3QVel(v.z, scale)); }

struct V3Quat4 { float x, y, z, w; };
BSIM_HD V3Quat4 v3NormalizeQuat(V3Quat4 q, float minLenSq)
{
    const float l2 = ((q.x * q.x + q.y * q.y) + q.z * q.z) + q.w * q.w;
    if (!(l2 > minLenSq)) return {0.f, 0.f, 0.f, 1.f};
    const float s = 1.f / sqrtf(l2);
    return {q.x * s, q.y * s, q.z * s, q.w * s};
}
// bullet/linear_math/game_rotation.rs quat_from_basis_columns
BSIM_HD V3Quat4 v3QuatFromCols(V3 fwd, V3 right, V3 up)
{
    const float m00 = fwd.x, m01 = right.x, m02 = up.x, m10 = fwd.y, m11 = right.y, m12 = up.y, m20 = fwd.z, m21 = right.z, m22 = up.z;
    const float trace = (m00 + m11) + m22;
    if (trace > 0.f) {
        float s = sqrtf(trace + 1.f);
        const float w = s * 0.5f;
        s = 0.5f / s;
        return {(m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s, w};
    }
    if (m00 < m11 ? m11 < m22 : m00 < m22) {
        float s = sqrtf((((m22 - m00) - m11) + 1.f));
        const float z = s * 0.5f;
        s = 0.5f / s;
        return {(m02 + m20) * s, (m12 + m21) * s, z, (m10 - m01) * s};
    }
    if (m00 < m11) {
        float s = sqrtf((((m11 - m22) - m00) + 1.f));
        const float y = s * 0.5f;
        s = 0.5f / s;
        return {(m01 + m10) * s, y, (m21 + m12) * s, (m02 - m20) * s};
    }
    float s = sqrtf((((m00 - m11) - m22) + 1.f));
    const float x = s * 0.5f;
    s = 0.5f / s;
    return {x, (m10 + m01) * s, (m20 + m02) * s, (m21 - m12) * s};
}
// basis_columns_from_quat (scaled by 2 / |q|^2, no normalization)
BSIM_HD void v3ColsFromQuat(V3Quat4 q, V3& c0, V3& c1, V3& c2)
{
    const float l2 = ((q.x * q.x + q.y * q.y) + q.z * q.z) + q.w * q.w;
    const float k = 2.f / l2;
    const float sx = q.x * k, sy = q.y * k, sz = q.z * k;
    const float sqx = q.x * sx, sqy = q.y * sy, sqz = q.z * sz;
    const float dx = 1.f - (sqy + sqz), dy = 1.f - (sqz + sqx), dz = 1.f - (sqx + sqy);
    const float p0 = q.x * sy, p1 = q.x * sz, p2 = q.y * sz;
    const float m0 = sz * q.w, m1 = sy * q.w, m2 = sx * q.w;
    const float plx = p0 + m0, ply = p1 + m1, plz = p2 + m2;
    const float mnx = p0 - m0, mny = p1 - m1, mnz = p2 - m2;
    c0 = v3(dx, plx, mny);
    c1 = v3(mnx, dy, plz);
    c2 = v3(ply, mnz, dz);
}
BSIM_HD float v3PackQ(float doubled)
{
    const float QMAX = 262143.f, BIAS = 8388608.f;
    float b = doubled > 0.f ? doubled : 0.f;
    b = fminf(b, QMAX * 2.f);
    const float rounded = (b + BIAS) - BIAS;
    const float halved = rounded * 0.5f - 0.25f;
    return (halved + BIAS) - BIAS;
}
BSIM_HD float v3QuatComp(float c)
{
    const float QMAX = 262143.f;
    const float v = ((c * 1.4142135f) * 0.5f + 0.5f) * QMAX;
    const float k = v3PackQ((v + v) + 0.5f);
    const float r = k / QMAX - 0.5f;
    return (r + r) * 0.70710677f;
}
// quantize_quat
BSIM_HD V3Quat4 v3QuantizeQuat(V3Quat4 qin)
{
    const V3Quat4 q = v3NormalizeQuat(qin, 1e-8f);
    const float ax = fabsf(q.x), ay = fabsf(q.y), az = fabsf(q.z), aw = fabsf(q.w);
    const bool yWins = ax < ay, wWins = az < aw;
    const float xy = yWins ? ay : ax, zw = wWins ? aw : az;
    float p0, p1, p2, p3;   // packed (x,y,z) + dropped (w)
    int dropped;
    if (xy >= zw) {
        if (yWins) { p0 = q.x; p1 = q.z; p2 = q.w; p3 = q.y; dropped = 1; }
        else       { p0 = q.y; p1 = q.z; p2 = q.w; p3 = q.x; dropped = 0; }
    } else if (wWins) { p0 = q.x; p1 = q.y; p2 = q.z; p3 = q.w; dropped = 3; }
    else              { p0 = q.x; p1 = q.y; p2 = q.w; p3 = q.z; dropped = 2; }
    const float sign = p3 < 0.f ? -1.f : 1.f;
    const float d0 = v3QuatComp(p0 * sign), d1 = v3QuatComp(p1 * sign), d2 = v3QuatComp(p2 * sign);
    const float rest = ((1.f - d0 * d0) - d1 * d1) - d2 * d2;
    const float r = sqrtf(rest);
    V3Quat4 o;
    switch (dropped) {
        case 0: o = {r, d0, d1, d2}; break;
        case 1: o = {d0, r, d1, d2}; break;
        case 2: o = {d0, d1, r, d2}; break;
        default: o = {d0, d1, d2, r}; break;
    }
    return v3NormalizeQuat(o, 1e-8f);
}

} // namespace bsim
