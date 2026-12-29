// Bathysphere sim - wheel rays against the ball and the other cars, as in RocketSim 0.4.0 (Rust, "v3").
// Compiled only with BSIM_V3_WHEELS (part of BSIM_V3_MODE).
//
// Rust sources followed (rocketsim/src/): bullet/dynamics/vehicle/{raycaster.rs, ball_ray.rs, car_ray.rs, vehicle_rl.rs,
// wheel_info.rs}, bullet/collision/dispatch/quad_ray_callbacks.rs (closest hit, minimum hit distance).
// car_ray.rs finds the closest point of the hitbox with GJK; a box has that point in closed form (clamp into the inner box),
// which is used here. Everything else follows the order of the Rust code.
//
// What a wheel does to the body it stands on (v3): a fixed impulse of 1 (Bullet units) along the inverted contact normal per
// wheel and tick, on the ball and on cars; on a car also a pushback when the ray is shorter than rest + radius. No friction is
// applied to the other body, and the suspension's damping speed is the own car's speed only.
#pragma once
#include "ball.cuh"

namespace bsim {

#ifdef BSIM_V3_WHEELS
// sim/car/setup.rs wheel_ray_min_hit_dist_sq: hits closer to the ray start than (hitbox height / 2 - 2.25 uu) are ignored
constexpr float V3_WHEEL_MIN_HIT_BT = (38.6591f * 0.5f - 2.25f) * UU_TO_BT;
constexpr float V3_WHEEL_PUSHBACK_ERP = 0.1f;   // contact_solver_info.rs; 2.2.1 (BT_ERP) has 0.2
constexpr float V3_RAY_HIT_RADIUS = 0.001f;
constexpr int V3_RAY_MAX_ITER = 64;
constexpr float V3_CAR_PUSHBACK_STEP = 1.f / 60.f, V3_CAR_PUSHBACK_ERP = 0.2f;   // sim/consts.rs WHEEL_CAR_PUSHBACK_*

enum { WHEEL_ON_NOTHING = 0, WHEEL_ON_WORLD = 1, WHEEL_ON_BALL = 2, WHEEL_ON_CAR0 = 3 };

// The moving bodies a wheel ray can hit. self = the index of the casting car.
struct WheelScene {
    BallState* ball;
    CarState* cars;
    int nCars, self;
};

// ball_ray.rs cast_ray_vs_sphere
BSIM_HD bool v3SphereClosest(V3 point, V3 center, float radius, float& dist, V3& n)
{
    const V3 offset = (point + center) * 0.5f;
    const V3 w = (point - offset) - (center - offset);
    const float l2 = len2(w);
    if (!(l2 > 1.1920929e-7f * 1.1920929e-7f)) return false;
    const float rlen = 1.f / sqrtf(l2);
    dist = (1.f / rlen) - radius;
    n = w * rlen;
    return true;
}
BSIM_HD bool v3RaySphere(V3 from, V3 to, V3 center, float radius, float& frac, V3& nOut)
{
    const V3 delta = to - from;
    const float reject = radius + len(delta) + 1.0e-4f;
    if (len2(center - from) > reject * reject) return false;
    float dist;
    V3 n;
    if (!v3SphereClosest(from, center, radius, dist, n)) return false;
    float lambda = 0.f, last = 0.f;
    int iter = 0;
    while (dist > V3_RAY_HIT_RADIUS) {
        if (++iter > V3_RAY_MAX_ITER) return false;
        lambda -= dist / dot(delta, n);
        if (lambda > 1.f || lambda < 0.f || lambda <= last) return false;
        last = lambda;
        const V3 point = from * (1.f - lambda) + to * lambda;
        const V3 moved = center * lambda + center * (1.f - lambda);
        float nextDist;
        V3 nextN;
        if (!v3SphereClosest(point, moved, radius, nextDist, nextN)) return false;
        if (nextDist < 0.f) { frac = last; nOut = nextN; return true; }
        dist = nextDist;
        n = nextN;
    }
    if (dot(n, delta) >= 0.f) return false;
    frac = lambda;
    nOut = n;
    return true;
}

// Distance from a point to the rounded box (point_box_closest); false when the point is inside the inner box.
BSIM_HD bool v3BoxClosest(V3 point, V3 center, const M3& rot, V3 inner, float margin, float& dist, V3& n)
{
    const V3 p = mulT(rot, point - center);
    const V3 q = v3(clampf(p.x, -inner.x, inner.x), clampf(p.y, -inner.y, inner.y), clampf(p.z, -inner.z, inner.z));
    const V3 d = p - q;
    const float l2 = len2(d);
    if (!(l2 > 1.1920929e-7f * 1.1920929e-7f)) return false;
    const float rlen = 1.f / sqrtf(l2);
    n = mul(rot, d * rlen);
    dist = (1.f / rlen) - margin;
    return true;
}
// car_ray.rs cast_wheel_ray_against_car
BSIM_HD bool v3RayCar(V3 from, V3 to, V3 carPos, const M3& rot, V3 hitboxOfs, V3 inner, float margin, float& frac, V3& nOut)
{
    const V3 half = inner + v3(margin, margin, margin);
    const V3 center = carPos + mul(rot, hitboxOfs);
    const float reach = len(half) + len(to - from) + V3_RAY_HIT_RADIUS;   // cheap rejection of far cars
    if (len2(center - from) > reach * reach) return false;
    {   // the segment stays outside the box on one axis
        const V3 a = mulT(rot, from - center), b = mulT(rot, to - center);
        if ((a.x < -half.x && b.x < -half.x) || (a.x > half.x && b.x > half.x)) return false;
        if ((a.y < -half.y && b.y < -half.y) || (a.y > half.y && b.y > half.y)) return false;
        if ((a.z < -half.z && b.z < -half.z) || (a.z > half.z && b.z > half.z)) return false;
    }
    const V3 r = to - from;
    float dist;
    V3 n;
    if (!v3BoxClosest(from, center, rot, inner, margin, dist, n)) return false;
    float lambda = 0.f;
    int iter = 0;
    for (;;) {
        if (dist <= V3_RAY_HIT_RADIUS) {
            if (0.f <= dot(r, n)) return false;
            break;
        }
        if (++iter > V3_RAY_MAX_ITER) return false;
        const float next = lambda - dist / dot(r, n);
        if (next > 1.f || next < 0.f || next <= lambda) return false;
        const V3 point = next * to + (1.f - next) * from;
        float nextDist;
        V3 nextN;
        if (v3BoxClosest(point, center, rot, inner, margin, nextDist, nextN) && nextDist < dist) { dist = nextDist; n = nextN; }
        lambda = next;
        if (!(0.f <= dist)) break;
    }
    if (!(len2(n) > 1.0e-4f) || !(lambda < 1.f)) return false;
    frac = lambda;
    nOut = normalized(n);
    return true;
}

// raycaster.rs cast_rays for one wheel: `best` / hp / hn hold the world hit (body = WHEEL_ON_WORLD) or a miss (best = 1).
// The ball and the other cars are tested; the closest hit wins. Demolished cars have no contact response.
BSIM_HD int v3CastBodies(const WheelScene& sc, V3 hitboxOfs, V3 inner, float margin, V3 from, V3 to, float minFrac, int body,
                         float& best, V3& hp, V3& hn)
{
    float f;
    V3 n;
    auto take = [&](int id) {
        if (f >= best || f < minFrac) return;
        const float s = 1.f - f;
        best = f; body = id; hn = n;
        hp = v3(s * from.x + f * to.x, s * from.y + f * to.y, s * from.z + f * to.z);
    };
    if (v3RaySphere(from, to, sc.ball->pos, BALL_R_BT, f, n) && len2(n) > 0.0001f) { n = normalized(n); take(WHEEL_ON_BALL); }
    for (int j = 0; j < sc.nCars; j++) {
        if (j == sc.self || sc.cars[j].isDemoed) continue;
        const CarState& o = sc.cars[j];
        if (v3RayCar(from, to, o.pos, o.rot, hitboxOfs, inner, margin, f, n)) take(WHEEL_ON_CAR0 + j);
    }
    return body;
}
#endif   // BSIM_V3_WHEELS

} // namespace bsim
