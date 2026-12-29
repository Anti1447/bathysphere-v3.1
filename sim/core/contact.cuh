// Modified from the original Bathysphere (2026-12), see CHANGES.md.
// Bathysphere sim – sphere-vs-arena contact search with Bullet-style manifolds that persist across ticks (original code, written by Claude).
//
// Reproduced behaviour (Bullet 3.24 as shipped in RocketSim; Bullet: zlib, (c) Erwin Coumans; RocketSim: MIT):
//  * One manifold per collision object (16 meshes, 4 planes) with at most 4 points (btPersistentManifold).
//    RocketSim makes getCacheEntry always return -1: new points never replace old ones but are appended;
//    if the manifold is full, sortCachedPoints (keep deepest point, largest area) picks the one to replace.
//  * Manifolds live for one tick only: RocketSim's btRSBroadphase removes all pairs every tick and recreates them
//    (calculateOverlappingPairs), which frees the algorithm and the manifold. Order of manifolds =
//    order of the static objects (meshes in file order, then floor, ceiling, wall -x, wall +x).
//  * After the contact search, refreshContactPoints per object as in Bullet (practically no effect on fresh points).
//  * Mesh triangles are tested in Bullet's BVH traversal order (triangles are sorted that way on the host,
//    checked against Bullet: 16/16 meshes identical).
//  * Sphere–triangle: closest point, contact if distance < radius + threshold, normal = (center - point)/distance.
//  * Edge correction: btAdjustInternalEdgeContacts fully reimplemented (edge info computed on the host like
//    btGenerateInternalEdgeInfo), including clamping at convex edges.
// The sort/refresh rules follow Bullet closely (same order, same comparisons).
#pragma once
#include "arena.cuh"

namespace bsim {

constexpr int MANIFOLD_POINTS = 4;     // Bullet MANIFOLD_CACHE_SIZE
constexpr int BALL_MANIFOLDS = 6;      // simultaneously occupied objects (meshes + planes) per ball
constexpr int OBJ_PLANE0 = 16;         // object IDs: 0..15 meshes, 16..19 planes

struct MPoint {
    V3 locA;     // point on the ball, in the ball's frame (BT)
    V3 pB;       // point on the arena, world (BT)
    V3 n;        // normal on B (points towards the ball)
    float dist;  // distance (BT), < 0 = penetration
};

struct Manifold {
    int obj;     // -1 = free
    int n;
    MPoint p[MANIFOLD_POINTS];
};

BSIM_HD V3 nearestOnSegment(V3 p, V3 a, V3 b)
{
    const V3 ab = b - a;
    const float l2 = dot(ab, ab);
    float t = l2 > 0.f ? dot(p - a, ab) / l2 : 0.f;
    t = clampf(t, 0.f, 1.f);
    return a + ab * t;
}

BSIM_HD float btAngle(V3 ref0, V3 ref1, V3 swing) { return atan2f(dot(swing, ref0), dot(swing, ref1)); }

// btClampNormal (Bullet)
BSIM_HD bool clampNormal(V3 edge, V3 triN, V3 n, float corrected, V3& out)
{
    V3 ec = cross(edge, triN);
    ec = ec * (1.f / len(ec));
    const float cur = btAngle(ec, triN, n);
    if ((corrected < 0.f && cur < corrected) || (corrected >= 0.f && cur > corrected)) {
        out = mul(quatToMat(quatAxisAngle(edge, corrected - cur)), n);
        return true;
    }
    return false;
}

// btAdjustInternalEdgeContacts (Bullet 3.24, normalAdjustFlags = 0; closely ported). Changes n and pB;
// pA and dist stay (as in Bullet: the point on B is re-projected along the new normal).
BSIM_HD void adjustInternalEdge(const TriData& t, const TriEdgeInfo& info, V3 pA, float dist, V3& pB, V3& n)
{
    if (!(info.flags & TRI_HAS_INFO)) return;
    const float maxAng = 6.283185307179586f;
    const V3 v[3] = {t.a, t.b, t.c};
    V3 triN = cross(v[1] - v[0], v[2] - v[0]);
    triN = triN * (1.f / len(triN));
    const V3 contact = pB;
    V3 ln = n;
    ln = ln * (1.f / len(ln));
    int best = -1;
    float bestD = 1e18f;
    for (int e = 0; e < 3; e++) {
        if (!(fabsf(info.ang[e]) < maxAng)) continue;
        const float l = len(contact - nearestOnSegment(contact, v[e], v[(e + 1) % 3]));
        if (l < bestD) { best = e; bestD = l; }
    }
    if (best < 0 || !(bestD < 0.1f)) return;   // m_edgeDistanceThreshold
    const int e = best;
    bool concaveHit = false;
    if (info.ang[e] == 0.f) concaveHit = true;
    else {
        const bool convex = (info.flags & (TRI_CONVEX0 << e)) != 0;
        const float sw = convex ? 1.f : -1.f;
        const V3 edge = v[e] - v[(e + 1) % 3];
        const V3 nA = triN * sw;
        V3 cnB = quatRotate(quatAxisAngle(edge, info.ang[e]), triN);
        if (info.flags & (TRI_SWAP0 << e)) cnB = cnB * -1.f;
        const V3 nB = cnB * sw;
        if (dot(ln, nA) < 0.f && dot(ln, nB) < 0.f) concaveHit = true;
        else {
            V3 cl;
            if (clampNormal(edge, triN * sw, n, info.ang[e], cl) && dot(cl, triN) > 0.f) {
                n = cl;
                pB = pA - n * dist;
            }
        }
    }
    if (concaveHit) {
        if (dot(triN, ln) < 0.f) return;
        n = triN;
        pB = pA - n * dist;
    }
}

#ifdef BSIM_V3_CAR
// ---- G7: btAdjustInternalEdgeContacts as in RocketSim 0.4.0 (bullet/collision/dispatch/internal_edge_utility.rs, adjust_internal_edge_contacts) ----
// Differences to the v2.2.1 version above: (1) an edge without a neighbouring triangle is stored with angle 0 (planar) instead of 2*pi, so it takes
// part in the edge search and, if it is the best edge, counts as a concave hit; (2) the nearest point on the edge is clamped to [1e-5, 0.99999];
// (3) tie rules of the best-edge search (Y: not-convex flag, Z: angle != 0); (4) every edge that is the best edge or lies exactly on the contact
// (distance < FLT_EPSILON, angle != 0) is processed, one after the other, each reading the normal left by the one before.
BSIM_HD V3 v3NearestOnEdge(V3 p, V3 a, V3 b)
{
    const V3 d = b - a;
    if (dot(d, d) < 1.1920929e-7f * 1.1920929e-7f) return a;
    const float t = dot(p - a, d) / dot(d, d);
    return a + d * fminf(fmaxf(t, 1e-5f), 0.99999f);
}
BSIM_HD void adjustInternalEdgeV3(const TriData& t, const TriEdgeInfo& info, V3 pA, float dist, V3& pB, V3& n)
{
    const V3 v[3] = {t.a, t.b, t.c};
    const V3 triN = t.n;
    const V3 contact = pB;
    const V3 ln0 = n;
    const float TAU = 6.283185307179586f;
    float ang[3];
    for (int e = 0; e < 3; e++) ang[e] = info.ang[e] == TAU ? 0.f : info.ang[e];
    float dists[3] = {3.4028235e38f, 3.4028235e38f, 3.4028235e38f};
    int best = -1;
    float distBest = 3.4028235e38f;
    for (int e = 0; e < 3; e++) {
        if (!(fabsf(ang[e]) < TAU)) continue;
        dists[e] = len(contact - v3NearestOnEdge(pB, v[e], v[(e + 1) % 3]));
        bool sel;
        if (e == 0) sel = dists[e] < distBest;
        else if (e == 1) sel = dists[e] < distBest || (dists[e] == distBest && ang[e] != 0.f && !(info.flags & (TRI_CONVEX0 << 1)));
        else sel = dists[e] < distBest || (dists[e] == distBest && ang[e] != 0.f);
        if (sel) { best = e; if (e < 2) distBest = dists[e]; }
    }
    bool processed = false, concave = false;
    for (int e = 0; e < 3; e++) {
        if (!(fabsf(ang[e]) < TAU) || !(dists[e] < 0.1f)) continue;
        if (!(best == e || (dists[e] < 1.1920929e-7f && ang[e] != 0.f))) continue;
        processed = true;
        if (ang[e] == 0.f) { concave = true; continue; }
        const bool convex = (info.flags & (TRI_CONVEX0 << e)) != 0;
        const float sw = convex ? 1.f : -1.f;
        const V3 edge = v[e] - v[(e + 1) % 3];
        const V3 nA = triN * sw;
        V3 cnB = quatRotate(quatAxisAngle(edge * (1.f / len(edge)), ang[e]), triN);
        if (info.flags & (TRI_SWAP0 << e)) cnB = cnB * -1.f;
        const V3 nB = cnB * sw;
        if (dot(ln0, nA) < 0.f && dot(ln0, nB) < 0.f) { concave = true; continue; }
        V3 cl;
        if (clampNormal(edge, triN * sw, n, ang[e], cl) && dot(cl, triN) > 0.f) {
            n = cl;
            pB = pA - n * dist;
        }
    }
    if (!processed || !concave) return;
    if (dot(triN, ln0) < 0.f) return;
    n = triN;
    pB = pA - n * dist;
}
#endif

// Sphere (center c, radius r, BT) vs. one triangle. Returns true + point on the triangle (after edge correction),
// normal, distance.
BSIM_HD bool sphereTri(V3 c, float r, float thr, const TriData& t, const TriEdgeInfo& info, V3& pOut, V3& nOut, float& depthOut)
{
#ifdef BSIM_V3_CAR
    // v3 (sphere_concave_collision_alg.rs, TriangleShape::intersect_sphere_front_precomputed): a sphere whose centre is behind the triangle plane
    // never touches it (v2.2.1 flipped the normal and only dropped the contact later), and the plane distance gates the contact.
    {
        const float distPlane = dot(c - t.a, t.n);
        if (distPlane < 0.f || distPlane >= r + thr) return false;
    }
#endif
    const V3 p = closestOnTri(c, t.a, t.b, t.c);
    const V3 d = c - p;
    const float rt = r + thr;
    const float dist2 = dot(d, d);
    if (dist2 >= rt * rt) return false;
    V3 n;
    if (dist2 > 1.1920929e-7f) { const float dist = sqrtf(dist2); n = d * (1.f / dist); depthOut = dist - r; }
    else { n = t.n; depthOut = -r; }
    if (depthOut > thr) return false;   // btManifoldResult::addContactPoint
    V3 pB = p;
#ifdef BSIM_V3_CAR
    adjustInternalEdgeV3(t, info, p + n * depthOut, depthOut, pB, n);
#else
    adjustInternalEdge(t, info, p + n * depthOut, depthOut, pB, n);
#endif
    pOut = pB;
    nOut = n;
    return true;
}

// btPersistentManifold::sortCachedPoints (gContactCalcArea3Points = true, KEEP_DEEPEST_POINT)
BSIM_HD int sortCachedPoints(const Manifold& m, const MPoint& pt)
{
    int maxPen = -1;
    float maxPenetration = pt.dist;
    for (int i = 0; i < 4; i++)
        if (m.p[i].dist < maxPenetration) { maxPen = i; maxPenetration = m.p[i].dist; }
    float res[4] = {0.f, 0.f, 0.f, 0.f};
    if (maxPen != 0) res[0] = len2(cross(pt.locA - m.p[1].locA, m.p[3].locA - m.p[2].locA));
    if (maxPen != 1) res[1] = len2(cross(pt.locA - m.p[0].locA, m.p[3].locA - m.p[2].locA));
    if (maxPen != 2) res[2] = len2(cross(pt.locA - m.p[0].locA, m.p[3].locA - m.p[1].locA));
    if (maxPen != 3) res[3] = len2(cross(pt.locA - m.p[0].locA, m.p[2].locA - m.p[1].locA));
    int idx = -1;
    float best = -3.4e38f;
    for (int i = 0; i < 4; i++) { const float a = fabsf(res[i]); if (a > best) { best = a; idx = i; } }
    return idx;
}

BSIM_HD void manifoldAdd(Manifold& m, const MPoint& pt)
{
    int idx = m.n;
    if (idx == MANIFOLD_POINTS) idx = sortCachedPoints(m, pt);
    else m.n++;
    if (idx < 0) idx = 0;
    m.p[idx] = pt;
}

// btPersistentManifold::refreshContactPoints (A = ball with pose pos/rot, B = static arena)
BSIM_HD void manifoldRefresh(Manifold& m, V3 pos, const M3& rot, float thr)
{
    for (int i = m.n - 1; i >= 0; i--) {
        MPoint& q = m.p[i];
        const V3 pA = pos + mul(rot, q.locA);
        q.dist = dot(pA - q.pB, q.n);
    }
    for (int i = m.n - 1; i >= 0; i--) {
        const MPoint& q = m.p[i];
        bool remove = q.dist > thr;
        if (!remove) {
            const V3 pA = pos + mul(rot, q.locA);
            const V3 proj = pA - q.n * q.dist;
            const V3 diff = q.pB - proj;
            remove = dot(diff, diff) > thr * thr;
        }
        if (remove) { m.p[i] = m.p[m.n - 1]; m.n--; }
    }
}

// find or create the manifold for object obj (nullptr if all slots are taken)
BSIM_HD Manifold* manifoldFor(Manifold* ms, int obj)
{
    Manifold* freeSlot = nullptr;
    for (int i = 0; i < BALL_MANIFOLDS; i++) {
        if (ms[i].obj == obj) return &ms[i];
        if (!freeSlot && ms[i].obj < 0) freeSlot = &ms[i];
    }
    if (freeSlot) { freeSlot->obj = obj; freeSlot->n = 0; }
    return freeSlot;
}

BSIM_HD void addBallPoint(Manifold* ms, int obj, V3 pos, const M3& rot, V3 pB, V3 n, float dist, float thrBreak = 0.f)
{
    Manifold* m = manifoldFor(ms, obj);
    if (!m) return;   // overflow (more than BALL_MANIFOLDS objects at once) – not expected
    MPoint pt;
    const V3 pA = pB + n * dist;
    pt.locA = mulT(rot, pA - pos);
    pt.pB = pB; pt.n = n; pt.dist = dist;
#ifdef BSIM_V3_CAR
    // v3 add_contact_without_callback / get_cache_entry: a new point closer than the breaking threshold to a cached one (distance of the points on A)
    // replaces it instead of being added
    {
        float shortest = thrBreak * thrBreak;
        int nearest = -1;
        for (int i = 0; i < m->n; i++) {
            const V3 d = m->p[i].locA - pt.locA;
            const float d2 = dot(d, d);
            if (d2 < shortest) { shortest = d2; nearest = i; }
        }
        if (nearest >= 0) { m->p[nearest] = pt; return; }
    }
#endif
    manifoldAdd(*m, pt);
}

// Ball–arena contact search for one tick (fresh manifolds): insert points, then refresh.
BSIM_HD void ballArenaContacts(const ArenaView& A, Manifold* ms, V3 c, const M3& rot, float r, float thr)
{
    for (int i = 0; i < BALL_MANIFOLDS; i++) { ms[i].obj = -1; ms[i].n = 0; }
    // meshes (triangles in the grid in ascending order = by mesh, then BVH order)
    uint32_t b, e;
    cellRange(A.ballGrid, c, b, e);
    for (uint32_t i = b; i < e; i++) {
        const uint16_t ti = ldro(A.ballGrid.cellTris + i);
        const TriData t = loadTri(A.tris + ti);
        V3 p, n;
        float d;
        if (sphereTri(c, r, thr, t, loadInfo(A.triInfo + ti), p, n, d)) addBallPoint(ms, ldro(A.triMesh + ti), c, rot, p, n, d, thr);
    }
    // planes (RocketSim adds them in addition to the meshes; btConvexPlaneCollisionAlgorithm)
    const float H = ARENA_HEIGHT * UU_TO_BT, X = ARENA_EXTENT_X * UU_TO_BT;
    { const float d = c.z - r;       if (d < thr) addBallPoint(ms, OBJ_PLANE0 + 0, c, rot, v3(c.x, c.y, 0.f), v3(0, 0, 1), d); }
    { const float d = H - (c.z + r); if (d < thr) addBallPoint(ms, OBJ_PLANE0 + 1, c, rot, v3(c.x, c.y, H), v3(0, 0, -1), d); }
    { const float d = c.x - r + X;   if (d < thr) addBallPoint(ms, OBJ_PLANE0 + 2, c, rot, v3(-X, c.y, c.z), v3(1, 0, 0), d); }
    { const float d = X - (c.x + r); if (d < thr) addBallPoint(ms, OBJ_PLANE0 + 3, c, rot, v3(X, c.y, c.z), v3(-1, 0, 0), d); }
    for (int i = 0; i < BALL_MANIFOLDS; i++)
        if (ms[i].obj >= 0 && ms[i].n > 0) manifoldRefresh(ms[i], c, rot, thr);
}

} // namespace bsim
