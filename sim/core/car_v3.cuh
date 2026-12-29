// Bathysphere sim – car pre-tick in the ORDER and with the STATE MACHINES of RocketSim 0.4.0 (Rust, "v3").
// Compiled only with BSIM_V3_CAR (BSIM_V3_MODE). Mode off: this file is not used and the v2.2.1 carPreTick is untouched.
//
// Rust sources followed (rocketsim/src/): sim/car/tick.rs (pre_tick_update, update_jump_and_flip, apply_pre_tick_forces,
// apply_flip_zdamp_prepass), sim/car/base.rs (update_air_torque, update_jump, update_double_jump_or_flip, update_auto_roll,
// update_boost), sim/car/auto_flip.rs, sim/car/wheels.rs, sim/car/contacts.rs (update_contact_state), sim/car/air_control.rs,
// bullet/dynamics/vehicle/vehicle_rl.rs (update). The Rust crate is MIT (VirxEC), a Rust port of RocketSim (MIT, ZealanL).
// This is a behavioural port (same order, same state machines, same constants); the engine's integer rotator tables are kept only
// where they change a physical value (dodge direction), not the bit-level float rounding of the original.
//
// Tick order (v3): [flip z-damp prepass] -> jump block -> jump/auto-flip/double-jump-or-flip (all with the PREVIOUS tick's contacts)
//   -> wheel controls -> forces (sticky from previous contacts, air torque, auto-roll, boost) -> wheel rays, friction curves,
//   suspension and friction impulses -> contact state for the NEXT tick -> jump re-arm.
#pragma once
#include "v3quant.cuh"
#ifdef BSIM_V3_CAR

namespace bsim {

constexpr float V3_PI = 3.14159274f;
constexpr float V3_MAX_ANG_SPEED = 5.5f;                        // sim/consts.rs car::MAX_ANG_SPEED
constexpr int V3_JUMP_MIN_TICKS = 3, V3_JUMP_MAX_TICKS = 24;    // jump::MIN_TICKS, MAX_TICKS
constexpr float V3_JUMP_BLOCK_TIME = 0.125f;                    // jump::JUMP_BLOCK_TIME
constexpr float V3_GROUND_REARM_TIME = 0.0249f + (1.f / 40.f);  // jump::GROUND_REARM_TIME
constexpr float V3_FLAT_GROUND_NORMAL_Z = 0.707f;
constexpr int V3_SETTLED_REARM_TICKS = 15;
constexpr float V3_AUTOFLIP_NORM_Z = 0.707f, V3_AUTOFLIP_UP_DOT = -0.966f, V3_AUTOFLIP_ANG_VEL_DELTA = 1000.f;
constexpr float V3_PITCH_CANCEL_GATE_MIN_TIME = 0.041f, V3_PITCHLOCK_EXTRA_TIME = 0.3f;
constexpr float V3_FLIP_Z_DAMP_MIN_SPEED = 1.0e-4f;
constexpr float V3_BOOST_USED_PER_SECOND = 33.3f, V3_BOOST_ACCEL = 2975.f / 3.f;   // boost::USED_PER_SECOND, ACCEL_GROUND (also airborne)
constexpr float V3_TORQUE_UNIT_SCALE = 1000.f, V3_ROTATOR_TO_RAD = 2.f * V3_PI / 65536.f;

BSIM_HD int v3Popc4(int m) { return (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1); }
BSIM_HD bool v3SignBit(float x) { return x < 0.f || (x == 0.f && 1.f / x < 0.f); }
BSIM_HD float v3SignumF(float x) { return v3SignBit(x) ? -1.f : 1.f; }   // f32::signum (+0 -> 1, -0 -> -1)   // f32::signum (+0 -> 1, -0 -> -1)

// sim/ue3.rs dodge_direction: horizontal forward rounded to a rotator yaw, then the 16384-entry sine table
BSIM_HD float v3SinTab(int j)
{
    const float a = (((float)j + (float)j) * V3_PI) * (1.f / 16384.f);
    return (float)sin((double)a);
}
BSIM_HD float v3RotatorSin(int angle) { return v3SinTab((angle >> 2) & 0x3FFF); }
BSIM_HD V3 v3DodgeDirection(V3 fwd)
{
    const int yaw = (int)rintf(atan2f(fwd.y, fwd.x) * (32768.f / V3_PI));
    return v3(v3RotatorSin(yaw + 0x4000), v3RotatorSin(yaw), 0.f);
}

// rigid_body.rs limit_vels(max_lin, max_ang)
BSIM_HD void v3LimitVels(CarState& c, float maxLinBt, float maxAng)
{
    const float l2 = len2(c.vel);
    if (maxLinBt * maxLinBt < l2) c.vel = (c.vel * (1.f / sqrtf(l2))) * maxLinBt;
    const float a2 = len2(c.ang);
    if (maxAng * maxAng < a2) c.ang = (c.ang * (1.f / sqrtf(a2))) * maxAng;
}

// Wheel rays from the current pose only to learn the contact state (v3: refresh_contacts at set_state / contacts.rs).
BSIM_HD void v3RefreshContacts(const ArenaView& A, CarState& c, const CarConst& k, float erpDt
#ifdef BSIM_V3_WHEELS
                               , const WheelScene* scene = nullptr
#endif
)
{
    const M3 Iw = invInertiaWorld(k, c.rot);
    WheelTick w[4];
    float dummyPush[4];
    const M3 bF = wheelBasis(c.rot, c.steerAngle), bR = wheelBasis(c.rot, 0.f);
    int mask = 0, nAll = 0;
    V3 sum = zero3();
    for (int i = 0; i < 4; i++) {
        dummyPush[i] = c.extraPushback[i];
#ifdef BSIM_V3_WHEELS
        wheelRay(A, c, k, i, erpDt, w[i], dummyPush[i], Iw, i < 2 ? bF : bR, scene);
        const bool world = w[i].body == WHEEL_ON_WORLD;
#else
        wheelRay(A, c, k, i, erpDt, w[i], dummyPush[i], Iw, i < 2 ? bF : bR);
        const bool world = true;
#endif
        if (w[i].inContact) { mask |= 1 << i; nAll++; if (world) sum += w[i].contactNormal; }
    }
    int n = 0;   // world contacts
    for (int i = 0; i < 4; i++)
#ifdef BSIM_V3_WHEELS
        n += w[i].inContact && w[i].body == WHEEL_ON_WORLD;
#else
        n += w[i].inContact;
#endif
    c.wheelContacts = mask;
#ifndef BSIM_V3_WHEELS   // seed_car_state keeps the given on_ground until the first tick's rays (the landing re-arm reads air_time)
    c.onGround = nAll >= 3;
#endif
    c.v3StickyPrev = n > 0;
    c.v3WorldWheelsPrev = n;
    c.v3PrevUp = isZero(sum) ? col2(c.rot) : safeNormalized(sum);
    c.v3Init = 1;
}

// sim/car/tick.rs quantized_drive_velocity: the first snap is reused while the body still has that velocity, otherwise snap again
BSIM_HD V3 v3DriveVelUU(const CarState& c)
{
    const V3 snappedBt = c.v3TickStartVelUU * UU_TO_BT;
    if (c.vel.x == snappedBt.x && c.vel.y == snappedBt.y && c.vel.z == snappedBt.z) return c.v3TickStartVelUU;
    return v3QVelV(c.vel * BT_TO_UU, 100.f);
}
// sim/quantize.rs quantize_motion: position (given, already snapped uu), velocity, angular velocity, orientation
BSIM_HD void v3QuantizeCarMotion(CarState& c, V3 posUU, V3 velUU)
{
    const V3 snapped = v3QPosV(posUU, 100.f);
    const V3 newVel = v3QVelV(velUU, 100.f);
    const V3 newAng = v3QVelV(c.ang, 10000.f);
    c.pos = snapped * UU_TO_BT;
    c.vel = newVel * UU_TO_BT;
    c.ang = newAng;
    c.v3TickStartAng = newAng;
    const V3Quat4 q = v3QuantizeQuat(v3QuatFromCols(col0(c.rot), col1(c.rot), col2(c.rot)));
    V3 f, r, u;
    v3ColsFromQuat(q, f, r, u);
    c.rot = fromCols(f, r, u);
    c.v3TickStartVelUU = newVel;
}
// prepare_tick_start for one active car: caches, speed limits, quantization, then the reprojection of speed overshoot (not while auto-flipping)
BSIM_HD void carTickStartV3(CarState& c)
{
    if (c.isDemoed) return;
    c.v3TickStartPos = c.pos * BT_TO_UU;
    c.v3TickStartRot = c.rot;
    V3 velUU = c.vel * BT_TO_UU;
    {   // limit_length(lin_vel * BT_TO_UU, MAX_SPEED), ang vel limit
        const float l2 = len2(velUU);
        if (CAR_MAX_SPEED * CAR_MAX_SPEED < l2) velUU = (velUU * (1.f / sqrtf(l2))) * CAR_MAX_SPEED;
        const float a2 = len2(c.ang);
        if (V3_MAX_ANG_SPEED * V3_MAX_ANG_SPEED < a2) c.ang = (c.ang * (1.f / sqrtf(a2))) * V3_MAX_ANG_SPEED;
    }
    v3QuantizeCarMotion(c, c.pos * BT_TO_UU, velUU);
    if (!c.isAutoFlipping) {   // reproject_car_velocities
        const float vmaxBt = CAR_MAX_SPEED * UU_TO_BT;
        const float l2 = len2(c.vel);
        if (vmaxBt * vmaxBt < l2) c.vel = (c.vel * (1.f / sqrtf(l2))) * vmaxBt;
        const float a2 = len2(c.ang);
        if (V3_MAX_ANG_SPEED * V3_MAX_ANG_SPEED < a2) c.ang = (c.ang * (1.f / sqrtf(a2))) * V3_MAX_ANG_SPEED;
    }
}

// apply_flip_zdamp_prepass (tick.rs): uses the tick-start flip state
BSIM_HD void carFlipZDampV3(CarState& c)
{
    if (c.isDemoed || c.onGround || !c.isFlipping || c.flipTime < FLIP_Z_DAMP_START || c.flipTime > FLIP_TORQUE_TIME) return;
    if (c.vel.z < 0.f || c.flipTime < FLIP_Z_DAMP_END) {
        const float dvUU = (-(v3DriveVelUU(c).z)) * FLIP_Z_DAMP_120;
        if (fabsf(dvUU) >= V3_FLIP_Z_DAMP_MIN_SPEED) c.vel.z += dvUU * UU_TO_BT;
    }
}

#ifdef BSIM_V3_WHEELS
// vehicle_rl.rs apply_single_wheel_dynamic_effects (after car_car_wheel_pushback of wheel_info.rs): called wheel by wheel, so
// the next wheel sees the other body's new velocity. The own car's impulses come later (suspension, friction).
BSIM_HD void v3WheelOnBody(CarState& c, const CarConst& k, const M3& Iw, const WheelScene& sc, int i, WheelTick& w)
{
    if (!w.inContact || w.body < WHEEL_ON_BALL) return;
    if (w.body == WHEEL_ON_BALL) {
        BallState& b = *sc.ball;
        const V3 imp = -w.contactNormal, rel = w.contactPoint - b.pos;
        b.vel += imp * BALL_INV_MASS;
        b.ang += cross(rel, imp) * BALL_INV_I;
        return;
    }
    CarState& o = sc.cars[w.body - WHEEL_ON_CAR0];
    const V3 rel = w.contactPoint - c.pos, oRel = w.contactPoint - o.pos, n = w.contactNormal;
    const M3 oIw = invInertiaWorld(k, o.rot);
    const float thresh = (k.restLen[i] + k.radius[i]) - SUSPENSION_SUBTRACTION;
    if (w.trace < thresh) {
        const float relVel = dot(n, velAt(c, rel) - velAt(o, oRel));
        const float denom = (k.invMass + dot(n, cross(mul(Iw, cross(rel, n)), rel))) + (k.invMass + dot(n, cross(mul(oIw, cross(oRel, n)), oRel)));
        if (denom > 0.f) {
            const float inv = 1.f / denom;
            const float mag = (V3_CAR_PUSHBACK_ERP * -(w.trace - thresh) / V3_CAR_PUSHBACK_STEP) * inv + (-relVel * inv);
            if (mag > 0.f) c.extraPushback[i] = mag / 4.f;
        }
    }
    if (c.extraPushback[i] > 0.f) applyImpulse(o, k, oIw, -n * (c.extraPushback[i] * 4.f), oRel);
    applyImpulse(o, k, oIw, -n, oRel);
}
#endif

// Demo respawn: the car is simulated (and collides) again in this same tick, with no ground contact and no sticky gate from
// before. carRespawn supplies pose and boost; the demo count (per kickoff) is kept.
BSIM_HD void v3Respawn(CarState& c)
{
    const int demos = c.demoCount, bumps = c.v3BumpCount;
    carRespawn(c);
    c.demoCount = demos; c.v3BumpCount = bumps;
    c.justRespawned = 0;
    c.v3World.n = 0;   // arena.rs: a teleported car drops its retained contacts
    c.onGround = 0; c.wheelContacts = 0;
    c.v3Init = 1; c.v3PrevUp = col2(c.rot);
    c.v3TickStartPos = c.pos * BT_TO_UU;
    c.v3TickStartRot = c.rot;
    v3QuantizeCarMotion(c, c.pos * BT_TO_UU, c.vel * BT_TO_UU);
}

BSIM_HD void carPreTickV3(const ArenaView& A, CarState& c, const Controls& ctlIn, const CarConst& k, float erpDt
#ifdef BSIM_V3_WHEELS
                          , const WheelScene& scene
#endif
)
{
    const float dt = TICK_DT;
    c.totalForce = zero3();
    c.totalTorque = zero3();
    if (c.isDemoed) {
        c.demoRespawnTimer = fmaxf(c.demoRespawnTimer - dt, 0.f);
        if (c.demoRespawnTimer == 0.f) v3Respawn(c);
        if (c.isDemoed) return;
    }
#ifdef BSIM_V3_WHEELS
    if (!c.v3Init) v3RefreshContacts(A, c, k, erpDt, &scene);
#else
    if (!c.v3Init) v3RefreshContacts(A, c, k, erpDt);
#endif
    // (speed limits, network-grid quantization and the overshoot reprojection ran in carTickStartV3 for every car before this call)

    // quantized inputs (car_controls.rs): throttle, steer, pitch, yaw, roll; booleans unchanged
    Controls ctl = ctlIn;
    ctl.throttle = quantAxisV3(ctlIn.throttle);
    ctl.steer = quantAxisV3(ctlIn.steer);
    ctl.pitch = quantAxisV3(ctlIn.pitch);
    ctl.yaw = quantAxisV3(ctlIn.yaw);
    ctl.roll = quantAxisV3(ctlIn.roll);

    const V3 fwd = col0(c.rot), right = col1(c.rot), up = col2(c.rot);   // tick-start rotation
    const int prevGround = c.onGround;              // cache.is_on_ground: last tick's contacts
    const int prevMask = c.wheelContacts;
    const int prevNumWheels = v3Popc4(prevMask);
    const float massF = CAR_MASS_BT;                // mutators.car_mass (uu units: 180)

#ifndef BSIM_V3_WHEELS   // with moving bodies under the wheels it runs for every car before the first car's wheels (sim.cuh)
    carFlipZDampV3(c);
#endif

    // ---- jump block (tick.rs 190-208) ----
    const int jumpGrounded = prevGround;
    if (jumpGrounded && !c.v3JumpCachedGround) c.v3JumpBlocked = 0;
    c.v3JumpCachedGround = jumpGrounded;
    if (c.v3JumpBlocked && jumpGrounded && !c.isJumping && c.v3JumpInactive >= V3_JUMP_BLOCK_TIME) c.v3JumpBlocked = 0;

    const float fwdSpeedStart = dot(v3DriveVelUU(c), fwd);
    const bool jumpPressed = ctl.jump && !c.lastJump;

    // ---- update_jump_and_flip ----
    const int tickStartIsFlipping = c.isFlipping;
    if (prevGround) {
        if (c.isFlipping) c.flipTime = 0.f;
        c.isFlipping = 0;
    }
    // resolve_auto_flip_press
    bool afStarts = false, afTakes = false;
    if (jumpPressed && !tickStartIsFlipping) {
        bool gate = false;
        if (c.worldContact && c.worldContactNormal.z > V3_AUTOFLIP_NORM_Z) gate = dot(c.worldContactNormal, up) < V3_AUTOFLIP_UP_DOT;
        afStarts = !c.isAutoFlipping && gate;
        afTakes = c.isAutoFlipping || afStarts;
    }
    const bool jumpPress = jumpPressed && !afTakes;
    const int wasIsJumping = c.isJumping;

    // update_jump
    V3 jumpForce = zero3();
    {
        if (!c.hasJumped && !c.v3JumpBlocked && prevGround && jumpPress) {
            c.isJumping = 1; c.hasJumped = 1; c.v3JumpTicks = 0; c.v3JumpHoldBroken = 0;
            c.v3JumpElapsed = 0.f; c.v3JumpInactive = 0.f; c.v3JumpBlocked = 1;
        }
        c.v3JumpTicks += 1;
        if (c.isJumping) {
            if (!ctl.jump) c.v3JumpHoldBroken = 1;
            c.isJumping = (c.v3JumpTicks <= V3_JUMP_MIN_TICKS || (!c.v3JumpHoldBroken && ctl.jump && c.v3JumpTicks <= V3_JUMP_MAX_TICKS)) ? 1 : 0;
            if (!c.isJumping) c.v3JumpTicks = 1;
        }
        if (c.isJumping) {
            if (c.v3JumpTicks == 1) {
                applyCentralImpulse(c, k, ((up * (JUMP_IMMEDIATE_FORCE * massF)) * UU_TO_BT));
                v3LimitVels(c, CAR_MAX_SPEED * UU_TO_BT, V3_MAX_ANG_SPEED);
            }
            jumpForce = (up * (JUMP_ACCEL * massF)) * UU_TO_BT;
        }
    }

    // update_auto_flip
    if (afStarts) {
        float roll = -atan2f(right.z, up.z);
        const float absRoll = fabsf(roll);
        c.autoFlipTimer = (float)((double)CAR_AUTOFLIP_TIME * ((double)absRoll / 3.14159265358979323846));
        c.autoFlipTorqueScale = roll > 0.f ? 1.f : -1.f;
        c.isAutoFlipping = 1;
        applyCentralImpulse(c, k, ((up * -CAR_AUTOFLIP_IMPULSE) * UU_TO_BT) * massF);
    }
    if (c.isAutoFlipping) {
        if (c.autoFlipTimer <= 0.f) { c.isAutoFlipping = 0; c.autoFlipTimer = 0.f; }
        else {
            c.ang += fwd * (V3_AUTOFLIP_ANG_VEL_DELTA * c.autoFlipTorqueScale);
            c.autoFlipTimer -= dt;
        }
    }

    const int prevIsFlipping = c.isFlipping;
    const float prevFlipTime = c.flipTime;
    bool flipEnded = false;

    // update_double_jump_or_flip
    if (prevGround) {
        c.hasDoubleJumped = 0; c.hasFlipped = 0; c.airTime = 0.f; c.airTimeSinceJump = 0.f;
        c.flipTime += dt;
    } else {
        c.airTime += dt;
        if (c.hasJumped && !wasIsJumping && !c.isJumping) c.airTimeSinceJump += dt; else c.airTimeSinceJump = 0.f;
        if (jumpPress && c.airTimeSinceJump < DOUBLEJUMP_MAX_DELAY) {
            const float dx = quantAxisV3(-ctlIn.pitch), dy = quantAxisV3(ctlIn.yaw), dz0 = quantAxisV3(ctlIn.roll);   // quantize_axis_inputs(pyr * (-1,1,1))
            const float mag = fabsf(dx) + fabsf(dy) + fabsf(dz0);
            const bool isFlipInput = mag >= OCT_DODGE_DEADZONE;
            const bool canUse = !c.isAutoFlipping && !c.hasDoubleJumped && !c.hasFlipped;
            if (canUse) {
                c.hasJumped = 1; c.v3JumpBlocked = 1;
                if (isFlipInput) {
                    c.flipTime = 0.f; c.v3FlipClockStarted = 1; c.hasFlipped = 1; c.isFlipping = 1;
                    float ddx = dx, ddy = dy + dz0;
                    if (fabsf(ddx) < 0.1f && fabsf(ddy) < 0.1f) { ddx = 0.f; ddy = 0.f; }
                    else { const float l = sqrtf(ddx * ddx + ddy * ddy); ddx /= l; ddy /= l; }
                    float zx = fabsf(ddx) < 0.1f ? 0.f : ddx, zy = fabsf(ddy) < 0.1f ? 0.f : ddy;
                    c.flipRelTorque = v3(-ddy, ddx, 0.f);
                    if (zx * zx + zy * zy > 1.1920929e-7f * 1.1920929e-7f) {
                        const bool back = fabsf(fwdSpeedStart) < 100.f ? v3SignBit(zx) : (v3SignumF(zx) != v3SignumF(fwdSpeedStart));
                        const float msx = back ? FLIP_BACKWARD_IMPULSE_MAX_SPEED_SCALE : FLIP_FORWARD_IMPULSE_MAX_SPEED_SCALE;
                        const float ratio = fabsf(fwdSpeedStart) / CAR_MAX_SPEED;
                        const float dodgeImp = FLIP_INITIAL_VEL_SCALE * massF;
                        const float impX = back ? rintf(dodgeImp * FLIP_BACKWARD_IMPULSE_SCALE_X) : dodgeImp;
                        float ivx = zx * impX, ivy = zy * dodgeImp;
                        ivx *= ((msx - 1.f) * ratio) + 1.f;
                        ivy *= ((FLIP_SIDE_IMPULSE_MAX_SPEED_SCALE - 1.f) * ratio) + 1.f;
                        const V3 fd = v3DodgeDirection(fwd);
                        const V3 rd = v3(-fd.y, fd.x, 0.f);
                        const V3 delta = fd * ivx + rd * ivy;
                        applyCentralImpulse(c, k, delta * UU_TO_BT);
                        v3LimitVels(c, CAR_MAX_SPEED * UU_TO_BT, V3_MAX_ANG_SPEED);
                    }
                } else {
                    applyCentralImpulse(c, k, (up * (JUMP_IMMEDIATE_FORCE * massF)) * UU_TO_BT);
                    v3LimitVels(c, CAR_MAX_SPEED * UU_TO_BT, V3_MAX_ANG_SPEED);
                    c.hasDoubleJumped = 1;
                }
            }
        }
        if (c.isFlipping) {
            const float ft = c.flipTime;
            const bool still = c.hasFlipped && ft < FLIP_TORQUE_TIME;
            c.isFlipping = still ? 1 : 0;
            c.flipTime = still ? ft + dt : dt;
            flipEnded = !still;
        } else {
            c.flipTime += dt;
        }
    }
    if (c.isJumping) c.v3JumpInactive = 0.f; else c.v3JumpInactive += dt;

    const M3 Iw0 = invInertiaWorld(k, c.rot);
    // ---- wheel controls (G1 block, wheels.rs update_wheel_controls) ----
    {
        const float fwdSpeed0 = dot(v3DriveVelUU(c), fwd);
        const float absFwd0 = fabsf(fwdSpeed0);
        if (ctl.handbrake) c.handbrakeVal += POWERSLIDE_RISE_RATE * dt;
        else c.handbrakeVal -= POWERSLIDE_FALL_RATE * dt;
        { const float t = c.handbrakeVal > 0 ? c.handbrakeVal : 0; c.handbrakeVal = t < 1 ? t : 1; }
        float realBrake = 0.f, engineThrottle = ctl.throttle;
        if (!ctl.handbrake) {
            if (fabsf(ctl.throttle) > V3_THROTTLE_DEADZONE) {
                const int sT = (ctl.throttle > 0) - (ctl.throttle < 0), sV = (fwdSpeed0 > 0) - (fwdSpeed0 < 0);
                if (absFwd0 > STOPPING_FORWARD_VEL && sT != sV) {
                    realBrake = 1;
                    if (absFwd0 > BRAKING_NO_THROTTLE_SPEED_THRESH) engineThrottle = 0;
                }
            } else {
                engineThrottle = 0;
                realBrake = (absFwd0 < STOPPING_FORWARD_VEL) ? 1.f : COASTING_BRAKE_FACTOR;
            }
        }
        const float driveScale = engineThrottle != 0.f ? driveTorqueCurve(absFwd0) : 1.f;
        c.engineForce = ((driveScale * (engineThrottle * V3_ENGINE_FORCE_UU)) * 0.25f) * UU_TO_BT;
        c.brake = ((realBrake * V3_BRAKE_FORCE_UU) * 0.25f) * UU_TO_BT;
        float steerDeg = 0.f;
        if (ctl.steer != 0.f) {
            steerDeg = steerAngleCurveDegV3(absFwd0);
            if (c.handbrakeVal != 0.f) steerDeg += (powerslideSteerCurveDegV3(absFwd0) - steerDeg) * c.handbrakeVal;
            steerDeg *= ctl.steer;
        }
        c.steerAngle = steerDeg * 0.017453292f;
    }
    const float wheelFwdSpeed = dot(v3DriveVelUU(c), fwd);

    // ---- apply_pre_tick_forces ----
    // sticky force from LAST tick's world contacts (tick.rs prior_up / sticky_force)
    if (c.v3StickyPrev) {
        const bool fullStick = (ctl.throttle != 0.f) || (fabsf(wheelFwdSpeed) > STOPPING_FORWARD_VEL);
        const float scale = 0.5f + (fullStick ? 1.f - fabsf(c.v3PrevUp.z) : 0.f);
        c.totalForce += c.v3PrevUp * scale * (GRAVITY_Z * UU_TO_BT) * CAR_MASS_BT;
    }
    // air torque when the car was NOT on the ground last tick
    if (!prevGround) {
        const bool allowDodge = prevNumWheels < 3, allowAir = prevNumWheels == 0;
        V3 flipTorqueLocal = zero3();
        bool haveFlipTorque = false;
        if (c.isFlipping && allowDodge && !isZero(c.flipRelTorque)) {
            V3 rel = c.flipRelTorque;
            float pitchScale = 1.f;
            if (rel.y != 0.f && ctlIn.pitch != 0.f && v3SignumF(rel.y) == v3SignumF(ctlIn.pitch) && prevFlipTime >= V3_PITCH_CANCEL_GATE_MIN_TIME)
                pitchScale = 1.f - minf(fabsf(quantAxisV3(-ctlIn.pitch)), 1.f);
            V3 dodge = v3(rintf(rel.x * FLIP_TORQUE_X), rintf(rel.y * FLIP_TORQUE_Y), 0.f);
            dodge.y *= pitchScale;
            flipTorqueLocal = dodge;   // x about forward (roll axis), y about right (pitch axis)
            haveFlipTorque = true;
        }
        if (allowAir) {
            const bool pitchLocked = prevIsFlipping || c.isFlipping || ((c.hasFlipped || c.v3FlipClockStarted) && prevFlipTime < V3_PITCHLOCK_EXTRA_TIME);
            const float pts = pitchLocked ? 0.f : 1.f;
            const float pitchIn = ctl.pitch * pts;
            const V3 dPitch = -right, dYaw = up, dRoll = -fwd;
            V3 torque = zero3();
            if (ctl.pitch != 0 || ctl.yaw != 0 || ctl.roll != 0)
                torque = (dPitch * ctl.pitch * pts * AIR_TORQUE_X) + (dYaw * ctl.yaw * AIR_TORQUE_Y) + (dRoll * ctl.roll * AIR_TORQUE_Z);
            const float dp = dot(dPitch, c.v3TickStartAng) * AIR_DAMP_X * (1 - fabsf(pitchIn));
            const float dy = dot(dYaw, c.v3TickStartAng) * AIR_DAMP_Y * (1 - fabsf(ctl.yaw));
            const float dr = dot(dRoll, c.v3TickStartAng) * AIR_DAMP_Z;
            const V3 damping = (dYaw * dy) + (dPitch * dp) + (dRoll * dr);
            c.totalTorque += mul(inverse(Iw0), torque - damping) * CAR_TORQUE_SCALE;
            const float throttleScale = c.isBoosting ? 1.f : ctl.throttle;
            if (throttleScale != 0.f) c.totalForce += fwd * throttleScale * THROTTLE_AIR_ACCEL * UU_TO_BT * CAR_MASS_BT;
        }
        if (haveFlipTorque) c.totalTorque += mul(mm(inverse(Iw0), c.rot), flipTorqueLocal);
    }
    // sustained jump force (added to the same force sum as in tick.rs: total_force = linear_force + jump_force + gravity)
    c.totalForce += jumpForce;

    // auto-roll (apply_pre_tick_forces): last tick's contacts
    if (ctl.throttle != 0.f && !c.isFlipping && !flipEnded && c.v3WorldWheelsPrev < 4 && (c.v3WorldWheelsPrev > 0 || c.worldContact)) {
        if (c.v3StickyPrev || c.worldContact) {
            const V3 gUp = (c.v3StickyPrev && c.v3WorldWheelsPrev > 0) ? c.v3PrevUp : c.worldContactNormal;
            const V3 gDown = -gUp;
            const V3 crossRight = cross(gUp, fwd), crossFwd = cross(gDown, crossRight);
            const float rtf = 1 - clampf(dot(right, crossRight), 0, 1);
            const float ftf = 1 - clampf(dot(fwd, crossFwd), 0, 1);
            const V3 tdr = fwd * (dot(right, gUp) >= 0 ? -1.f : 1.f);
            const V3 tdf = right * (dot(fwd, gUp) < 0 ? -1.f : 1.f);
            const V3 tr = tdr * rtf, tf = tdf * ftf;
            c.totalForce += gDown * CAR_AUTOROLL_FORCE * UU_TO_BT * CAR_MASS_BT;
            c.totalTorque += mul(inverse(Iw0), tf + tr) * CAR_AUTOROLL_TORQUE;
        }
    }
    c.worldContact = 0;

    // boost (base.rs update_boost): cost first, then depletion / latch; the same acceleration on the ground and in the air
    {
        const float boostFrac = c.boost * 0.01f;
        const float costFrac = (V3_BOOST_USED_PER_SECOND / 100.f) * dt;
        bool applyForce = false;
        if (c.isBoosting) {
            const float nb = fmaxf(boostFrac - costFrac, 0.f);
            c.boost = nb * 100.f;
            const bool depleted = c.boost == 0.f;
            const bool latchExpired = !ctl.boost && c.boostingTime >= BOOST_MIN_TIME;
            if (depleted || latchExpired) {
                c.isBoosting = 0; c.boostingTime = 0.f; c.timeSinceBoosted += dt;
            } else {
                c.isBoosting = 1; c.boostingTime += dt; c.timeSinceBoosted = 0.f; applyForce = true;
            }
        } else if (ctl.boost && c.boost > 0.f) {
            c.isBoosting = 1; c.boostingTime += dt; c.timeSinceBoosted = 0.f; applyForce = true;
        } else {
            c.isBoosting = 0; c.boostingTime = 0.f; c.timeSinceBoosted += dt;
        }
        if (applyForce) c.totalForce += fwd * (V3_BOOST_ACCEL * UU_TO_BT * CAR_MASS_BT);
        c.boost = c.boost < BOOST_MAX ? c.boost : BOOST_MAX;
    }

    // ---- bullet_vehicle.update: rays, friction curves, suspension, friction impulses (vehicle_rl.rs) ----
    WheelTick w[4];
    {
        const M3 Iw = invInertiaWorld(k, c.rot);
        const M3 bF = wheelBasis(c.rot, c.steerAngle), bR = wheelBasis(c.rot, 0.f);
#ifdef BSIM_V3_WHEELS
        for (int i = 0; i < 4; i++) wheelRay(A, c, k, i, erpDt, w[i], c.extraPushback[i], Iw, i < 2 ? bF : bR, &scene);
#else
        for (int i = 0; i < 4; i++) wheelRay(A, c, k, i, erpDt, w[i], c.extraPushback[i], Iw, i < 2 ? bF : bR);
#endif
        int nC = 0;
        for (int i = 0; i < 4; i++) nC += w[i].inContact;
        for (int i = 0; i < 4; i++) {
            if (!w[i].inContact) continue;
            const V3 latDir = col1(w[i].basis);
            const V3 longDir = cross(latDir, w[i].contactNormal);
            float in = 0;
            const V3 wheelDelta = w[i].hardPoint - c.pos;
            const V3 cv = (cross(c.ang, wheelDelta) + c.vel) * BT_TO_UU;
            const float base = fabsf(dot(cv, latDir));
            if (base > 5) in = base / (fabsf(dot(cv, longDir)) + base);
            float lat = latFrictionCurve(in), lon = 1.f;
            if (c.handbrakeVal != 0.f) {
                const float h = c.handbrakeVal;
                lat *= (0.1f - 1) * h + 1;
                lon *= (handbrakeLongCurve(in) - 1) * h + 1;
            }
#ifdef BSIM_V3_WHEELS
            if (ctl.throttle == 0.f || w[i].body != WHEEL_ON_WORLD) {
#else
            if (ctl.throttle == 0.f) {
#endif
                const float ns = nonStickyCurveV3(w[i].contactNormal.z);
                lat *= ns;
                lon *= ns;
            }
            c.latFriction[i] = lat;
            c.longFriction[i] = lon;
        }
#ifdef BSIM_V3_WHEELS
        for (int i = 0; i < 4; i++) v3WheelOnBody(c, k, Iw, scene, i, w[i]);
        if (nC < 3) c.engineForce /= 4.f;
#else
        if (nC < 3) c.engineForce /= 4.f;
        for (int i = 0; i < 4; i++) wheelFriction(c, k, i, w[i]);
#endif

        // suspension, then friction impulses (as in the v2 updateVehicleSecond port)
        float suspForce[4];
        for (int i = 0; i < 4; i++) {
            if (w[i].inContact) {
                const float f = (k.restLen[i] - w[i].suspLen) * SUSPENSION_STIFFNESS * w[i].clippedInv;
                const float dv = (w[i].relVel < 0) ? WHEELS_DAMPING_COMPRESSION : WHEELS_DAMPING_RELAXATION;
                float sf = f - (dv * w[i].relVel);
                sf *= k.forceScale[i];
                if (sf < 0) sf = 0;
                suspForce[i] = sf;
            } else suspForce[i] = 0;
        }
        for (int i = 0; i < 4; i++) {
            if (suspForce[i] != 0) {
                const V3 off = w[i].contactPoint - c.pos;
                const float base = (suspForce[i] * dt) + c.extraPushback[i];
                applyImpulse(c, k, Iw, w[i].contactNormal * base, off);
            }
        }
#ifdef BSIM_V3_WHEELS   // vehicle_rl.rs apply_wheel_impulses: friction from the chassis state after all suspension impulses
        for (int i = 0; i < 4; i++) wheelFriction(c, k, i, w[i]);
#endif
        for (int i = 0; i < 4; i++) {
            if (!isZero(w[i].impulse)) {
                const V3 off = w[i].contactPoint - c.pos;
                const float cu = dot(up, off);
                const V3 rel = off - up * cu;
                applyImpulse(c, k, Iw, w[i].impulse * dt, rel);
            }
        }
        // update_contact_state: contacts of THIS tick, used by the next tick
        int mask = 0, nCont = 0, nWorld = 0;
        V3 sum = zero3();
        bool allExt = true;
        for (int i = 0; i < 4; i++) {
            if (w[i].inContact) {
                mask |= 1 << i; nCont++;
#ifdef BSIM_V3_WHEELS
                if (w[i].body == WHEEL_ON_WORLD)
#endif
                { nWorld++; sum += w[i].contactNormal; }
                if (!(w[i].relVel > 1.f)) allExt = false;
            }
        }
        c.wheelContacts = mask;
        c.onGround = nCont >= 3;
        c.v3StickyPrev = nWorld > 0;
        c.v3WorldWheelsPrev = nWorld;
        c.v3PrevUp = isZero(sum) ? up : safeNormalized(sum);
        c.v3LeavingGround = (nCont != 0 && allExt) ? 1 : 0;
        // flat-ground jump re-arm (tick.rs end of pre_tick_update)
        if (c.hasJumped && !c.isJumping && c.onGround && c.v3JumpElapsed >= V3_GROUND_REARM_TIME) {
            bool flat = false;
            for (int i = 0; i < 4; i++) if (w[i].inContact && w[i].contactNormal.z > V3_FLAT_GROUND_NORMAL_Z) flat = true;
            if (flat) c.hasJumped = 0;
        }
        if (c.isJumping || c.hasJumped) c.v3JumpElapsed += dt; else c.v3JumpElapsed = 0.f;
    }
    if (c.isAutoFlipping) { const float a2 = len2(c.ang); if (V3_MAX_ANG_SPEED * V3_MAX_ANG_SPEED < a2) c.ang = (c.ang * (1.f / sqrtf(a2))) * V3_MAX_ANG_SPEED; }
}

} // namespace bsim
#endif   // BSIM_V3_CAR
