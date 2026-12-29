// Modified from the original Bathysphere (2026-12), see CHANGES.md.
// Bathysphere sim – state of one car (original code, written by Claude). Fields match the game logic of RocketSim CarState
// plus the part of Bullet/btVehicleRL that persists from tick to tick (wheel friction values, steering angle, ...).
#pragma once
#include "vmath.cuh"
#include "v3mode.h"

namespace bsim {

struct Controls {
    float throttle, steer, pitch, yaw, roll;
    int jump, boost, handbrake;
};

#ifdef BSIM_V3_CAR
// v3 keeps car-arena contact points from tick to tick (bullet collision_dispatcher.rs persistent_manifolds); 2.2.1 does not
constexpr int V3_WORLD_MANIFOLDS = 4;   // static objects retained per car (floor, wall and two mesh pieces)
struct V3WorldCache {
    int n;                                                      // manifolds in use
    int obj[V3_WORLD_MANIFOLDS], np[V3_WORLD_MANIFOLDS];
    V3 locA[V3_WORLD_MANIFOLDS][4], locB[V3_WORLD_MANIFOLDS][4], nrm[V3_WORLD_MANIFOLDS][4];
};
#endif

struct CarState {
    V3 pos, vel, ang;          // BT, BT/s, rad/s (pos = rigid-body origin as in RocketSim)
    M3 rot;                    // Bullet basis (rows); columns forward/right/up
    V3 velCache;               // bump impulses, added at the end of the tick
    V3 flipRelTorque;
    V3 worldContactNormal;
    float boost;               // 0..100
    float jumpTime, flipTime, airTime, airTimeSinceJump;
    float handbrakeVal;
    float boostingTime, timeSinceBoosted;
    float supersonicTime;
    float autoFlipTimer, autoFlipTorqueScale;
    float bumpCooldown;
    float demoRespawnTimer;
    int team;
    int onGround, hasJumped, hasDoubleJumped, hasFlipped, isFlipping, isJumping;
    int isBoosting, isSupersonic, isAutoFlipping, isDemoed;
    int worldContact;
    int lastJump;
    int bumpOther;             // index of the most recently bumped car, -1
    int ballTouchTick;         // last tick with ball contact, -1
    int extraImpulseTick;      // tick of the last Psyonix extra impulse (RocketSim tickCountWhenExtraImpulseApplied)
    int justRespawned;         // RocketSim: DISABLE_SIMULATION in the respawn tick, PreTick runs anyway
    int rngState;              // own counter for the respawn location
    int bpCell, bpKey;         // btRSBroadphase: cell of the AABB corner, insertion time into the cell lists
    int wheelContacts;         // bitmask of the wheels in contact
    int demoCount;             // demos this car has inflicted since its last kickoff
    // --- btVehicleRL wheel state that persists beyond the tick (RocketSim btWheelInfoRL, initial values 0) ---
    float latFriction[4], longFriction[4];  // set in _UpdateWheels, used in calcFrictionImpulses in the next tick
    float extraPushback[4];                 // only re-set on a hit below the threshold (otherwise the old value)
    float steerAngle;                       // front wheels; the wheel basis uses the previous tick's value
    float engineForce, brake;               // same for all wheels
#ifdef BSIM_V3_CAR
    // --- v3 car tick state (sim/car/base.rs, tick.rs) ---
    V3 v3PrevUp;                            // normalized sum of last tick's world wheel normals (sticky direction)
    float v3JumpInactive, v3JumpElapsed;
    int v3Init;                             // contact state seeded from the injected pose (v3: refresh_contacts at set_state)
    int v3JumpTicks, v3JumpHoldBroken, v3JumpBlocked, v3JumpCachedGround;
    int v3FlipClockStarted;
    int v3StickyPrev, v3WorldWheelsPrev;    // last tick: any world wheel contact / number of world wheel contacts
    int v3LeavingGround;                    // post_tick re-arm gate: contacts exist and all are extending
    int v3WorldContactValid;                // world_contact_normal is Some (set by the body contact step)
    V3 v3TickStartVelUU;                    // quantized tick-start velocity (uu/s), before the overshoot reprojection (cache.tick_start_vel)
    M3 v3TickStartRot;                      // tick-start basis before quantization (cache.tick_start_basis)
    V3 v3TickStartPos;                      // uu, position at the start of this tick (pad sampling: cache.tick_start_pos)
    V3 v3PadFrameBt;                        // previous pad frame sample (Bullet units)
    int v3PadValid;                         // v3PadFrameBt holds a sample
    int v3PadAge;                           // ticks the car has stayed a member of its pad (the earliest member gets the pickup)
    V3 v3TickStartAng;                      // quantized tick-start angular velocity (state.phys.ang_vel): air damping, demo sweep
    int v3DemoTick, v3Demoer;               // tick and attacker of the latest demolition of this car (same-tick demo gate)
    int v3BumpCount;                        // bumps this car has inflicted since its last kickoff (v3 CarHitCar events; tests)
    V3WorldCache v3World;                   // car-arena contact points carried to the next tick
#endif
    // --- Bullet accumulators within a tick ---
    V3 totalForce, totalTorque;
};

struct CarInit1 {
    int team;
    V3 pos, vel, ang;   // BT
    M3 rot;
    float boost;
    int onGround;
};

} // namespace bsim
