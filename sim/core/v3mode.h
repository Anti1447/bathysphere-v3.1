// BSIM_V3_MODE: conformance to RocketSim 0.4.0 (Rust, "v3"). This project always builds with it (CMakeLists.txt). The original
// v2.2.1 branches are kept for reference only and are not tested here. Every block under these macros names the Rust file it follows.
// BSIM_V3_MODE switches on all gaps; a single BSIM_V3_Gx can be defined alone for diagnosis.
#pragma once
#ifdef BSIM_V3_MODE
#  ifndef BSIM_V3_G1
#    define BSIM_V3_G1 1   // ground-force timing and wheel controls (sim/car/wheels.rs, bullet/dynamics/vehicle/vehicle_rl.rs)
#  endif
#  ifndef BSIM_V3_CAR
#    define BSIM_V3_CAR 1   // v3 car tick order: carPreTickV3 in car_v3.cuh
#  endif
#  if !defined(BSIM_V3_WHEELS) && !defined(BSIM_V3_NO_WHEELS)
#    define BSIM_V3_WHEELS 1   // wheel rays also hit the ball and the other cars (wheels_v3.cuh); NO_WHEELS: arena only, for comparison
#  endif
#endif
