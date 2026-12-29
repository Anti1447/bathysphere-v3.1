// Modified from the original Bathysphere (2026-12), see CHANGES.md.
// Bathysphere – C interface of the GPU simulator (loaded from Python via ctypes).
// All buffers passed in are CUDA device pointers owned by the caller (e.g. torch tensors).
#pragma once
#include <stdint.h>

#ifdef _WIN32
#define BSIM_API extern "C" __declspec(dllexport)
#else
#define BSIM_API extern "C" __attribute__((visibility("default")))
#endif

// Layout of one sim in the exported state (floats, Unreal units / seconds / radians):
//   ball:  pos(3) vel(3) angvel(3)                                           -> BSIM_BALL_W
//   car c: pos(3) vel(3) angvel(3) forward(3) up(3)
//          boost(0..100) on_ground has_flip is_demoed team touched supersonic -> BSIM_CAR_W
//          then air_time demo_count touch_age flipping wd_landings wd_tick wd_value wd_aim turtled has_jumped
//   pads:  34 values, 1 = available, else 1 / (1 + seconds left)                          -> BSIM_PADS_W
#define BSIM_BALL_W 9
#define BSIM_CAR_W 32
#define BSIM_PADS_W 34
// Controls per car (floats): throttle steer pitch yaw roll jump boost handbrake
#define BSIM_CTL_W 8

BSIM_API const char* bsim_last_error();
BSIM_API int bsim_version();

// Loads the Soccar collision meshes (folder with the RocketSim .cmf dumps) and uploads them to the GPU.
BSIM_API void* bsim_arena_load(const char* mesh_dir);
BSIM_API void bsim_arena_free(void* arena);

// n_cars = 2, 4 or 6 (cars 0..n/2-1 blue, the rest orange). tick_skip = physics ticks per step (120 Hz).
BSIM_API void* bsim_create(void* arena, int n_sims, int n_cars, int tick_skip, uint32_t seed);
// Uneven teams: n_blue and n_orange = 1, 2 or 3 (cars 0..n_blue-1 blue, the next n_orange orange).
BSIM_API void* bsim_create_teams(void* arena, int n_sims, int n_blue, int n_orange, int tick_skip, uint32_t seed);
BSIM_API void bsim_free(void* env);
BSIM_API int bsim_state_width(int n_cars);

// Random kickoff for every sim with mask[i] != 0 (mask == NULL: all sims).
BSIM_API int bsim_reset(void* env, const uint8_t* mask, void* stream);
// Puts the sims with mask[i] != 0 into states [n_sims][9 + 21 * n_cars] (layout: simSetState in core/sim.cuh).
BSIM_API int bsim_set_state(void* env, const uint8_t* mask, const float* states, void* stream);
// Runs tick_skip ticks with fixed controls [n_sims][n_cars][8]. goal[i] is set to 0 (no goal), 1 (blue scored) or
// 2 (orange scored). The game plays on after a goal: call bsim_reset for those sims. From tick switchTick on `late` is used.
BSIM_API int bsim_step(void* env, const float* ctl, const float* late, int switchTick, int32_t* goal, void* stream);
// The ball alone, 0.25 to 2 s ahead: out [n_sims][8][6] = pos, vel. advance = 1 once after every step, else 0.
BSIM_API int bsim_ball_pred(void* env, float* out, int advance, void* stream);
// Writes the state of all sims to out [n_sims][state_width].
BSIM_API int bsim_export(void* env, float* out, void* stream);
// Whole states, to save and copy games: words per sim; sim i gets row src[i]; every sim to its row.
BSIM_API int bsim_state_words();
BSIM_API int bsim_set_words(void* env, const uint32_t* words, const int64_t* src, void* stream);
BSIM_API int bsim_get_words(void* env, uint32_t* out, void* stream);
